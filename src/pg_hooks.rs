use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use arrow::array::{ArrayRef, LargeStringBuilder, StringBuilder, new_null_array};
use arrow::datatypes::{DataType, Field, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::ParamValues;
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{
    Boundedness, EmissionType, EvaluationType, SchedulingType,
};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion::prelude::{Expr, SessionContext};
use datafusion::sql::sqlparser::ast::{
    CopyOption, CopySource, CopyTarget, CreateTableOptions, DataType as SqlDataType, Ident,
    ObjectName, Statement,
};
use datafusion_common::{DFSchema, DataFusionError, Result, TableReference};
use datafusion_expr::dml::InsertOp;
use datafusion_postgres::QueryHook;
use datafusion_postgres::pgwire::api::ClientInfo;
use datafusion_postgres::pgwire::api::results::{Response, Tag};
use datafusion_postgres::pgwire::error::{PgWireError, PgWireResult};
use tokio::io::{AsyncBufReadExt, AsyncRead};

use crate::convert_writer::ConvertWriterExec;
use crate::create_table_state::JsonFusionCreateTableState;
use crate::table_hints::parse_jsonfusion_type_modifiers;
use crate::table_options::JsonFusionTableOptions;

#[derive(Debug)]
pub struct JsonFusionCreateTableHook {
    create_table_state: Arc<RwLock<JsonFusionCreateTableState>>,
}

impl JsonFusionCreateTableHook {
    pub fn new(create_table_state: Arc<RwLock<JsonFusionCreateTableState>>) -> Self {
        Self { create_table_state }
    }

    fn table_options_is_empty(table_options: &CreateTableOptions) -> bool {
        match table_options {
            CreateTableOptions::None => true,
            CreateTableOptions::With(opts)
            | CreateTableOptions::Options(opts)
            | CreateTableOptions::Plain(opts)
            | CreateTableOptions::TableProperties(opts) => opts.is_empty(),
        }
    }

    fn record_create_table_hints(
        &self,
        statement: &Statement,
        session_context: &SessionContext,
    ) -> Result<()> {
        let Statement::CreateTable(create_table) = statement else {
            return Ok(());
        };
        let columns = &create_table.columns;
        let table_options =
            JsonFusionTableOptions::from_create_table_options(&create_table.table_options)?;

        let normalize_idents = session_context
            .state()
            .config()
            .options()
            .sql_parser
            .enable_ident_normalization;

        let mut hints: HashMap<String, _> = HashMap::new();

        for column in columns {
            let SqlDataType::Custom(name, modifiers) = &column.data_type else {
                continue;
            };
            if !is_jsonfusion_type(name) {
                continue;
            }

            let column_name = normalize_ident(&column.name, normalize_idents);
            let parsed = parse_jsonfusion_type_modifiers(&column_name, modifiers)?;
            hints.insert(column_name, parsed);
        }

        if let Ok(mut state) = self.create_table_state.write() {
            state.column_hints = hints;
            state.table_options = table_options;
        }

        Ok(())
    }
}

#[derive(Debug)]
pub struct JsonFusionBulkLoadHook;

impl JsonFusionBulkLoadHook {
    pub fn new() -> Self {
        Self
    }

    async fn handle_copy_statement(
        &self,
        statement: &Statement,
        session_context: &SessionContext,
    ) -> Result<Option<Response>> {
        let Some(spec) = copy_spec_from_statement(statement)? else {
            return Ok(None);
        };

        let normalize_idents = session_context
            .state()
            .config()
            .options()
            .sql_parser
            .enable_ident_normalization;
        let table_ref = table_reference_from_object_name(&spec.table_name, normalize_idents)?;

        let schema_provider = session_context.state().schema_for_ref(table_ref.clone())?;
        let Some(table) = schema_provider.table(table_ref.table()).await? else {
            return Err(DataFusionError::Plan(format!(
                "No table named '{}'",
                table_ref.to_quoted_string()
            )));
        };

        let schema = table.schema();
        let json_column = resolve_copy_target_column(&schema, &spec.columns, normalize_idents)?;
        let json_field = schema
            .fields()
            .iter()
            .find(|field| field.name() == json_column.as_str())
            .ok_or_else(|| {
                DataFusionError::Plan(format!("COPY target column '{json_column}' does not exist"))
            })?;

        validate_jsonfusion_column(json_field)?;

        if !copy_source_has_rows(&spec.file_path).await? {
            let tag = Tag::new("COPY").with_rows(0);
            return Ok(Some(Response::Execution(tag)));
        }

        let batch_size = session_context.copied_config().batch_size();
        let source = Arc::new(NdjsonCopyTable::new(
            spec.file_path.clone(),
            schema.clone(),
            json_column.clone(),
            batch_size,
        ));
        let dataframe = session_context.read_table(source)?;
        let results = dataframe
            .write_table(
                &table_ref.to_quoted_string(),
                DataFrameWriteOptions::new().with_insert_operation(InsertOp::Append),
            )
            .await?;
        let rows_written = rows_written_from_batches(&results)?;

        let tag = Tag::new("COPY").with_rows(rows_written);
        Ok(Some(Response::Execution(tag)))
    }
}

#[async_trait]
impl QueryHook for JsonFusionCreateTableHook {
    async fn handle_simple_query(
        &self,
        statement: &Statement,
        session_context: &SessionContext,
        _client: &mut (dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<Response>> {
        if let Statement::CreateTable(create_table) = statement
            && !Self::table_options_is_empty(&create_table.table_options)
        {
            if let Err(err) = self.record_create_table_hints(statement, session_context) {
                return Some(Err(PgWireError::ApiError(Box::new(err))));
            }

            let mut stripped = create_table.clone();
            stripped.table_options = CreateTableOptions::default();
            let sql = Statement::CreateTable(stripped).to_string();

            let result: PgWireResult<Response> = async {
                session_context
                    .sql(&sql)
                    .await
                    .map_err(|e| PgWireError::ApiError(Box::new(e)))?
                    .collect()
                    .await
                    .map_err(|e| PgWireError::ApiError(Box::new(e)))?;

                Ok(Response::Execution(Tag::new("CREATE TABLE")))
            }
            .await;

            return Some(result);
        }

        match self.record_create_table_hints(statement, session_context) {
            Ok(()) => None,
            Err(err) => Some(Err(PgWireError::ApiError(Box::new(err)))),
        }
    }

    async fn handle_extended_parse_query(
        &self,
        sql: &Statement,
        session_context: &SessionContext,
        _client: &(dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<LogicalPlan>> {
        if let Statement::CreateTable(create_table) = sql
            && !Self::table_options_is_empty(&create_table.table_options)
        {
            if let Err(err) = self.record_create_table_hints(sql, session_context) {
                return Some(Err(PgWireError::ApiError(Box::new(err))));
            }

            let schema = Arc::new(DFSchema::empty());
            return Some(Ok(LogicalPlan::EmptyRelation(
                datafusion::logical_expr::EmptyRelation {
                    produce_one_row: false,
                    schema,
                },
            )));
        }

        match self.record_create_table_hints(sql, session_context) {
            Ok(()) => None,
            Err(err) => Some(Err(PgWireError::ApiError(Box::new(err)))),
        }
    }

    async fn handle_extended_query(
        &self,
        statement: &Statement,
        _logical_plan: &LogicalPlan,
        _params: &ParamValues,
        session_context: &SessionContext,
        _client: &mut (dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<Response>> {
        let Statement::CreateTable(create_table) = statement else {
            return None;
        };
        if Self::table_options_is_empty(&create_table.table_options) {
            return None;
        }

        // We execute CREATE TABLE with `WITH (...)` by stripping the table options and
        // relying on the `JsonFusionCreateTableHook` state to pass options into
        // `SchemaProvider::register_table`.
        if let Err(err) = self.record_create_table_hints(statement, session_context) {
            return Some(Err(PgWireError::ApiError(Box::new(err))));
        }

        let mut stripped = create_table.clone();
        stripped.table_options = CreateTableOptions::default();
        let sql = Statement::CreateTable(stripped).to_string();

        Some(
            async {
                session_context
                    .sql(&sql)
                    .await
                    .map_err(|e| PgWireError::ApiError(Box::new(e)))?
                    .collect()
                    .await
                    .map_err(|e| PgWireError::ApiError(Box::new(e)))?;

                Ok(Response::Execution(Tag::new("CREATE TABLE")))
            }
            .await,
        )
    }
}

#[async_trait]
impl QueryHook for JsonFusionBulkLoadHook {
    async fn handle_simple_query(
        &self,
        statement: &Statement,
        session_context: &SessionContext,
        _client: &mut (dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<Response>> {
        match self.handle_copy_statement(statement, session_context).await {
            Ok(Some(response)) => Some(Ok(response)),
            Ok(None) => None,
            Err(err) => Some(Err(PgWireError::ApiError(Box::new(err)))),
        }
    }

    async fn handle_extended_parse_query(
        &self,
        statement: &Statement,
        _session_context: &SessionContext,
        _client: &(dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<LogicalPlan>> {
        match copy_spec_from_statement(statement) {
            Ok(Some(_)) => {
                let schema = Arc::new(DFSchema::empty());
                Some(Ok(LogicalPlan::EmptyRelation(
                    datafusion::logical_expr::EmptyRelation {
                        produce_one_row: false,
                        schema,
                    },
                )))
            }
            Ok(None) => None,
            Err(err) => Some(Err(PgWireError::ApiError(Box::new(err)))),
        }
    }

    async fn handle_extended_query(
        &self,
        statement: &Statement,
        _logical_plan: &LogicalPlan,
        _params: &ParamValues,
        session_context: &SessionContext,
        _client: &mut (dyn ClientInfo + Send + Sync),
    ) -> Option<PgWireResult<Response>> {
        match self.handle_copy_statement(statement, session_context).await {
            Ok(Some(response)) => Some(Ok(response)),
            Ok(None) => None,
            Err(err) => Some(Err(PgWireError::ApiError(Box::new(err)))),
        }
    }
}

fn is_jsonfusion_type(name: &ObjectName) -> bool {
    name.0
        .last()
        .and_then(|part| part.as_ident())
        .is_some_and(|ident| ident.value.eq_ignore_ascii_case("JSONFUSION"))
}

fn normalize_ident(ident: &Ident, enable_normalization: bool) -> String {
    if enable_normalization && ident.quote_style.is_none() {
        ident.value.to_lowercase()
    } else {
        ident.value.clone()
    }
}

#[derive(Debug)]
struct CopySpec {
    table_name: ObjectName,
    columns: Vec<Ident>,
    file_path: PathBuf,
}

fn copy_spec_from_statement(statement: &Statement) -> Result<Option<CopySpec>> {
    let Statement::Copy {
        source,
        to,
        target,
        options,
        legacy_options,
        values,
    } = statement
    else {
        return Ok(None);
    };

    if *to {
        return Err(DataFusionError::Plan(
            "COPY TO is not supported for JSONFusion bulk load".to_string(),
        ));
    }

    if !values.is_empty() {
        return Err(DataFusionError::Plan(
            "COPY VALUES is not supported for JSONFusion bulk load".to_string(),
        ));
    }

    if !legacy_options.is_empty() {
        return Err(DataFusionError::Plan(
            "COPY legacy options are not supported for JSONFusion bulk load".to_string(),
        ));
    }

    let CopySource::Table {
        table_name,
        columns,
    } = source
    else {
        return Err(DataFusionError::Plan(
            "COPY FROM supports table sources only".to_string(),
        ));
    };

    let CopyTarget::File { filename } = target else {
        return Err(DataFusionError::Plan(
            "COPY FROM supports file targets only".to_string(),
        ));
    };

    validate_copy_format(options)?;

    Ok(Some(CopySpec {
        table_name: table_name.clone(),
        columns: columns.clone(),
        file_path: PathBuf::from(filename),
    }))
}

fn validate_copy_format(options: &[CopyOption]) -> Result<()> {
    let mut format = None;
    for option in options {
        if let CopyOption::Format(ident) = option {
            let value = ident.value.to_lowercase();
            if let Some(existing) = &format
                && existing != &value
            {
                return Err(DataFusionError::Plan(
                    "COPY FORMAT option must be consistent".to_string(),
                ));
            }
            format = Some(value);
        }
    }

    if let Some(format) = format
        && format != "json"
        && format != "ndjson"
    {
        return Err(DataFusionError::Plan(format!(
            "COPY FORMAT '{format}' is not supported; use JSON or NDJSON"
        )));
    }

    Ok(())
}

fn table_reference_from_object_name(
    table_name: &ObjectName,
    enable_normalization: bool,
) -> Result<TableReference> {
    let mut parts = Vec::with_capacity(table_name.0.len());
    for part in &table_name.0 {
        let Some(ident) = part.as_ident() else {
            return Err(DataFusionError::Plan(format!(
                "Invalid table name '{table_name}'"
            )));
        };
        parts.push(normalize_ident(ident, enable_normalization));
    }

    match parts.as_slice() {
        [table] => Ok(TableReference::bare(table.clone())),
        [schema, table] => Ok(TableReference::partial(schema.clone(), table.clone())),
        [catalog, schema, table] => Ok(TableReference::full(
            catalog.clone(),
            schema.clone(),
            table.clone(),
        )),
        _ => Err(DataFusionError::Plan(format!(
            "Invalid table name '{table_name}'"
        ))),
    }
}

fn resolve_copy_target_column(
    schema: &SchemaRef,
    columns: &[Ident],
    enable_normalization: bool,
) -> Result<String> {
    let json_columns = ConvertWriterExec::identify_json_columns_from_schema(schema)?;

    if columns.is_empty() {
        return match json_columns.len() {
            0 => Err(DataFusionError::Plan(
                "COPY requires a JSONFUSION column".to_string(),
            )),
            1 => Ok(json_columns[0].clone()),
            _ => Err(DataFusionError::Plan(
                "COPY requires an explicit JSONFUSION column when multiple are present".to_string(),
            )),
        };
    }

    if columns.len() != 1 {
        return Err(DataFusionError::Plan(
            "COPY supports a single target column".to_string(),
        ));
    }

    let column_name = normalize_ident(&columns[0], enable_normalization);
    if schema.field_with_name(&column_name).is_err() {
        return Err(DataFusionError::Plan(format!(
            "COPY target column '{column_name}' does not exist"
        )));
    }

    if !json_columns.contains(&column_name) {
        return Err(DataFusionError::Plan(format!(
            "COPY target column '{column_name}' is not a JSONFUSION column"
        )));
    }

    Ok(column_name)
}

fn validate_jsonfusion_column(field: &Field) -> Result<()> {
    match field.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => Ok(()),
        _ => Err(DataFusionError::Plan(format!(
            "COPY JSONFUSION column '{}' must be Utf8 or LargeUtf8",
            field.name()
        ))),
    }
}

type CopySourceReader = Box<dyn AsyncRead + Send + Unpin>;
type CopySourceLines = tokio::io::Lines<tokio::io::BufReader<CopySourceReader>>;

fn copy_source_is_gzip(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
}

async fn open_copy_source_reader(path: &Path) -> Result<CopySourceReader> {
    let file = tokio::fs::File::open(path).await.map_err(|e| {
        DataFusionError::Execution(format!(
            "Failed to open COPY source '{}': {e}",
            path.display()
        ))
    })?;

    if copy_source_is_gzip(path) {
        let file = tokio::io::BufReader::new(file);
        let decoder = async_compression::tokio::bufread::GzipDecoder::new(file);
        Ok(Box::new(decoder))
    } else {
        Ok(Box::new(file))
    }
}

async fn open_copy_source_lines(path: &Path) -> Result<CopySourceLines> {
    let reader = open_copy_source_reader(path).await?;
    Ok(tokio::io::BufReader::new(reader).lines())
}

async fn copy_source_has_rows(path: &Path) -> Result<bool> {
    let mut lines = open_copy_source_lines(path).await?;
    while let Some(line) = lines.next_line().await.map_err(|e| {
        DataFusionError::Execution(format!(
            "Failed to read COPY source '{}': {e}",
            path.display()
        ))
    })? {
        if !line.trim().is_empty() {
            return Ok(true);
        }
    }

    Ok(false)
}

#[derive(Debug)]
struct NdjsonCopyTable {
    file_path: PathBuf,
    schema: SchemaRef,
    json_column: String,
    batch_size: usize,
}

impl NdjsonCopyTable {
    fn new(file_path: PathBuf, schema: SchemaRef, json_column: String, batch_size: usize) -> Self {
        Self {
            file_path,
            schema,
            json_column,
            batch_size,
        }
    }
}

#[async_trait]
impl TableProvider for NdjsonCopyTable {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        _projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(NdjsonCopyExec::new(
            self.schema.clone(),
            self.file_path.clone(),
            self.json_column.clone(),
            self.batch_size,
        )))
    }
}

#[derive(Debug)]
struct NdjsonCopyExec {
    schema: SchemaRef,
    file_path: PathBuf,
    json_column: String,
    batch_size: usize,
    cache: PlanProperties,
}

impl NdjsonCopyExec {
    fn new(schema: SchemaRef, file_path: PathBuf, json_column: String, batch_size: usize) -> Self {
        let eq_properties = EquivalenceProperties::new(schema.clone());
        let cache = PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        )
        .with_scheduling_type(SchedulingType::Cooperative)
        .with_evaluation_type(EvaluationType::Eager);

        Self {
            schema,
            file_path,
            json_column,
            batch_size,
            cache,
        }
    }
}

impl DisplayAs for NdjsonCopyExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "NdjsonCopyExec(path={}, batch_size={})",
                self.file_path.display(),
                self.batch_size
            ),
            DisplayFormatType::TreeRender => write!(f, "NdjsonCopyExec"),
        }
    }
}

impl ExecutionPlan for NdjsonCopyExec {
    fn name(&self) -> &str {
        "NdjsonCopyExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(format!(
                "NdjsonCopyExec expects no children, got {}",
                children.len()
            )));
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(
                "NdjsonCopyExec can only be called on partition 0".to_string(),
            ));
        }

        struct NdjsonCopyState {
            file_path: PathBuf,
            schema: SchemaRef,
            json_column: String,
            batch_size: usize,
            lines: Option<CopySourceLines>,
            done: bool,
        }

        let schema = self.schema.clone();
        let state = NdjsonCopyState {
            file_path: self.file_path.clone(),
            schema: schema.clone(),
            json_column: self.json_column.clone(),
            batch_size: self.batch_size,
            lines: None,
            done: false,
        };

        let stream = futures::stream::unfold(state, |mut state| async move {
            if state.done {
                return None;
            }

            if state.lines.is_none() {
                match open_copy_source_lines(&state.file_path).await {
                    Ok(lines) => state.lines = Some(lines),
                    Err(e) => {
                        state.done = true;
                        return Some((Err(e), state));
                    }
                };
            }

            let mut json_values: Vec<String> = Vec::with_capacity(state.batch_size);
            while json_values.len() < state.batch_size {
                let Some(lines) = state.lines.as_mut() else {
                    state.done = true;
                    break;
                };

                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        json_values.push(line);
                    }
                    Ok(None) => {
                        state.done = true;
                        break;
                    }
                    Err(e) => {
                        state.done = true;
                        return Some((
                            Err(DataFusionError::Execution(format!(
                                "Failed to read COPY source '{}': {e}",
                                state.file_path.display()
                            ))),
                            state,
                        ));
                    }
                }
            }

            if json_values.is_empty() {
                return None;
            }

            let batch = build_copy_batch(&state.schema, &state.json_column, json_values);
            Some((batch, state))
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        None
    }
}

fn build_copy_batch(
    schema: &SchemaRef,
    json_column: &str,
    json_values: Vec<String>,
) -> Result<RecordBatch> {
    let row_count = json_values.len();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());

    for field in schema.fields() {
        if field.name() == json_column {
            columns.push(build_json_array(field, &json_values)?);
        } else {
            columns.push(new_null_array(field.data_type(), row_count));
        }
    }

    RecordBatch::try_new(schema.clone(), columns)
        .map_err(|e| DataFusionError::Execution(format!("Failed to build COPY record batch: {e}")))
}

fn build_json_array(field: &Field, json_values: &[String]) -> Result<ArrayRef> {
    match field.data_type() {
        DataType::Utf8 => {
            let mut builder = StringBuilder::new();
            for value in json_values {
                builder.append_value(value);
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::LargeUtf8 => {
            let mut builder = LargeStringBuilder::new();
            for value in json_values {
                builder.append_value(value);
            }
            Ok(Arc::new(builder.finish()))
        }
        _ => Err(DataFusionError::Plan(format!(
            "COPY JSONFUSION column '{}' must be Utf8 or LargeUtf8",
            field.name()
        ))),
    }
}

fn rows_written_from_batches(batches: &[RecordBatch]) -> Result<usize> {
    if batches.is_empty() {
        return Ok(0);
    }

    let batch = &batches[0];
    if batch.num_columns() == 0 || batch.num_rows() == 0 {
        return Ok(0);
    }

    let array = batch.column(0);
    let Some(counts) = array.as_any().downcast_ref::<arrow::array::UInt64Array>() else {
        return Err(DataFusionError::Execution(
            "COPY result did not return row count".to_string(),
        ));
    };
    Ok(counts.value(0) as usize)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::sql::sqlparser::ast::Ident;
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;

    use super::*;

    fn jsonfusion_field(name: &str) -> Field {
        let mut metadata = HashMap::new();
        metadata.insert("JSONFUSION".to_string(), "true".to_string());
        Field::new(name, DataType::Utf8, true).with_metadata(metadata)
    }

    #[test]
    fn test_resolve_copy_target_column_single_jsonfusion() {
        let schema = Arc::new(Schema::new(vec![jsonfusion_field("data")]));
        let column = resolve_copy_target_column(&schema, &[], true).unwrap();
        assert_eq!(column, "data");
    }

    #[test]
    fn test_resolve_copy_target_column_requires_explicit_for_multiple() {
        let schema = Arc::new(Schema::new(vec![
            jsonfusion_field("data"),
            jsonfusion_field("payload"),
        ]));
        let result = resolve_copy_target_column(&schema, &[], true);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_copy_target_column_requires_jsonfusion_column() {
        let schema = Arc::new(Schema::new(vec![
            jsonfusion_field("data"),
            Field::new("name", DataType::Utf8, true),
        ]));
        let columns = vec![Ident::new("name")];
        let result = resolve_copy_target_column(&schema, &columns, true);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_copy_format_rejects_non_json() {
        let options = vec![CopyOption::Format(Ident::new("csv"))];
        let result = validate_copy_format(&options);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_ndjson_copy_exec_streams_batches_and_skips_empty_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.ndjson");

        tokio::fs::write(&path, "\n{\"a\":1}\n   \n{\"b\":2}\n{\"c\":3}\n".as_bytes())
            .await
            .unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("data", DataType::Utf8, true),
        ]));

        let exec = NdjsonCopyExec::new(schema.clone(), path, "data".to_string(), 2);
        let task_context = Arc::new(datafusion::execution::TaskContext::default());
        let mut stream = exec.execute(0, task_context).unwrap();

        let batch1 = stream.next().await.unwrap().unwrap();
        assert_eq!(batch1.num_rows(), 2);
        let values = batch1
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        assert_eq!(values.value(0), "{\"a\":1}");
        assert_eq!(values.value(1), "{\"b\":2}");

        let batch2 = stream.next().await.unwrap().unwrap();
        assert_eq!(batch2.num_rows(), 1);
        let values = batch2
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        assert_eq!(values.value(0), "{\"c\":3}");

        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn test_ndjson_copy_exec_reads_gzip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.json.gz");

        let file = tokio::fs::File::create(&path).await.unwrap();
        let mut encoder = async_compression::tokio::write::GzipEncoder::new(file);
        encoder
            .write_all(b"\n{\"a\":1}\n{\"b\":2}\n".as_slice())
            .await
            .unwrap();
        encoder.shutdown().await.unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("data", DataType::Utf8, true),
        ]));

        let exec = NdjsonCopyExec::new(schema.clone(), path, "data".to_string(), 10);
        let task_context = Arc::new(datafusion::execution::TaskContext::default());
        let mut stream = exec.execute(0, task_context).unwrap();

        let batch = stream.next().await.unwrap().unwrap();
        assert_eq!(batch.num_rows(), 2);
        let values = batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        assert_eq!(values.value(0), "{\"a\":1}");
        assert_eq!(values.value(1), "{\"b\":2}");

        assert!(stream.next().await.is_none());
    }
}
