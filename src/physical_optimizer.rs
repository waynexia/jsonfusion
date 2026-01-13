use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::datasource::physical_plan::{FileScanConfig, FileSource, ParquetSource};
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_common::ScalarValue;
use tracing::{Level, debug};

use crate::group_count_distinct_exec::JsonFusionGroupCountDistinctExec;
use crate::parquet_leaf_projection::JsonFusionParquetLeafProjectionSource;
use crate::value_counts_exec::JsonFusionValueCountsExec;

#[derive(Debug, Default)]
pub struct JsonFusionPruneParquetSchemaRule;

impl JsonFusionPruneParquetSchemaRule {
    pub fn new() -> Self {
        Self
    }
}

impl PhysicalOptimizerRule for JsonFusionPruneParquetSchemaRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut data_source_execs = Vec::new();
        collect_data_source_execs(&plan, &mut data_source_execs);
        if data_source_execs.len() != 1 {
            debug!(
                data_source_execs = data_source_execs.len(),
                "jsonfusion_prune_parquet_schema: skip (expected 1 DataSourceExec)"
            );
            return Ok(plan);
        }

        let requirements = match collect_jsonfusion_path_requirements_all(&plan)? {
            Some(requirements) => requirements,
            None => {
                debug!("jsonfusion_prune_parquet_schema: skip (unsupported plan nodes)");
                return Ok(plan);
            }
        };

        let has_jsonfusion_paths = requirements
            .values()
            .any(|req| !req.root.children.is_empty());
        if !has_jsonfusion_paths {
            debug!("jsonfusion_prune_parquet_schema: skip (no jsonfusion paths)");
            return Ok(plan);
        }

        // Prune file schemas only when the full JSONFUSION column isn't required elsewhere.
        // Even if schema pruning isn't possible, we still swap to the JSONFusion parquet
        // source so get_field_typed predicates can be pushed down for pruning.
        let requirements = requirements
            .into_iter()
            .filter(|(_, req)| {
                !req.used_elsewhere && !req.full_column && !req.root.children.is_empty()
            })
            .collect::<HashMap<_, _>>();

        let requirements = data_source_execs
            .first()
            .and_then(file_schema_for_data_source_exec)
            .map(|file_schema| {
                normalize_requirements_against_file_schema(&file_schema, &requirements)
            })
            .unwrap_or(requirements);

        if tracing::enabled!(Level::DEBUG) {
            for (column, req) in &requirements {
                let mut paths = Vec::new();
                collect_paths(&req.root, String::new(), &mut paths);
                debug!(
                    column = %column,
                    paths = %paths.join(","),
                    "jsonfusion_prune_parquet_schema: requirements"
                );
            }
        }

        rewrite_plan_with_pruned_scan(plan, &requirements)
    }

    fn name(&self) -> &str {
        "jsonfusion_prune_parquet_schema"
    }

    fn schema_check(&self) -> bool {
        // This rule may prune nested struct fields (schema change), but only when safe.
        false
    }
}

fn file_schema_for_data_source_exec(plan: &Arc<dyn ExecutionPlan>) -> Option<SchemaRef> {
    let scan = plan.as_any().downcast_ref::<DataSourceExec>()?;
    let file_scan = scan
        .data_source()
        .as_any()
        .downcast_ref::<FileScanConfig>()?;
    Some(Arc::clone(file_scan.file_schema()))
}

fn normalize_requirements_against_file_schema(
    file_schema: &SchemaRef,
    requirements: &HashMap<String, ColumnRequirements>,
) -> HashMap<String, ColumnRequirements> {
    let mut normalized = HashMap::with_capacity(requirements.len());
    for (column, req) in requirements {
        if req.used_elsewhere || req.full_column {
            normalized.insert(
                column.clone(),
                ColumnRequirements {
                    used_elsewhere: req.used_elsewhere,
                    full_column: req.full_column,
                    root: PathNode::default(),
                },
            );
            continue;
        }

        let mut paths = Vec::new();
        collect_paths(&req.root, String::new(), &mut paths);

        let data_type = file_schema
            .field_with_name(column)
            .ok()
            .map(|field| field.data_type());

        let mut root = PathNode::default();
        for path in paths {
            let resolved = data_type
                .and_then(|data_type| resolve_path_against_schema(data_type, &path))
                .unwrap_or(path);
            insert_path(&mut root, &resolved);
        }

        normalized.insert(
            column.clone(),
            ColumnRequirements {
                used_elsewhere: false,
                full_column: false,
                root,
            },
        );
    }
    normalized
}

fn resolve_path_against_schema(data_type: &DataType, path: &str) -> Option<String> {
    if path.is_empty() {
        return Some(String::new());
    }
    let segments: Vec<&str> = path.split('.').collect();
    let resolved = resolve_segments_against_schema(data_type, &segments)?;
    Some(resolved.join("."))
}

fn resolve_segments_against_schema(data_type: &DataType, segments: &[&str]) -> Option<Vec<String>> {
    if segments.is_empty() {
        return Some(Vec::new());
    }

    let DataType::Struct(fields) = data_type else {
        return None;
    };

    let segment = segments[0];
    if let Some(child) = fields.iter().find(|field| field.name() == segment) {
        let mut rest = resolve_segments_against_schema(child.data_type(), &segments[1..])?;
        let mut out = Vec::with_capacity(1 + rest.len());
        out.push(segment.to_string());
        out.append(&mut rest);
        return Some(out);
    }

    None
}

#[derive(Debug, Clone)]
pub struct JsonFusionValueCountsPushdownRule {}

impl PhysicalOptimizerRule for JsonFusionValueCountsPushdownRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut data_source_execs = Vec::new();
        collect_data_source_execs(&plan, &mut data_source_execs);
        if data_source_execs.len() != 1 {
            debug!(
                data_source_execs = data_source_execs.len(),
                "jsonfusion_value_counts_pushdown: skip (expected 1 DataSourceExec)"
            );
            return Ok(plan);
        }

        if contains_filter_exec(&plan) {
            debug!("jsonfusion_value_counts_pushdown: skip (FilterExec present)");
            return Ok(plan);
        }

        let Some((root_column, path)) = find_count_star_group_by_get_field_typed(&plan)? else {
            debug!("jsonfusion_value_counts_pushdown: skip (no matching aggregate)");
            return Ok(plan);
        };

        let scan = data_source_execs[0]
            .as_any()
            .downcast_ref::<DataSourceExec>()
            .expect("DataSourceExec verified")
            .data_source();
        let Some(file_scan) = scan.as_any().downcast_ref::<FileScanConfig>() else {
            debug!("jsonfusion_value_counts_pushdown: skip (data source is not FileScanConfig)");
            return Ok(plan);
        };

        if file_scan.file_source.file_type() != "parquet" {
            debug!(
                file_type = file_scan.file_source.file_type(),
                "jsonfusion_value_counts_pushdown: skip (unsupported file type)"
            );
            return Ok(plan);
        }

        if file_scan.file_source.filter().is_some() {
            debug!("jsonfusion_value_counts_pushdown: skip (scan has filter)");
            return Ok(plan);
        }

        let files = file_scan
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .cloned()
            .collect::<Vec<_>>();
        if files.is_empty() {
            return Ok(plan);
        }

        if files.iter().any(|file| file.range.is_some()) {
            debug!("jsonfusion_value_counts_pushdown: skip (file ranges present)");
            return Ok(plan);
        }

        let exec = JsonFusionValueCountsExec::try_new(
            plan.schema(),
            file_scan.object_store_url.clone(),
            files,
            root_column,
            path,
        )?;

        debug!("jsonfusion_value_counts_pushdown: applied");

        Ok(Arc::new(exec))
    }

    fn name(&self) -> &str {
        "jsonfusion_value_counts_pushdown"
    }

    fn schema_check(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone)]
pub struct JsonFusionGroupCountDistinctPushdownRule {}

impl PhysicalOptimizerRule for JsonFusionGroupCountDistinctPushdownRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut data_source_execs = Vec::new();
        collect_data_source_execs(&plan, &mut data_source_execs);
        if data_source_execs.len() != 1 {
            debug!(
                data_source_execs = data_source_execs.len(),
                "jsonfusion_group_count_distinct_pushdown: skip (expected 1 DataSourceExec)"
            );
            return Ok(plan);
        }

        if contains_filter_exec(&plan) {
            debug!("jsonfusion_group_count_distinct_pushdown: skip (FilterExec present)");
            return Ok(plan);
        }

        let scan_plan = Arc::clone(&data_source_execs[0]);
        let rewritten = rewrite_plan_with_group_count_distinct(plan, &scan_plan)?;
        Ok(rewritten)
    }

    fn name(&self) -> &str {
        "jsonfusion_group_count_distinct_pushdown"
    }

    fn schema_check(&self) -> bool {
        false
    }
}

fn contains_filter_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.as_any().is::<FilterExec>() {
        return true;
    }
    for child in plan.children() {
        if contains_filter_exec(child) {
            return true;
        }
    }
    false
}

fn find_count_star_group_by_get_field_typed(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<(String, String)>> {
    if let Some(aggregate) = plan.as_any().downcast_ref::<AggregateExec>()
        && let Some((root_column, path)) = extract_count_star_group_by_get_field_typed(aggregate)?
    {
        return Ok(Some((root_column, path)));
    }

    for child in plan.children() {
        if let Some(found) = find_count_star_group_by_get_field_typed(child)? {
            return Ok(Some(found));
        }
    }

    Ok(None)
}

fn rewrite_plan_with_group_count_distinct(
    plan: Arc<dyn ExecutionPlan>,
    scan_plan: &Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let new_children = plan
        .children()
        .into_iter()
        .map(|child| rewrite_plan_with_group_count_distinct(Arc::clone(child), scan_plan))
        .collect::<Result<Vec<_>>>()?;

    let plan = plan.with_new_children(new_children)?;

    let Some(aggregate) = plan.as_any().downcast_ref::<AggregateExec>() else {
        return Ok(plan);
    };

    if !matches!(aggregate.mode(), AggregateMode::FinalPartitioned) {
        return Ok(plan);
    }

    let Some(partial_aggregate) = find_child_partial_aggregate(aggregate.input()) else {
        return Ok(plan);
    };

    let Some((root_column, group_path, distinct_path, group_returns_json)) =
        extract_group_count_distinct_spec(partial_aggregate)?
    else {
        return Ok(plan);
    };

    let exec = JsonFusionGroupCountDistinctExec::try_new(
        aggregate.schema(),
        Arc::clone(scan_plan),
        root_column,
        group_path,
        distinct_path,
        group_returns_json,
    )?;

    debug!("jsonfusion_group_count_distinct_pushdown: applied");

    Ok(Arc::new(exec))
}

fn find_child_partial_aggregate(plan: &Arc<dyn ExecutionPlan>) -> Option<&AggregateExec> {
    if let Some(aggregate) = plan.as_any().downcast_ref::<AggregateExec>()
        && matches!(aggregate.mode(), AggregateMode::Partial)
    {
        return Some(aggregate);
    }

    for child in plan.children() {
        if let Some(found) = find_child_partial_aggregate(child) {
            return Some(found);
        }
    }

    None
}

fn extract_group_count_distinct_spec(
    aggregate: &AggregateExec,
) -> Result<Option<(String, String, String, bool)>> {
    if aggregate.group_expr().expr().len() != 1 || !aggregate.group_expr().null_expr().is_empty() {
        return Ok(None);
    }

    if aggregate.aggr_expr().len() != 2 || aggregate.filter_expr().iter().any(|expr| expr.is_some())
    {
        return Ok(None);
    }

    let Some((root_column, group_path, group_returns_json)) =
        extract_group_by_get_field_typed(aggregate)?
    else {
        return Ok(None);
    };

    let mut saw_count_star = false;
    let mut distinct_path: Option<String> = None;

    for aggr in aggregate.aggr_expr() {
        if aggr.fun().name() != "count" {
            return Ok(None);
        }

        let args = aggr.expressions();
        if aggr.is_distinct() {
            if args.len() != 1 {
                return Ok(None);
            }
            let Some(fun) = args[0].as_any().downcast_ref::<ScalarFunctionExpr>() else {
                return Ok(None);
            };
            if fun.name() != "get_field_typed" || !matches!(fun.args().len(), 2 | 3) {
                return Ok(None);
            }
            let Some(arg_root) = extract_column_name(fun.args().first()) else {
                return Ok(None);
            };
            if arg_root != root_column {
                return Ok(None);
            }
            let Some(path) = extract_literal_string(fun.args().get(1)) else {
                return Ok(None);
            };
            distinct_path = Some(path);
        } else if args.len() == 1 && is_literal_one(&args[0]) {
            saw_count_star = true;
        } else {
            return Ok(None);
        }
    }

    if !saw_count_star {
        return Ok(None);
    }

    let Some(distinct_path) = distinct_path else {
        return Ok(None);
    };

    Ok(Some((
        root_column,
        group_path,
        distinct_path,
        group_returns_json,
    )))
}

fn extract_group_by_get_field_typed(
    aggregate: &AggregateExec,
) -> Result<Option<(String, String, bool)>> {
    let group_expr = &aggregate.group_expr().expr()[0].0;
    let Some(group_fun) = group_expr.as_any().downcast_ref::<ScalarFunctionExpr>() else {
        return Ok(None);
    };
    if group_fun.name() != "get_field_typed" || !matches!(group_fun.args().len(), 2 | 3) {
        return Ok(None);
    }
    let group_returns_json = group_fun.args().len() == 2;

    let Some(root_column) = extract_column_name(group_fun.args().first()) else {
        return Ok(None);
    };
    let Some(path) = extract_literal_string(group_fun.args().get(1)) else {
        return Ok(None);
    };

    if path.trim().is_empty() {
        return Ok(None);
    }

    Ok(Some((root_column, path, group_returns_json)))
}

fn extract_count_star_group_by_get_field_typed(
    aggregate: &AggregateExec,
) -> Result<Option<(String, String)>> {
    if aggregate.group_expr().expr().len() != 1 || !aggregate.group_expr().null_expr().is_empty() {
        return Ok(None);
    }

    if aggregate.aggr_expr().len() != 1 || aggregate.filter_expr().iter().any(|expr| expr.is_some())
    {
        return Ok(None);
    }

    let count_expr = &aggregate.aggr_expr()[0];
    if count_expr.fun().name() != "count" {
        return Ok(None);
    }

    let aggr_args = count_expr.expressions();
    if aggr_args.len() != 1 || !is_literal_one(&aggr_args[0]) {
        return Ok(None);
    }

    let group_expr = &aggregate.group_expr().expr()[0].0;
    let Some(fun) = group_expr.as_any().downcast_ref::<ScalarFunctionExpr>() else {
        return Ok(None);
    };
    if fun.name() != "get_field_typed" || fun.args().len() != 2 {
        return Ok(None);
    }

    let Some(root_column) = extract_column_name(fun.args().first()) else {
        return Ok(None);
    };
    let Some(path) = extract_literal_string(fun.args().get(1)) else {
        return Ok(None);
    };

    if path.is_empty() {
        return Ok(None);
    }

    Ok(Some((root_column, path)))
}

fn is_literal_one(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(literal) = expr.as_any().downcast_ref::<Literal>() else {
        return false;
    };
    matches!(
        literal.value(),
        ScalarValue::Int8(Some(1))
            | ScalarValue::Int16(Some(1))
            | ScalarValue::Int32(Some(1))
            | ScalarValue::Int64(Some(1))
            | ScalarValue::UInt8(Some(1))
            | ScalarValue::UInt16(Some(1))
            | ScalarValue::UInt32(Some(1))
            | ScalarValue::UInt64(Some(1))
    )
}

#[derive(Debug, Default)]
struct ColumnRequirements {
    used_elsewhere: bool,
    full_column: bool,
    root: PathNode,
}

#[derive(Debug, Default)]
struct PathNode {
    full: bool,
    children: HashMap<String, PathNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExprRole {
    OutputProjection,
    InternalProjection,
    Filter,
    Aggregate,
    Sort,
    Repartition,
}

fn collect_jsonfusion_path_requirements_all(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<HashMap<String, ColumnRequirements>>> {
    let mut requirements = HashMap::<String, ColumnRequirements>::new();
    let mut seen_output_projection = false;

    if !collect_jsonfusion_path_requirements_inner(
        plan,
        &mut seen_output_projection,
        &mut requirements,
    )? {
        return Ok(None);
    }

    Ok(Some(requirements))
}

#[cfg(test)]
fn collect_jsonfusion_path_requirements(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<HashMap<String, ColumnRequirements>>> {
    let Some(requirements) = collect_jsonfusion_path_requirements_all(plan)? else {
        return Ok(None);
    };

    Ok(Some(
        requirements
            .into_iter()
            .filter(|(_, req)| {
                !req.used_elsewhere && !req.full_column && !req.root.children.is_empty()
            })
            .collect(),
    ))
}

fn collect_jsonfusion_path_requirements_inner(
    plan: &Arc<dyn ExecutionPlan>,
    seen_output_projection: &mut bool,
    requirements: &mut HashMap<String, ColumnRequirements>,
) -> Result<bool> {
    if let Some(projection) = plan.as_any().downcast_ref::<ProjectionExec>() {
        let role = if *seen_output_projection {
            ExprRole::InternalProjection
        } else {
            *seen_output_projection = true;
            ExprRole::OutputProjection
        };

        for expr in projection.expr() {
            visit_physical_expr(&expr.expr, role, false, true, requirements);
        }

        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if let Some(filter) = plan.as_any().downcast_ref::<FilterExec>() {
        visit_physical_expr(
            filter.predicate(),
            ExprRole::Filter,
            false,
            true,
            requirements,
        );
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if let Some(aggregate) = plan.as_any().downcast_ref::<AggregateExec>() {
        for (expr, _) in aggregate.group_expr().expr() {
            visit_physical_expr(expr, ExprRole::Aggregate, false, true, requirements);
        }
        for (expr, _) in aggregate.group_expr().null_expr() {
            visit_physical_expr(expr, ExprRole::Aggregate, false, true, requirements);
        }
        for aggr in aggregate.aggr_expr() {
            for expr in aggr.expressions() {
                visit_physical_expr(&expr, ExprRole::Aggregate, false, true, requirements);
            }
            for sort_expr in aggr.order_bys() {
                visit_physical_expr(
                    &sort_expr.expr,
                    ExprRole::Aggregate,
                    false,
                    true,
                    requirements,
                );
            }
        }
        for filter_expr in aggregate.filter_expr().iter().flatten() {
            visit_physical_expr(filter_expr, ExprRole::Aggregate, false, true, requirements);
        }
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if let Some(sort) = plan.as_any().downcast_ref::<SortExec>() {
        for expr in sort.expr().iter().map(|expr| &expr.expr) {
            visit_physical_expr(expr, ExprRole::Sort, false, true, requirements);
        }
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if let Some(merge) = plan.as_any().downcast_ref::<SortPreservingMergeExec>() {
        for expr in merge.expr().iter().map(|expr| &expr.expr) {
            visit_physical_expr(expr, ExprRole::Sort, false, true, requirements);
        }
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if let Some(repartition) = plan.as_any().downcast_ref::<RepartitionExec>() {
        if let datafusion::physical_expr::Partitioning::Hash(exprs, _) = repartition.partitioning()
        {
            for expr in exprs {
                visit_physical_expr(expr, ExprRole::Repartition, false, true, requirements);
            }
        }
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    if plan.as_any().is::<DataSourceExec>() {
        return Ok(true);
    }

    // Safe pass-through nodes with no embedded expressions.
    if matches!(
        plan.name(),
        "CoalescePartitionsExec"
            | "CoalesceBatchesExec"
            | "GlobalLimitExec"
            | "LocalLimitExec"
            | "RepartitionExec"
            | "SortPreservingRepartitionExec"
            | "AggregateExec"
            | "SortExec"
            | "SortPreservingMergeExec"
            | "ProjectionExec"
            | "FilterExec"
            | "OutputRequirementExec"
            | "EmptyExec"
    ) {
        return collect_children_jsonfusion_path_requirements(
            plan,
            seen_output_projection,
            requirements,
        );
    }

    Ok(false)
}

fn collect_children_jsonfusion_path_requirements(
    plan: &Arc<dyn ExecutionPlan>,
    seen_output_projection: &mut bool,
    requirements: &mut HashMap<String, ColumnRequirements>,
) -> Result<bool> {
    let mut ok = true;
    for child in plan.children() {
        ok &= collect_jsonfusion_path_requirements_inner(
            child,
            seen_output_projection,
            requirements,
        )?;
    }
    Ok(ok)
}

fn visit_physical_expr(
    expr: &Arc<dyn PhysicalExpr>,
    role: ExprRole,
    inside_get_field_typed_input: bool,
    is_root_expr: bool,
    requirements: &mut HashMap<String, ColumnRequirements>,
) {
    if let Some(column) = expr.as_any().downcast_ref::<Column>() {
        if inside_get_field_typed_input {
            return;
        }

        // A bare column reference in an internal ProjectionExec is often just passing
        // the column through for later `get_field_typed` calls. Don't treat that as
        // a "full-column" dependency, otherwise we can never prune Parquet schemas.
        if role == ExprRole::InternalProjection && is_root_expr {
            return;
        }

        requirements
            .entry(column.name().to_string())
            .or_default()
            .used_elsewhere = true;
        return;
    }

    if let Some(fun) = expr.as_any().downcast_ref::<ScalarFunctionExpr>()
        && fun.name() == "get_field_typed"
        && matches!(fun.args().len(), 2 | 3)
    {
        if let Some(column_name) = extract_column_name(fun.args().first()) {
            let path = extract_literal_string(fun.args().get(1));
            if let Some(path) = path {
                let entry = requirements.entry(column_name).or_default();
                if path.is_empty() {
                    entry.full_column = true;
                } else {
                    insert_path(&mut entry.root, &path);
                }
            }
        }

        if let Some(input) = fun.args().first() {
            visit_physical_expr(input, role, true, false, requirements);
        }
        for child in fun.args().iter().skip(1) {
            visit_physical_expr(child, role, false, false, requirements);
        }
        return;
    }

    for child in expr.children() {
        visit_physical_expr(
            child,
            role,
            inside_get_field_typed_input,
            false,
            requirements,
        );
    }
}

fn extract_column_name(expr: Option<&Arc<dyn PhysicalExpr>>) -> Option<String> {
    let expr = expr?;
    let column = expr.as_any().downcast_ref::<Column>()?;
    Some(column.name().to_string())
}

fn extract_literal_string(expr: Option<&Arc<dyn PhysicalExpr>>) -> Option<String> {
    let expr = expr?;
    let lit = expr.as_any().downcast_ref::<Literal>()?;
    match lit.value() {
        ScalarValue::Utf8(Some(value))
        | ScalarValue::LargeUtf8(Some(value))
        | ScalarValue::Utf8View(Some(value)) => Some(value.clone()),
        _ => None,
    }
}

fn insert_path(node: &mut PathNode, path: &str) {
    let mut current = node;
    for segment in path.split('.') {
        current = current.children.entry(segment.to_string()).or_default();
    }
    current.full = true;
}

fn collect_paths(node: &PathNode, prefix: String, out: &mut Vec<String>) {
    if node.full {
        out.push(prefix);
        return;
    }
    for (segment, child) in &node.children {
        let next = if prefix.is_empty() {
            segment.clone()
        } else {
            format!("{prefix}.{segment}")
        };
        collect_paths(child, next, out);
    }
}

fn collect_data_source_execs(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<Arc<dyn ExecutionPlan>>) {
    if plan.as_any().is::<DataSourceExec>() {
        out.push(Arc::clone(plan));
    }
    for child in plan.children() {
        collect_data_source_execs(child, out);
    }
}

fn rewrite_plan_with_pruned_scan(
    plan: Arc<dyn ExecutionPlan>,
    requirements: &HashMap<String, ColumnRequirements>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let new_children = plan
        .children()
        .into_iter()
        .map(|child| rewrite_plan_with_pruned_scan(Arc::clone(child), requirements))
        .collect::<Result<Vec<_>>>()?;

    let plan = plan.with_new_children(new_children)?;

    let Some(scan) = plan.as_any().downcast_ref::<DataSourceExec>() else {
        return Ok(plan);
    };
    let Some(file_scan) = scan.data_source().as_any().downcast_ref::<FileScanConfig>() else {
        return Ok(plan);
    };

    // Only attempt pruning for Parquet files where the file schema can be pruned.
    if file_scan.file_source.file_type() != "parquet" {
        return Ok(plan);
    }

    let pruned = prune_file_schema(file_scan.file_schema(), requirements)?;
    let schema_changed = !Arc::ptr_eq(&pruned, file_scan.file_schema());

    if schema_changed && tracing::enabled!(Level::DEBUG) {
        for column in requirements.keys() {
            let Ok(old_field) = file_scan.file_schema().field_with_name(column) else {
                continue;
            };
            let Ok(new_field) = pruned.field_with_name(column) else {
                continue;
            };
            let old_leaves = count_leaf_fields(old_field.data_type());
            let new_leaves = count_leaf_fields(new_field.data_type());
            debug!(
                column = %column,
                old_leaves,
                new_leaves,
                "jsonfusion_prune_parquet_schema: pruned leaf fields"
            );
        }
    }

    let mut updated_scan = file_scan.clone();
    if schema_changed {
        updated_scan.table_schema = TableSchema::new(
            Arc::clone(&pruned),
            file_scan.table_partition_cols().clone(),
        );
    }

    let should_swap_to_leaf_source = updated_scan
        .file_source
        .as_any()
        .downcast_ref::<JsonFusionParquetLeafProjectionSource>()
        .is_none()
        && updated_scan
            .file_source
            .as_any()
            .downcast_ref::<ParquetSource>()
            .is_some();

    if !schema_changed && !should_swap_to_leaf_source {
        return Ok(plan);
    }

    let scan_statistics = updated_scan
        .file_source
        .statistics()
        .unwrap_or_else(|_| datafusion_common::Statistics::new_unknown(pruned.as_ref()));

    let mut updated_source = updated_scan
        .file_source
        .with_statistics(scan_statistics.clone())
        .with_schema(updated_scan.table_schema.clone());

    if should_swap_to_leaf_source
        && let Some(parquet_source) = updated_source.as_any().downcast_ref::<ParquetSource>()
    {
        let statistics = if schema_changed {
            datafusion_common::Statistics::new_unknown(pruned.as_ref())
        } else {
            scan_statistics
        };
        updated_source = Arc::new(JsonFusionParquetLeafProjectionSource::from_parquet_source(
            parquet_source,
        ))
        .with_statistics(statistics)
        .with_schema(updated_scan.table_schema.clone());
    }

    updated_scan.file_source = updated_source;

    let updated_exec = scan
        .clone()
        .with_data_source(Arc::new(updated_scan) as Arc<dyn DataSource>);

    Ok(Arc::new(updated_exec))
}

fn prune_file_schema(
    file_schema: &SchemaRef,
    requirements: &HashMap<String, ColumnRequirements>,
) -> Result<SchemaRef> {
    let mut changed = false;
    let mut fields = Vec::with_capacity(file_schema.fields().len());

    for field in file_schema.fields().iter() {
        let Some(req) = requirements.get(field.name()) else {
            fields.push(Arc::clone(field));
            continue;
        };

        let DataType::Struct(_) = field.data_type() else {
            fields.push(Arc::clone(field));
            continue;
        };

        let pruned_field = prune_field(field, &req.root);
        changed |= field.as_ref() != pruned_field.as_ref();
        fields.push(pruned_field);
    }

    if !changed {
        return Ok(Arc::clone(file_schema));
    }

    Ok(Arc::new(Schema::new_with_metadata(
        fields,
        file_schema.metadata().clone(),
    )))
}

fn prune_field(field: &FieldRef, req: &PathNode) -> FieldRef {
    if req.children.is_empty() || req.full || is_variant_field(field.as_ref()) {
        return Arc::clone(field);
    }

    let DataType::Struct(children) = field.data_type() else {
        return Arc::clone(field);
    };

    let mut new_children = Vec::new();
    for child in children.iter() {
        let Some(child_req) = req.children.get(child.name()) else {
            continue;
        };
        new_children.push(prune_field(child, child_req));
    }

    let mut updated = field.as_ref().clone();
    updated.set_data_type(DataType::Struct(new_children.into()));
    Arc::new(updated)
}

fn is_variant_field(field: &Field) -> bool {
    field
        .extension_type_name()
        .is_some_and(|name| name == "arrow.parquet.variant")
}

fn count_leaf_fields(data_type: &DataType) -> usize {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| count_leaf_fields(field.data_type()))
            .sum(),
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            count_leaf_fields(field.data_type())
        }
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
    use datafusion::datasource::object_store::ObjectStoreUrl;
    use datafusion::datasource::physical_plan::ParquetSource;
    use datafusion::physical_plan::projection::ProjectionExpr;
    use datafusion_common::Constraints;

    use super::*;
    use crate::get_field_typed::get_field_typed_udf;

    fn jsonfusion_field(name: &str, data_type: DataType) -> FieldRef {
        let mut metadata = HashMap::new();
        metadata.insert("JSONFUSION".to_string(), "true".to_string());
        Arc::new(Field::new(name, data_type, true).with_metadata(metadata))
    }

    #[test]
    fn test_prune_struct_field_to_used_path() -> Result<()> {
        let data = jsonfusion_field(
            "data",
            DataType::Struct(
                vec![
                    Arc::new(Field::new(
                        "commit",
                        DataType::Struct(
                            vec![
                                Arc::new(Field::new("collection", DataType::Utf8, true)),
                                Arc::new(Field::new("other", DataType::Int32, true)),
                            ]
                            .into(),
                        ),
                        true,
                    )),
                    Arc::new(Field::new("did", DataType::Utf8, true)),
                ]
                .into(),
            ),
        );
        let file_schema = Arc::new(Schema::new(vec![data]));

        let mut requirements = HashMap::new();
        let mut req = ColumnRequirements::default();
        insert_path(&mut req.root, "commit.collection");
        requirements.insert("data".to_string(), req);

        let pruned = prune_file_schema(&file_schema, &requirements)?;
        let field = pruned.field_with_name("data").unwrap();
        let DataType::Struct(fields) = field.data_type() else {
            panic!("expected struct");
        };
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name(), "commit");
        let DataType::Struct(commit_fields) = fields[0].data_type() else {
            panic!("expected commit struct");
        };
        assert_eq!(commit_fields.len(), 1);
        assert_eq!(commit_fields[0].name(), "collection");
        Ok(())
    }

    #[test]
    fn test_skips_pruning_when_column_used_elsewhere() {
        let mut requirements = HashMap::new();
        let mut req = ColumnRequirements {
            used_elsewhere: true,
            ..Default::default()
        };
        insert_path(&mut req.root, "commit.collection");
        requirements.insert("data".to_string(), req);

        let filtered = requirements
            .into_iter()
            .filter(|(_, req)| {
                !req.used_elsewhere && !req.full_column && !req.root.children.is_empty()
            })
            .collect::<HashMap<_, _>>();

        assert!(filtered.is_empty());
    }

    #[test]
    fn test_prune_preserves_variant_field() {
        let mut metadata = HashMap::new();
        metadata.insert(
            arrow_schema::extension::EXTENSION_TYPE_NAME_KEY.to_string(),
            "arrow.parquet.variant".to_string(),
        );
        let variant = Arc::new(
            Field::new(
                "subject",
                DataType::Struct(
                    vec![
                        Arc::new(Field::new("metadata", DataType::BinaryView, false)),
                        Arc::new(Field::new("value", DataType::BinaryView, false)),
                    ]
                    .into(),
                ),
                true,
            )
            .with_metadata(metadata),
        );
        let data = jsonfusion_field("data", DataType::Struct(vec![variant.clone()].into()));
        let file_schema = Arc::new(Schema::new(vec![data]));

        let mut requirements = HashMap::new();
        let mut req = ColumnRequirements::default();
        insert_path(&mut req.root, "subject.some.nested.path");
        requirements.insert("data".to_string(), req);

        let pruned = prune_file_schema(&file_schema, &requirements).unwrap();
        let data = pruned.field_with_name("data").unwrap();
        let DataType::Struct(fields) = data.data_type() else {
            panic!("expected struct");
        };
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name(), "subject");
        assert_eq!(fields[0].data_type(), variant.data_type());
    }

    fn get_field_typed_physical_expr(
        input_schema: &SchemaRef,
        root_column_name: &str,
        root_column_idx: usize,
        path: &str,
    ) -> Arc<dyn PhysicalExpr> {
        let udf = Arc::new(get_field_typed_udf());
        let config_options = Arc::new(ConfigOptions::new());
        let root = Arc::new(Column::new(root_column_name, root_column_idx));
        let path = Arc::new(Literal::new(ScalarValue::Utf8(Some(path.to_string()))));
        let typed_null = Arc::new(Literal::new(ScalarValue::Utf8(None)));

        Arc::new(
            ScalarFunctionExpr::try_new(
                Arc::clone(&udf),
                vec![root, path, typed_null],
                input_schema.as_ref(),
                config_options,
            )
            .expect("get_field_typed physical expr"),
        )
    }

    fn test_scan(file_schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
        let table_schema = TableSchema::new(Arc::clone(&file_schema), vec![]);
        let file_source = Arc::new(ParquetSource::default())
            .with_statistics(datafusion_common::Statistics::new_unknown(
                file_schema.as_ref(),
            ))
            .with_schema(table_schema.clone());
        let file_scan = FileScanConfig {
            object_store_url: ObjectStoreUrl::local_filesystem(),
            table_schema,
            file_groups: Vec::new(),
            constraints: Constraints::default(),
            projection_exprs: None,
            limit: None,
            output_ordering: Vec::new(),
            file_compression_type: FileCompressionType::UNCOMPRESSED,
            new_lines_in_values: false,
            file_source,
            batch_size: None,
            expr_adapter_factory: None,
        };
        Arc::new(DataSourceExec::new(Arc::new(file_scan)))
    }

    #[test]
    fn test_prune_paths_not_blocked_by_internal_projection_passthrough() -> Result<()> {
        let file_schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("did", DataType::Utf8, true)),
                    Arc::new(Field::new("kind", DataType::Utf8, true)),
                ]
                .into(),
            ),
            true,
        )]));

        let scan = test_scan(Arc::clone(&file_schema));
        let internal_input_schema = scan.schema();
        let internal = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr {
                    expr: get_field_typed_physical_expr(&internal_input_schema, "data", 0, "kind"),
                    alias: "kind".to_string(),
                },
                ProjectionExpr {
                    expr: Arc::new(Column::new("data", 0)),
                    alias: "data".to_string(),
                },
            ],
            scan,
        )?);

        let output_input_schema = internal.schema();
        let output = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr {
                expr: get_field_typed_physical_expr(&output_input_schema, "data", 1, "did"),
                alias: "did".to_string(),
            }],
            internal,
        )?);

        let output: Arc<dyn ExecutionPlan> = output;
        let requirements = collect_jsonfusion_path_requirements(&output)?
            .expect("plan should be supported for requirements collection");
        assert!(requirements.contains_key("data"));
        Ok(())
    }

    #[test]
    fn test_prune_paths_blocked_when_column_is_output() -> Result<()> {
        let file_schema = Arc::new(Schema::new(vec![Field::new(
            "data",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("did", DataType::Utf8, true)),
                    Arc::new(Field::new("kind", DataType::Utf8, true)),
                ]
                .into(),
            ),
            true,
        )]));

        let scan = test_scan(Arc::clone(&file_schema));
        let internal = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr {
                expr: Arc::new(Column::new("data", 0)),
                alias: "data".to_string(),
            }],
            scan,
        )?);

        let output_input_schema = internal.schema();
        let output = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr {
                    expr: Arc::new(Column::new("data", 0)),
                    alias: "data_out".to_string(),
                },
                ProjectionExpr {
                    expr: get_field_typed_physical_expr(&output_input_schema, "data", 0, "did"),
                    alias: "did".to_string(),
                },
            ],
            internal,
        )?);

        let output: Arc<dyn ExecutionPlan> = output;
        let requirements = collect_jsonfusion_path_requirements(&output)?
            .expect("plan should be supported for requirements collection");
        assert!(requirements.is_empty());
        Ok(())
    }
}
