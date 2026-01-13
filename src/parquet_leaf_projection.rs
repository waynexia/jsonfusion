use std::any::Any;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::{self, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use arrow::array::{
    ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef, TimeUnit};
use datafusion::common::config::ConfigOptions;
use datafusion::datasource::listing::{FileRange, PartitionedFile};
use datafusion::datasource::physical_plan::parquet::{
    DefaultParquetFileReaderFactory, ParquetAccessPlan,
};
use datafusion::datasource::physical_plan::{
    FileGroup, FileOpenFuture, FileOpener, FileScanConfig, FileSource, ParquetFileReaderFactory,
    ParquetSource,
};
use datafusion::datasource::schema_adapter::{DefaultSchemaAdapterFactory, SchemaAdapterFactory};
use datafusion::datasource::table_schema::TableSchema;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::utils::reassign_expr_columns;
use datafusion::physical_expr::{LexOrdering, ScalarFunctionExpr, conjunction, split_conjunction};
use datafusion::physical_plan::filter::batch_filter;
use datafusion::physical_plan::filter_pushdown::{FilterPushdownPropagation, PushedDown};
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet};
use datafusion_common::{DataFusionError, Result, ScalarValue, Statistics};
use datafusion_pruning::{PruningPredicate, build_pruning_predicate};
use futures::TryStreamExt;
use futures::stream::{BoxStream, StreamExt};
use object_store::ObjectStore;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelector,
};
use parquet::arrow::async_reader::ParquetRecordBatchStreamBuilder;
use parquet::bloom_filter::Sbbf;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::offset_index::PageLocation;
use parquet::schema::types::SchemaDescriptor;
use tokio::sync::OnceCell;

#[derive(Debug, Clone)]
struct ScanCacheConfig {
    enabled: bool,
    max_bytes: usize,
}

const DEFAULT_SCAN_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

static SCAN_CACHE_CONFIG: OnceLock<ScanCacheConfig> = OnceLock::new();

pub fn set_scan_cache_config(enabled: bool, max_bytes: usize) {
    let _ = SCAN_CACHE_CONFIG.set(ScanCacheConfig { enabled, max_bytes });
}

fn scan_cache_config() -> &'static ScanCacheConfig {
    SCAN_CACHE_CONFIG.get_or_init(|| ScanCacheConfig {
        enabled: true,
        max_bytes: DEFAULT_SCAN_CACHE_MAX_BYTES,
    })
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ScanCacheKey {
    location: String,
    size: u64,
    last_modified_ms: i64,
    schema_hash: u64,
    range_start: Option<i64>,
    range_end: Option<i64>,
    predicate: Option<String>,
}

#[derive(Debug)]
struct ScanCacheEntry {
    batches: Arc<Vec<RecordBatch>>,
    bytes: usize,
}

#[derive(Debug)]
struct ScanCache {
    max_bytes: usize,
    current_bytes: usize,
    entries: HashMap<ScanCacheKey, ScanCacheEntry>,
    order: VecDeque<ScanCacheKey>,
}

impl ScanCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            current_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &ScanCacheKey) -> Option<Arc<Vec<RecordBatch>>> {
        let batches = self
            .entries
            .get(key)
            .map(|entry| Arc::clone(&entry.batches))?;
        self.touch(key);
        Some(batches)
    }

    fn insert(&mut self, key: ScanCacheKey, batches: Vec<RecordBatch>) {
        if self.max_bytes == 0 {
            return;
        }

        let bytes = batches.iter().map(RecordBatch::get_array_memory_size).sum();
        if bytes > self.max_bytes {
            return;
        }

        if let Some(existing) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(existing.bytes);
            self.order.retain(|k| k != &key);
        }

        while self.current_bytes + bytes > self.max_bytes {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&evict_key) {
                self.current_bytes = self.current_bytes.saturating_sub(evicted.bytes);
            }
        }

        self.current_bytes += bytes;
        self.order.push_back(key.clone());
        self.entries.insert(
            key,
            ScanCacheEntry {
                batches: Arc::new(batches),
                bytes,
            },
        );
    }

    fn touch(&mut self, key: &ScanCacheKey) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.clone());
        }
    }
}

static SCAN_CACHE: LazyLock<Mutex<ScanCache>> =
    LazyLock::new(|| Mutex::new(ScanCache::new(scan_cache_config().max_bytes)));

type ParquetMetadataCell = Arc<OnceCell<Arc<ArrowReaderMetadata>>>;

static PARQUET_METADATA_CACHE: LazyLock<
    Mutex<HashMap<ParquetMetadataCacheKey, ParquetMetadataCell>>,
> = LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ParquetMetadataCacheKey {
    location: String,
    size: u64,
    last_modified_ms: i64,
    page_index: bool,
}

fn schema_hash(schema: &Schema) -> u64 {
    use std::collections::hash_map::DefaultHasher;

    let mut hasher = DefaultHasher::new();
    schema.fields().len().hash(&mut hasher);
    for field in schema.fields().iter() {
        hash_field(field.as_ref(), &mut hasher);
    }
    let mut schema_metadata = schema.metadata().iter().collect::<Vec<_>>();
    schema_metadata.sort_by(|(k1, _), (k2, _)| k1.cmp(k2));
    for (key, value) in schema_metadata {
        key.hash(&mut hasher);
        value.hash(&mut hasher);
    }
    hasher.finish()
}

fn stable_predicate_display(expr: &Arc<dyn datafusion::physical_expr::PhysicalExpr>) -> String {
    strip_physical_expr_column_indices(&expr.to_string())
}

fn strip_physical_expr_column_indices(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '@' && chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            while chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                chars.next();
            }
            continue;
        }
        out.push(ch);
    }
    out
}

fn hash_field(field: &arrow_schema::Field, hasher: &mut impl Hasher) {
    field.name().hash(hasher);
    field.data_type().hash(hasher);
    field.is_nullable().hash(hasher);
    let mut metadata = field.metadata().iter().collect::<Vec<_>>();
    metadata.sort_by(|(k1, _), (k2, _)| k1.cmp(k2));
    for (key, value) in metadata {
        key.hash(hasher);
        value.hash(hasher);
    }
}

struct ScanCacheStream {
    inner: BoxStream<'static, Result<RecordBatch>>,
    key: ScanCacheKey,
    cached: bool,
    finished: bool,
    batches: Vec<RecordBatch>,
}

impl ScanCacheStream {
    fn new(inner: BoxStream<'static, Result<RecordBatch>>, key: ScanCacheKey) -> Self {
        Self {
            inner,
            key,
            cached: false,
            finished: false,
            batches: Vec::new(),
        }
    }

    fn cache(&mut self) {
        if self.cached {
            return;
        }
        self.cached = true;

        let mut cache = SCAN_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.insert(self.key.clone(), std::mem::take(&mut self.batches));
    }
}

impl futures::Stream for ScanCacheStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.finished {
            return std::task::Poll::Ready(None);
        }

        match self.inner.as_mut().poll_next(cx) {
            std::task::Poll::Ready(Some(Ok(batch))) => {
                self.batches.push(batch.clone());
                std::task::Poll::Ready(Some(Ok(batch)))
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                self.finished = true;
                std::task::Poll::Ready(Some(Err(err)))
            }
            std::task::Poll::Ready(None) => {
                self.finished = true;
                self.cache();
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

struct TakeRowsStream {
    inner: BoxStream<'static, Result<RecordBatch>>,
    remaining: usize,
    finished: bool,
}

impl TakeRowsStream {
    fn new(inner: BoxStream<'static, Result<RecordBatch>>, limit: usize) -> Self {
        Self {
            inner,
            remaining: limit,
            finished: false,
        }
    }
}

impl futures::Stream for TakeRowsStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.finished || self.remaining == 0 {
            self.finished = true;
            return std::task::Poll::Ready(None);
        }

        match self.inner.as_mut().poll_next(cx) {
            std::task::Poll::Ready(Some(Ok(batch))) => {
                let rows = batch.num_rows();
                if rows <= self.remaining {
                    self.remaining -= rows;
                    if self.remaining == 0 {
                        self.finished = true;
                    }
                    std::task::Poll::Ready(Some(Ok(batch)))
                } else {
                    let sliced = batch.slice(0, self.remaining);
                    self.remaining = 0;
                    self.finished = true;
                    std::task::Poll::Ready(Some(Ok(sliced)))
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                self.finished = true;
                std::task::Poll::Ready(Some(Err(err)))
            }
            std::task::Poll::Ready(None) => {
                self.finished = true;
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

async fn parquet_metadata_for_reader(
    reader: &mut Box<dyn parquet::arrow::async_reader::AsyncFileReader>,
    key: ParquetMetadataCacheKey,
    options: ArrowReaderOptions,
) -> Result<Arc<ArrowReaderMetadata>> {
    let cell = {
        let mut cache = PARQUET_METADATA_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache
            .entry(key)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone()
    };

    let metadata = cell
        .get_or_try_init(|| async {
            let metadata = ArrowReaderMetadata::load_async(reader, options)
                .await
                .map_err(|e| {
                    DataFusionError::Execution(format!("Failed to load parquet metadata: {e}"))
                })?;
            Ok::<_, DataFusionError>(Arc::new(metadata))
        })
        .await?;

    Ok(Arc::clone(metadata))
}

#[derive(Debug, Clone)]
pub struct JsonFusionParquetLeafProjectionSource {
    metrics: ExecutionPlanMetricsSet,
    schema_adapter_factory: Option<Arc<dyn SchemaAdapterFactory>>,
    parquet_file_reader_factory: Option<Arc<dyn ParquetFileReaderFactory>>,
    batch_size: Option<usize>,
    projected_statistics: Option<Statistics>,
    table_schema: Option<TableSchema>,
    predicate: Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>>,
    predicate_display: Option<String>,
    enable_row_group_stats_pruning: bool,
    enable_bloom_filter: bool,
    enable_page_index: bool,
}

impl JsonFusionParquetLeafProjectionSource {
    pub fn from_parquet_source(source: &ParquetSource) -> Self {
        let predicate = source.filter();
        Self {
            metrics: source.metrics().clone(),
            schema_adapter_factory: source.schema_adapter_factory(),
            parquet_file_reader_factory: source.parquet_file_reader_factory().cloned(),
            batch_size: None,
            projected_statistics: None,
            table_schema: None,
            predicate_display: predicate.as_ref().map(stable_predicate_display),
            predicate,
            enable_row_group_stats_pruning: source.table_parquet_options().global.pruning,
            enable_bloom_filter: source.table_parquet_options().global.bloom_filter_on_read,
            enable_page_index: source.table_parquet_options().global.enable_page_index,
        }
    }

    fn schema_adapter_factory_or_default(&self) -> Arc<dyn SchemaAdapterFactory> {
        self.schema_adapter_factory
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultSchemaAdapterFactory) as _)
    }
}

impl FileSource for JsonFusionParquetLeafProjectionSource {
    fn create_file_opener(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Arc<dyn FileOpener> {
        let projection = base_config
            .file_column_projection_indices()
            .unwrap_or_else(|| (0..base_config.file_schema().fields().len()).collect());

        let batch_size = self
            .batch_size
            .expect("batch size must be set before creating opener");

        let parquet_file_reader_factory = self
            .parquet_file_reader_factory
            .clone()
            .unwrap_or_else(|| Arc::new(DefaultParquetFileReaderFactory::new(object_store)) as _);

        Arc::new(JsonFusionParquetLeafProjectionOpener {
            partition_index: partition,
            projection: Arc::from(projection),
            batch_size,
            limit: base_config.limit,
            logical_file_schema: Arc::clone(base_config.file_schema()),
            schema_adapter_factory: self.schema_adapter_factory_or_default(),
            parquet_file_reader_factory,
            predicate: self.predicate.clone(),
            predicate_display: self.predicate_display.clone(),
            enable_row_group_stats_pruning: self.enable_row_group_stats_pruning,
            enable_bloom_filter: self.enable_bloom_filter,
            enable_page_index: self.enable_page_index,
            metrics: self.metrics.clone(),
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut updated = self.clone();
        updated.batch_size = Some(batch_size);
        Arc::new(updated)
    }

    fn with_schema(&self, schema: TableSchema) -> Arc<dyn FileSource> {
        let mut updated = self.clone();
        updated.table_schema = Some(schema);
        Arc::new(updated)
    }

    fn with_projection(&self, _config: &FileScanConfig) -> Arc<dyn FileSource> {
        Arc::new(self.clone())
    }

    fn with_statistics(&self, statistics: Statistics) -> Arc<dyn FileSource> {
        let mut updated = self.clone();
        updated.projected_statistics = Some(statistics);
        Arc::new(updated)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    fn filter(&self) -> Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>> {
        self.predicate.clone()
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn datafusion::physical_expr::PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        if self.table_schema.is_none() || filters.is_empty() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }

        let predicate = match self.predicate.clone() {
            Some(existing) => conjunction(std::iter::once(existing).chain(filters.iter().cloned())),
            None => conjunction(filters.iter().cloned()),
        };

        let mut updated = self.clone();
        updated.predicate = Some(predicate);
        updated.predicate_display = updated.predicate.as_ref().map(stable_predicate_display);

        Ok(FilterPushdownPropagation::with_parent_pushdown_result(vec![
            PushedDown::Yes;
            filters.len()
        ])
        .with_updated_node(Arc::new(updated)))
    }

    fn statistics(&self) -> Result<Statistics> {
        self.projected_statistics
            .clone()
            .ok_or_else(|| DataFusionError::Internal("projected_statistics must be set".into()))
    }

    fn file_type(&self) -> &str {
        "parquet"
    }

    fn fmt_extra(
        &self,
        _t: datafusion::physical_plan::DisplayFormatType,
        _f: &mut Formatter,
    ) -> fmt::Result {
        Ok(())
    }

    fn with_schema_adapter_factory(
        &self,
        factory: Arc<dyn SchemaAdapterFactory>,
    ) -> Result<Arc<dyn FileSource>> {
        let mut updated = self.clone();
        updated.schema_adapter_factory = Some(factory);
        Ok(Arc::new(updated))
    }

    fn schema_adapter_factory(&self) -> Option<Arc<dyn SchemaAdapterFactory>> {
        self.schema_adapter_factory.clone()
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        repartition_file_min_size: usize,
        output_ordering: Option<LexOrdering>,
        config: &FileScanConfig,
    ) -> Result<Option<FileScanConfig>> {
        if config.file_compression_type.is_compressed() || config.new_lines_in_values {
            return Ok(None);
        }

        if output_ordering.is_some() {
            return Ok(None);
        }

        let has_ranges = config
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .any(|file| file.range.is_some());
        if has_ranges {
            return Ok(None);
        }

        let mut files = config
            .file_groups
            .iter()
            .flat_map(|group| group.iter().cloned())
            .collect::<Vec<_>>();
        let total_size = files.iter().map(|file| file.object_meta.size).sum::<u64>();
        if total_size == 0 || total_size < repartition_file_min_size as u64 {
            return Ok(None);
        }

        if files.len() == 1 {
            let file = files.pop().expect("files.len() == 1");
            let min_partition_bytes = (repartition_file_min_size.max(1)) as u64;
            let max_partitions_by_min_size =
                usize::try_from(file.object_meta.size.div_ceil(min_partition_bytes))
                    .unwrap_or(target_partitions)
                    .max(1);
            let target_partitions = target_partitions.max(1).min(max_partitions_by_min_size);
            let target_partition_size = file
                .object_meta
                .size
                .div_ceil(target_partitions as u64)
                .max(1);

            let mut produced_files: Vec<(usize, PartitionedFile)> = Vec::new();
            let mut current_partition_index: usize = 0;
            let mut current_partition_size: u64 = 0;
            let mut range_start: u64 = 0;

            while range_start < file.object_meta.size {
                let range_end = std::cmp::min(
                    range_start + (target_partition_size - current_partition_size),
                    file.object_meta.size,
                );

                let mut produced = file.clone();
                produced.range = Some(FileRange {
                    start: range_start as i64,
                    end: range_end as i64,
                });
                produced_files.push((current_partition_index, produced));

                if current_partition_size + (range_end - range_start) >= target_partition_size {
                    current_partition_index += 1;
                    current_partition_size = 0;
                } else {
                    current_partition_size += range_end - range_start;
                }

                range_start = range_end;
            }

            let mut file_groups = Vec::<FileGroup>::new();
            for (partition_idx, file) in produced_files {
                while file_groups.len() <= partition_idx {
                    file_groups.push(FileGroup::new(Vec::new()));
                }
                file_groups[partition_idx].push(file);
            }

            let mut source = config.clone();
            source.file_groups = file_groups;
            return Ok(Some(source));
        }

        let partitions = target_partitions.min(files.len());
        let mut file_groups = (0..partitions)
            .map(|_| FileGroup::new(Vec::new()))
            .collect::<Vec<_>>();
        let mut group_sizes = vec![0u64; partitions];

        for file in files.drain(..) {
            let next_partition = group_sizes
                .iter()
                .enumerate()
                .min_by_key(|(_, size)| *size)
                .map(|(idx, _)| idx)
                .expect("partitions is non-empty");
            group_sizes[next_partition] += file.object_meta.size;
            file_groups[next_partition].push(file);
        }

        let mut source = config.clone();
        source.file_groups = file_groups;
        Ok(Some(source))
    }
}

#[derive(Debug)]
struct JsonFusionParquetLeafProjectionOpener {
    partition_index: usize,
    projection: Arc<[usize]>,
    batch_size: usize,
    limit: Option<usize>,
    logical_file_schema: SchemaRef,
    schema_adapter_factory: Arc<dyn SchemaAdapterFactory>,
    parquet_file_reader_factory: Arc<dyn ParquetFileReaderFactory>,
    predicate: Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>>,
    predicate_display: Option<String>,
    enable_row_group_stats_pruning: bool,
    enable_bloom_filter: bool,
    enable_page_index: bool,
    metrics: ExecutionPlanMetricsSet,
}

impl FileOpener for JsonFusionParquetLeafProjectionOpener {
    fn open(&self, partitioned_file: PartitionedFile) -> Result<FileOpenFuture> {
        let partition_index = self.partition_index;
        let projection = Arc::clone(&self.projection);
        let batch_size = self.batch_size;
        let limit = self.limit;
        let logical_file_schema = Arc::clone(&self.logical_file_schema);
        let schema_adapter_factory = Arc::clone(&self.schema_adapter_factory);
        let parquet_file_reader_factory = Arc::clone(&self.parquet_file_reader_factory);
        let predicate = self.predicate.clone();
        let enable_row_group_stats_pruning = self.enable_row_group_stats_pruning;
        let enable_bloom_filter = self.enable_bloom_filter;
        let enable_page_index = self.enable_page_index;
        let metrics = self.metrics.clone();
        let file_range = partitioned_file.range.clone();
        let output_projection = projection.iter().copied().collect::<Vec<_>>();
        let output_schema = SchemaRef::from(logical_file_schema.project(&output_projection)?);

        let scan_cache_key = if scan_cache_config().enabled && limit.is_none() {
            Some(ScanCacheKey {
                location: partitioned_file.object_meta.location.to_string(),
                size: partitioned_file.object_meta.size,
                last_modified_ms: partitioned_file
                    .object_meta
                    .last_modified
                    .timestamp_millis(),
                schema_hash: schema_hash(output_schema.as_ref()),
                range_start: file_range.as_ref().map(|range| range.start),
                range_end: file_range.as_ref().map(|range| range.end),
                predicate: self.predicate_display.clone(),
            })
        } else {
            None
        };

        let parquet_metadata_key = ParquetMetadataCacheKey {
            location: partitioned_file.object_meta.location.to_string(),
            size: partitioned_file.object_meta.size,
            last_modified_ms: partitioned_file
                .object_meta
                .last_modified
                .timestamp_millis(),
            page_index: false,
        };

        if let Some(key) = scan_cache_key.as_ref()
            && let Some(batches) = SCAN_CACHE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(key)
        {
            let stream = futures::stream::iter((*batches).clone().into_iter().map(Ok)).boxed();
            return Ok(Box::pin(async move { Ok(stream) }));
        }

        Ok(Box::pin(async move {
            let mut read_projection: Vec<usize> = output_projection.clone();
            let mut additional_projection = Vec::new();
            if let Some(predicate) = predicate.as_ref() {
                collect_column_names(predicate, &mut additional_projection);
                for name in additional_projection {
                    let idx = logical_file_schema.index_of(&name).map_err(|e| {
                        DataFusionError::Execution(format!(
                            "Filter refers to missing column '{name}': {e}"
                        ))
                    })?;
                    if !read_projection.contains(&idx) {
                        read_projection.push(idx);
                    }
                }
            }

            let output_positions: Option<Arc<Vec<usize>>> = if read_projection == output_projection
            {
                None
            } else {
                let mut position_by_index = HashMap::<usize, usize>::new();
                for (pos, idx) in read_projection.iter().copied().enumerate() {
                    position_by_index.insert(idx, pos);
                }
                let positions = output_projection
                    .iter()
                    .copied()
                    .map(|idx| {
                        position_by_index.get(&idx).copied().ok_or_else(|| {
                            DataFusionError::Execution(format!(
                                "Missing output column index {idx} in filter projection"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(Arc::new(positions))
            };

            let read_schema = SchemaRef::from(logical_file_schema.project(&read_projection)?);
            let schema_adapter = schema_adapter_factory
                .create(Arc::clone(&read_schema), Arc::clone(&logical_file_schema));

            let metadata_size_hint = partitioned_file.metadata_size_hint;
            let async_reader: Box<dyn parquet::arrow::async_reader::AsyncFileReader> =
                parquet_file_reader_factory.create_reader(
                    partition_index,
                    partitioned_file,
                    metadata_size_hint,
                    &metrics,
                )?;

            let mut async_reader = async_reader;
            let base_options = ArrowReaderOptions::new().with_page_index(false);
            let mut metadata = parquet_metadata_for_reader(
                &mut async_reader,
                parquet_metadata_key.clone(),
                base_options,
            )
            .await?;

            let mut page_pruning_predicates = Vec::new();
            if enable_page_index && let Some(predicate) = predicate.as_ref() {
                page_pruning_predicates = build_page_pruning_predicates(
                    metadata.parquet_schema(),
                    &logical_file_schema,
                    predicate,
                )?;

                let has_page_index = metadata.metadata().column_index().is_some()
                    && metadata.metadata().offset_index().is_some();
                if !page_pruning_predicates.is_empty() && !has_page_index {
                    let mut page_key = parquet_metadata_key.clone();
                    page_key.page_index = true;
                    let page_options = ArrowReaderOptions::new().with_page_index(true);
                    metadata =
                        parquet_metadata_for_reader(&mut async_reader, page_key, page_options)
                            .await?;
                }

                if metadata.metadata().column_index().is_none()
                    || metadata.metadata().offset_index().is_none()
                {
                    page_pruning_predicates.clear();
                }
            }

            let mut row_groups = if let Some(range) = file_range.as_ref() {
                row_groups_for_range(metadata.metadata().as_ref(), range)
            } else {
                (0..metadata.metadata().row_groups().len()).collect()
            };

            if row_groups.is_empty() {
                return Ok(futures::stream::empty().boxed());
            }

            let mut builder = ParquetRecordBatchStreamBuilder::new_with_metadata(
                async_reader,
                (*metadata).clone(),
            );

            if row_groups.len() > 1
                && (enable_row_group_stats_pruning || enable_bloom_filter)
                && let Some(predicate) = predicate.as_ref()
                && let Some(pruned) = prune_row_groups_by_predicate(
                    &mut builder,
                    metadata.as_ref(),
                    &logical_file_schema,
                    predicate,
                    &row_groups,
                    enable_row_group_stats_pruning,
                    enable_bloom_filter,
                )
                .await?
            {
                row_groups = pruned;
                if row_groups.is_empty() {
                    return Ok(futures::stream::empty().boxed());
                }
            }

            let mut access_plan =
                ParquetAccessPlan::new_none(metadata.metadata().row_groups().len());
            for row_group_idx in &row_groups {
                access_plan.scan(*row_group_idx);
            }

            if !page_pruning_predicates.is_empty() {
                apply_page_pruning(
                    &mut access_plan,
                    metadata.metadata().as_ref(),
                    &page_pruning_predicates,
                )?;
            }

            let row_group_indexes = access_plan.row_group_indexes();
            if row_group_indexes.is_empty() {
                return Ok(futures::stream::empty().boxed());
            }

            builder = builder.with_row_groups(row_group_indexes);

            if let Some(row_selection) =
                access_plan.into_overall_row_selection(metadata.metadata().row_groups())?
            {
                builder = builder.with_row_selection(row_selection);
            }

            let physical_file_schema = Arc::clone(builder.schema());
            let (schema_mapping, adapted_projections) =
                schema_adapter.map_schema(&physical_file_schema)?;

            let parquet_schema = builder.parquet_schema();
            let mask = build_leaf_projection_mask(
                parquet_schema,
                physical_file_schema.as_ref(),
                read_schema.as_ref(),
                &adapted_projections,
            );

            builder = builder.with_projection(mask).with_batch_size(batch_size);
            if predicate.is_none()
                && let Some(limit) = limit
            {
                builder = builder.with_limit(limit);
            }

            let predicate = match predicate {
                Some(predicate) => Some(reassign_expr_columns(predicate, read_schema.as_ref())?),
                None => None,
            };
            let limit_after_filter = predicate.is_some().then_some(limit).flatten();

            let stream = builder.build()?;
            let stream = stream
                .map_err(DataFusionError::from)
                .map(move |b| b.and_then(|b| schema_mapping.map_batch(b)))
                .try_filter_map(move |batch| {
                    let predicate = predicate.clone();
                    let output_schema = Arc::clone(&output_schema);
                    let output_positions = output_positions.clone();
                    async move {
                        let batch = if let Some(predicate) = predicate.as_ref() {
                            batch_filter(&batch, predicate)?
                        } else {
                            batch
                        };

                        if batch.num_rows() == 0 {
                            Ok(None)
                        } else {
                            match output_positions {
                                None => Ok(Some(batch)),
                                Some(_output_positions) if output_schema.fields().is_empty() => {
                                    let options = RecordBatchOptions::new()
                                        .with_row_count(Some(batch.num_rows()));
                                    Ok(Some(
                                        RecordBatch::try_new_with_options(
                                            output_schema,
                                            Vec::new(),
                                            &options,
                                        )
                                        .map_err(DataFusionError::from)?,
                                    ))
                                }
                                Some(output_positions) => {
                                    let columns = output_positions
                                        .iter()
                                        .map(|pos| batch.column(*pos).clone())
                                        .collect::<Vec<_>>();
                                    Ok(Some(RecordBatch::try_new(output_schema, columns)?))
                                }
                            }
                        }
                    }
                });

            let stream = stream.boxed();
            let stream: BoxStream<'static, Result<RecordBatch>> = match scan_cache_key {
                Some(key) => ScanCacheStream::new(stream, key).boxed(),
                None => stream,
            };
            let stream: BoxStream<'static, Result<RecordBatch>> = match limit_after_filter {
                Some(limit) => TakeRowsStream::new(stream, limit).boxed(),
                None => stream,
            };

            Ok(stream)
        }))
    }
}

fn collect_column_names(
    expr: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    out: &mut Vec<String>,
) {
    if let Some(column) = expr.as_any().downcast_ref::<Column>() {
        out.push(column.name().to_string());
    }

    for child in expr.children() {
        collect_column_names(child, out);
    }
}

#[derive(Debug, Clone)]
struct LeafColumnInfo {
    prune_idx: usize,
    parquet_leaf_idx: usize,
    data_type: DataType,
}

#[derive(Debug, Clone)]
struct PagePruningPredicate {
    pruning_predicate: PruningPredicate,
    column_name: String,
    parquet_leaf_idx: usize,
    data_type: DataType,
}

fn build_page_pruning_predicates(
    parquet_schema: &SchemaDescriptor,
    logical_file_schema: &SchemaRef,
    predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
) -> Result<Vec<PagePruningPredicate>> {
    let mut leaf_paths = HashSet::<String>::new();
    collect_get_field_typed_leaf_paths(logical_file_schema.as_ref(), predicate, &mut leaf_paths);
    if leaf_paths.is_empty() {
        return Ok(Vec::new());
    }

    let parquet_leaf_indices = parquet_leaf_path_to_index(parquet_schema);

    let mut fields: Vec<Field> = Vec::new();
    let mut columns: HashMap<String, LeafColumnInfo> = HashMap::new();

    for leaf_path in leaf_paths {
        let Some(parquet_leaf_idx) = parquet_leaf_indices.get(&leaf_path).copied() else {
            continue;
        };

        let Some((root, path)) = split_root_and_path(&leaf_path) else {
            continue;
        };
        let Some(leaf_type) = leaf_type_from_schema(logical_file_schema.as_ref(), root, path)
        else {
            continue;
        };
        let Some(pruning_type) = pruning_data_type(&leaf_type) else {
            continue;
        };

        // Only apply page index pruning for numeric/boolean columns.
        // PageIndex min/max values may be truncated for byte arrays and don't carry exactness flags.
        if matches!(pruning_type, DataType::Utf8) {
            continue;
        }

        let prune_idx = fields.len();
        fields.push(Field::new(leaf_path.clone(), pruning_type.clone(), true));
        columns.insert(
            leaf_path.clone(),
            LeafColumnInfo {
                prune_idx,
                parquet_leaf_idx,
                data_type: pruning_type,
            },
        );
    }

    if fields.is_empty() {
        return Ok(Vec::new());
    }

    let pruning_schema = Arc::new(Schema::new(fields));
    let rewritten = rewrite_get_field_typed_to_leaf_columns(
        logical_file_schema.as_ref(),
        Arc::clone(predicate),
        &columns,
    )?;

    let mut out = Vec::new();
    for conjunct in split_conjunction(&rewritten) {
        let pp = match PruningPredicate::try_new(Arc::clone(conjunct), Arc::clone(&pruning_schema))
        {
            Ok(pp) => pp,
            Err(_) => continue,
        };

        if pp.always_true() {
            continue;
        }

        let Some(column) = pp.required_columns().single_column() else {
            continue;
        };

        let column_name = column.name().to_string();
        let Some(info) = columns.get(&column_name) else {
            continue;
        };

        out.push(PagePruningPredicate {
            pruning_predicate: pp,
            column_name,
            parquet_leaf_idx: info.parquet_leaf_idx,
            data_type: info.data_type.clone(),
        });
    }

    Ok(out)
}

fn page_row_counts_for_locations(
    row_group_rows: usize,
    page_locations: &[PageLocation],
) -> Option<Vec<usize>> {
    let mut counts = Vec::with_capacity(page_locations.len());
    for pair in page_locations.windows(2) {
        let start = usize::try_from(pair[0].first_row_index).ok()?;
        let end = usize::try_from(pair[1].first_row_index).ok()?;
        let len = end.checked_sub(start)?;
        counts.push(len);
    }

    let last_start = usize::try_from(page_locations.last()?.first_row_index).ok()?;
    let last_len = row_group_rows.checked_sub(last_start)?;
    counts.push(last_len);

    Some(counts)
}

struct ParquetPagePruningStatistics<'a> {
    column_name: &'a str,
    data_type: &'a DataType,
    column_index: &'a ColumnIndexMetaData,
    page_row_counts: &'a [usize],
}

impl ParquetPagePruningStatistics<'_> {
    fn build_stats_array(&self, is_min: bool) -> Option<ArrayRef> {
        match self.data_type {
            DataType::Boolean => match self.column_index {
                ColumnIndexMetaData::BOOLEAN(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<bool>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<bool>>>()
                    };
                    any_value.then_some(Arc::new(BooleanArray::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Int8 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as i8);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i8>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as i8);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i8>>>()
                    };
                    any_value.then_some(Arc::new(Int8Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Int16 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as i16);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i16>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as i16);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i16>>>()
                    };
                    any_value.then_some(Arc::new(Int16Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Int32 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i32>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i32>>>()
                    };
                    any_value.then_some(Arc::new(Int32Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Int64 => match self.column_index {
                ColumnIndexMetaData::INT64(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i64>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i64>>>()
                    };
                    any_value.then_some(Arc::new(Int64Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Timestamp(unit, tz) => match self.column_index {
                ColumnIndexMetaData::INT64(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i64>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<i64>>>()
                    };

                    if !any_value {
                        return None;
                    }

                    let tz = tz.clone();
                    let array: ArrayRef =
                        match unit {
                            TimeUnit::Second => {
                                Arc::new(TimestampSecondArray::from(values).with_timezone_opt(tz))
                                    as ArrayRef
                            }
                            TimeUnit::Millisecond => Arc::new(
                                TimestampMillisecondArray::from(values).with_timezone_opt(tz),
                            ) as ArrayRef,
                            TimeUnit::Microsecond => Arc::new(
                                TimestampMicrosecondArray::from(values).with_timezone_opt(tz),
                            ) as ArrayRef,
                            TimeUnit::Nanosecond => Arc::new(
                                TimestampNanosecondArray::from(values).with_timezone_opt(tz),
                            ) as ArrayRef,
                        };

                    Some(array)
                }
                _ => None,
            },
            DataType::UInt8 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u8);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u8>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u8);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u8>>>()
                    };
                    any_value.then_some(Arc::new(UInt8Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::UInt16 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u16);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u16>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u16);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u16>>>()
                    };
                    any_value.then_some(Arc::new(UInt16Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::UInt32 => match self.column_index {
                ColumnIndexMetaData::INT32(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u32);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u32>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u32);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u32>>>()
                    };
                    any_value.then_some(Arc::new(UInt32Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::UInt64 => match self.column_index {
                ColumnIndexMetaData::INT64(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u64);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u64>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.map(|v| *v as u64);
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<u64>>>()
                    };
                    any_value.then_some(Arc::new(UInt64Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Float32 => match self.column_index {
                ColumnIndexMetaData::FLOAT(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<f32>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<f32>>>()
                    };
                    any_value.then_some(Arc::new(Float32Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            DataType::Float64 => match self.column_index {
                ColumnIndexMetaData::DOUBLE(index) => {
                    let mut any_value = false;
                    let values = if is_min {
                        index
                            .min_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<f64>>>()
                    } else {
                        index
                            .max_values_iter()
                            .map(|v| {
                                let v = v.copied();
                                any_value |= v.is_some();
                                v
                            })
                            .collect::<Vec<Option<f64>>>()
                    };
                    any_value.then_some(Arc::new(Float64Array::from(values)) as ArrayRef)
                }
                _ => None,
            },
            _ => None,
        }
    }
}

impl datafusion_common::pruning::PruningStatistics for ParquetPagePruningStatistics<'_> {
    fn min_values(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        (column.name == self.column_name)
            .then(|| self.build_stats_array(true))
            .flatten()
    }

    fn max_values(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        (column.name == self.column_name)
            .then(|| self.build_stats_array(false))
            .flatten()
    }

    fn num_containers(&self) -> usize {
        self.page_row_counts.len()
    }

    fn null_counts(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        if column.name != self.column_name {
            return None;
        }

        let counts = self.column_index.null_counts()?;
        let mut any_value = false;
        let values = counts
            .iter()
            .map(|count| {
                let count = u64::try_from(*count).ok();
                any_value |= count.is_some();
                count
            })
            .collect::<Vec<_>>();

        any_value.then_some(Arc::new(UInt64Array::from(values)) as ArrayRef)
    }

    fn row_counts(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        if column.name != self.column_name {
            return None;
        }

        let values = self
            .page_row_counts
            .iter()
            .map(|count| Some(*count as u64))
            .collect::<Vec<_>>();
        Some(Arc::new(UInt64Array::from(values)) as ArrayRef)
    }

    fn contained(
        &self,
        _column: &datafusion_common::Column,
        _values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}

fn apply_page_pruning(
    access_plan: &mut ParquetAccessPlan,
    parquet_metadata: &parquet::file::metadata::ParquetMetaData,
    predicates: &[PagePruningPredicate],
) -> Result<()> {
    if predicates.is_empty() {
        return Ok(());
    }

    let Some(column_index) = parquet_metadata.column_index() else {
        return Ok(());
    };
    let Some(offset_index) = parquet_metadata.offset_index() else {
        return Ok(());
    };

    let row_group_indexes = access_plan.row_group_indexes();
    for row_group_index in row_group_indexes {
        let row_group_meta = parquet_metadata
            .row_groups()
            .get(row_group_index)
            .ok_or_else(|| {
                DataFusionError::Execution(format!(
                    "Row group {row_group_index} missing from parquet metadata"
                ))
            })?;

        let row_group_rows = usize::try_from(row_group_meta.num_rows()).map_err(|e| {
            DataFusionError::Execution(format!(
                "Row group {row_group_index} has invalid row count: {e}"
            ))
        })?;

        let mut overall_selection: Option<RowSelection> = None;
        for predicate in predicates {
            let Some(group_column_indexes) = column_index.get(row_group_index) else {
                continue;
            };
            let Some(group_offset_indexes) = offset_index.get(row_group_index) else {
                continue;
            };

            let Some(column_index) = group_column_indexes.get(predicate.parquet_leaf_idx) else {
                continue;
            };
            if matches!(column_index, ColumnIndexMetaData::NONE) {
                continue;
            }

            let Some(offset_index) = group_offset_indexes.get(predicate.parquet_leaf_idx) else {
                continue;
            };
            let page_locations = offset_index.page_locations();
            if page_locations.is_empty() {
                continue;
            }

            let Some(page_row_counts) =
                page_row_counts_for_locations(row_group_rows, page_locations)
            else {
                continue;
            };

            let stats = ParquetPagePruningStatistics {
                column_name: &predicate.column_name,
                data_type: &predicate.data_type,
                column_index,
                page_row_counts: &page_row_counts,
            };

            let values = match predicate.pruning_predicate.prune(&stats) {
                Ok(values) => values,
                Err(_) => continue,
            };

            if values.len() != page_row_counts.len() {
                continue;
            }

            let mut selectors = Vec::with_capacity(values.len());
            let mut current_selected = values[0];
            let mut current_rows = page_row_counts[0];

            for (selected, rows) in values
                .iter()
                .copied()
                .zip(page_row_counts.iter().copied())
                .skip(1)
            {
                if selected == current_selected {
                    current_rows = current_rows.saturating_add(rows);
                } else {
                    selectors.push(if current_selected {
                        RowSelector::select(current_rows)
                    } else {
                        RowSelector::skip(current_rows)
                    });
                    current_selected = selected;
                    current_rows = rows;
                }
            }

            selectors.push(if current_selected {
                RowSelector::select(current_rows)
            } else {
                RowSelector::skip(current_rows)
            });

            let selection = RowSelection::from(selectors);
            overall_selection = match overall_selection {
                None => Some(selection),
                Some(existing) => Some(existing.intersection(&selection)),
            };

            if let Some(selection) = overall_selection.as_ref()
                && !selection.selects_any()
            {
                break;
            }
        }

        if let Some(selection) = overall_selection {
            if selection.row_count() > 0 {
                access_plan.scan_selection(row_group_index, selection);
            } else {
                access_plan.skip(row_group_index);
            }
        }
    }

    Ok(())
}

struct ParquetRowGroupPruningStatistics {
    metadata: Arc<parquet::file::metadata::ParquetMetaData>,
    row_groups: Vec<usize>,
    columns: HashMap<String, LeafColumnInfo>,
    bloom_filters: HashMap<String, HashMap<usize, Sbbf>>,
    enable_stats: bool,
    min_cache: RefCell<HashMap<String, ArrayRef>>,
    max_cache: RefCell<HashMap<String, ArrayRef>>,
    null_cache: RefCell<HashMap<String, ArrayRef>>,
    row_counts_cache: RefCell<Option<ArrayRef>>,
}

impl ParquetRowGroupPruningStatistics {
    fn build_string_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Utf8 {
            return None;
        }

        let mut values: Vec<Option<String>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let Some(bytes) = bytes else {
                values.push(None);
                continue;
            };
            let Ok(string) = std::str::from_utf8(bytes) else {
                values.push(None);
                continue;
            };

            any_value = true;
            values.push(Some(string.to_string()));
        }

        if !any_value {
            return None;
        }

        Some(Arc::new(StringArray::from(values)) as ArrayRef)
    }

    fn build_boolean_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Boolean {
            return None;
        }

        let mut values: Vec<Option<bool>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let Some(bytes) = bytes else {
                values.push(None);
                continue;
            };
            let value = bytes.first().copied().map(|byte| byte != 0);
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(BooleanArray::from(values)) as ArrayRef)
    }

    fn build_int8_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Int8 {
            return None;
        }

        let mut values: Vec<Option<i8>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes
                .and_then(|bytes| bytes.first().copied())
                .map(|byte| i8::from_le_bytes([byte]));
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Int8Array::from(values)) as ArrayRef)
    }

    fn build_int16_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Int16 {
            return None;
        }

        let mut values: Vec<Option<i16>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 2] = bytes.try_into().ok()?;
                Some(i16::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Int16Array::from(values)) as ArrayRef)
    }

    fn build_int32_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Int32 {
            return None;
        }

        let mut values: Vec<Option<i32>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 4] = bytes.try_into().ok()?;
                Some(i32::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Int32Array::from(values)) as ArrayRef)
    }

    fn build_int64_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Int64 {
            return None;
        }

        let mut values: Vec<Option<i64>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 8] = bytes.try_into().ok()?;
                Some(i64::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Int64Array::from(values)) as ArrayRef)
    }

    fn build_timestamp_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        let DataType::Timestamp(unit, tz) = &info.data_type else {
            return None;
        };

        let mut values: Vec<Option<i64>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 8] = bytes.try_into().ok()?;
                Some(i64::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        if !any_value {
            return None;
        }

        let tz = tz.clone();
        let array: ArrayRef = match unit {
            TimeUnit::Second => {
                Arc::new(TimestampSecondArray::from(values).with_timezone_opt(tz)) as ArrayRef
            }
            TimeUnit::Millisecond => {
                Arc::new(TimestampMillisecondArray::from(values).with_timezone_opt(tz)) as ArrayRef
            }
            TimeUnit::Microsecond => {
                Arc::new(TimestampMicrosecondArray::from(values).with_timezone_opt(tz)) as ArrayRef
            }
            TimeUnit::Nanosecond => {
                Arc::new(TimestampNanosecondArray::from(values).with_timezone_opt(tz)) as ArrayRef
            }
        };

        Some(array)
    }

    fn build_uint8_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::UInt8 {
            return None;
        }

        let mut values: Vec<Option<u8>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes
                .and_then(|bytes| bytes.first().copied())
                .map(|byte| u8::from_le_bytes([byte]));
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(UInt8Array::from(values)) as ArrayRef)
    }

    fn build_uint16_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::UInt16 {
            return None;
        }

        let mut values: Vec<Option<u16>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 2] = bytes.try_into().ok()?;
                Some(u16::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(UInt16Array::from(values)) as ArrayRef)
    }

    fn build_uint32_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::UInt32 {
            return None;
        }

        let mut values: Vec<Option<u32>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 4] = bytes.try_into().ok()?;
                Some(u32::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(UInt32Array::from(values)) as ArrayRef)
    }

    fn build_uint64_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::UInt64 {
            return None;
        }

        let mut values: Vec<Option<u64>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 8] = bytes.try_into().ok()?;
                Some(u64::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(UInt64Array::from(values)) as ArrayRef)
    }

    fn build_float32_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Float32 {
            return None;
        }

        let mut values: Vec<Option<f32>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 4] = bytes.try_into().ok()?;
                Some(f32::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Float32Array::from(values)) as ArrayRef)
    }

    fn build_float64_stats(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        if info.data_type != DataType::Float64 {
            return None;
        }

        let mut values: Vec<Option<f64>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;

        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let Some(stats) = column.statistics() else {
                values.push(None);
                continue;
            };

            if is_min && !stats.min_is_exact() {
                values.push(None);
                continue;
            }
            if !is_min && !stats.max_is_exact() {
                values.push(None);
                continue;
            }

            let bytes = if is_min {
                stats.min_bytes_opt()
            } else {
                stats.max_bytes_opt()
            };
            let value = bytes.and_then(|bytes| {
                let bytes: [u8; 8] = bytes.try_into().ok()?;
                Some(f64::from_le_bytes(bytes))
            });
            any_value |= value.is_some();
            values.push(value);
        }

        any_value.then_some(Arc::new(Float64Array::from(values)) as ArrayRef)
    }

    fn build_stats_array(&self, name: &str, is_min: bool) -> Option<ArrayRef> {
        let info = self.columns.get(name)?;
        match info.data_type {
            DataType::Utf8 => self.build_string_stats(name, is_min),
            DataType::Boolean => self.build_boolean_stats(name, is_min),
            DataType::Int8 => self.build_int8_stats(name, is_min),
            DataType::Int16 => self.build_int16_stats(name, is_min),
            DataType::Int32 => self.build_int32_stats(name, is_min),
            DataType::Int64 => self.build_int64_stats(name, is_min),
            DataType::UInt8 => self.build_uint8_stats(name, is_min),
            DataType::UInt16 => self.build_uint16_stats(name, is_min),
            DataType::UInt32 => self.build_uint32_stats(name, is_min),
            DataType::UInt64 => self.build_uint64_stats(name, is_min),
            DataType::Float32 => self.build_float32_stats(name, is_min),
            DataType::Float64 => self.build_float64_stats(name, is_min),
            DataType::Timestamp(_, _) => self.build_timestamp_stats(name, is_min),
            _ => None,
        }
    }
}

impl datafusion_common::pruning::PruningStatistics for ParquetRowGroupPruningStatistics {
    fn min_values(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        if !self.enable_stats {
            return None;
        }

        let name = &column.name;
        if let Some(cached) = self.min_cache.borrow().get(name).cloned() {
            return Some(cached);
        }

        let array = self.build_stats_array(name, true)?;
        self.min_cache
            .borrow_mut()
            .insert(name.to_string(), Arc::clone(&array));
        Some(array)
    }

    fn max_values(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        if !self.enable_stats {
            return None;
        }

        let name = &column.name;
        if let Some(cached) = self.max_cache.borrow().get(name).cloned() {
            return Some(cached);
        }

        let array = self.build_stats_array(name, false)?;
        self.max_cache
            .borrow_mut()
            .insert(name.to_string(), Arc::clone(&array));
        Some(array)
    }

    fn num_containers(&self) -> usize {
        self.row_groups.len()
    }

    fn null_counts(&self, column: &datafusion_common::Column) -> Option<ArrayRef> {
        if !self.enable_stats {
            return None;
        }

        let name = &column.name;
        if let Some(cached) = self.null_cache.borrow().get(name).cloned() {
            return Some(cached);
        }

        let info = self.columns.get(name)?;

        let mut values: Vec<Option<u64>> = Vec::with_capacity(self.row_groups.len());
        let mut any_value = false;
        for row_group_idx in &self.row_groups {
            let row_group = self.metadata.row_group(*row_group_idx);
            let column = row_group.column(info.parquet_leaf_idx);
            let nulls = column.statistics().and_then(|stats| stats.null_count_opt());
            if nulls.is_some() {
                any_value = true;
            }
            values.push(nulls);
        }

        if !any_value {
            return None;
        }

        let array = Arc::new(UInt64Array::from(values)) as ArrayRef;
        self.null_cache
            .borrow_mut()
            .insert(name.to_string(), Arc::clone(&array));
        Some(array)
    }

    fn row_counts(&self, _column: &datafusion_common::Column) -> Option<ArrayRef> {
        if !self.enable_stats {
            return None;
        }

        if let Some(cached) = self.row_counts_cache.borrow().as_ref().cloned() {
            return Some(cached);
        }

        let values = self
            .row_groups
            .iter()
            .map(|idx| Some(self.metadata.row_group(*idx).num_rows() as u64))
            .collect::<Vec<_>>();

        let array = Arc::new(UInt64Array::from(values)) as ArrayRef;
        self.row_counts_cache
            .borrow_mut()
            .replace(Arc::clone(&array));
        Some(array)
    }

    fn contained(
        &self,
        column: &datafusion_common::Column,
        values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        let name = &column.name;
        if !self.columns.contains_key(name) {
            return None;
        }

        let filters_by_row_group = self.bloom_filters.get(name)?;

        let mut any_info = false;
        let mut out: Vec<Option<bool>> = Vec::with_capacity(self.row_groups.len());

        for row_group_idx in &self.row_groups {
            let Some(filter) = filters_by_row_group.get(row_group_idx) else {
                out.push(None);
                continue;
            };

            any_info = true;

            let mut all_absent = true;
            for literal in values {
                match literal {
                    ScalarValue::Utf8(Some(s))
                    | ScalarValue::Utf8View(Some(s))
                    | ScalarValue::LargeUtf8(Some(s)) => {
                        if filter.check(&s.as_str()) {
                            all_absent = false;
                            break;
                        }
                    }
                    _ => {
                        all_absent = false;
                        break;
                    }
                }
            }

            if all_absent {
                out.push(Some(false));
            } else {
                out.push(None);
            }
        }

        any_info.then_some(BooleanArray::from(out))
    }
}

async fn prune_row_groups_by_predicate(
    builder: &mut ParquetRecordBatchStreamBuilder<
        Box<dyn parquet::arrow::async_reader::AsyncFileReader>,
    >,
    metadata: &ArrowReaderMetadata,
    logical_file_schema: &SchemaRef,
    predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    candidate_row_groups: &[usize],
    enable_row_group_stats_pruning: bool,
    enable_bloom_filter: bool,
) -> Result<Option<Vec<usize>>> {
    let mut leaf_paths = HashSet::<String>::new();
    collect_get_field_typed_leaf_paths(logical_file_schema.as_ref(), predicate, &mut leaf_paths);
    if leaf_paths.is_empty() {
        return Ok(None);
    }

    let parquet_leaf_indices = parquet_leaf_path_to_index(metadata.parquet_schema());

    let mut fields: Vec<Field> = Vec::new();
    let mut columns: HashMap<String, LeafColumnInfo> = HashMap::new();

    for leaf_path in leaf_paths {
        let Some(parquet_leaf_idx) = parquet_leaf_indices.get(&leaf_path).copied() else {
            continue;
        };

        let Some((root, path)) = split_root_and_path(&leaf_path) else {
            continue;
        };
        let Some(leaf_type) = leaf_type_from_schema(logical_file_schema.as_ref(), root, path)
        else {
            continue;
        };
        let Some(pruning_type) = pruning_data_type(&leaf_type) else {
            continue;
        };

        let prune_idx = fields.len();
        fields.push(Field::new(leaf_path.clone(), pruning_type.clone(), true));
        columns.insert(
            leaf_path.clone(),
            LeafColumnInfo {
                prune_idx,
                parquet_leaf_idx,
                data_type: pruning_type,
            },
        );
    }

    if fields.is_empty() {
        return Ok(None);
    }

    let pruning_schema = Arc::new(Schema::new(fields));
    let rewritten = rewrite_get_field_typed_to_leaf_columns(
        logical_file_schema.as_ref(),
        Arc::clone(predicate),
        &columns,
    )?;

    let predicate_creation_errors = Count::new();
    let Some(pruning_predicate) =
        build_pruning_predicate(rewritten, &pruning_schema, &predicate_creation_errors)
    else {
        return Ok(None);
    };

    let mut bloom_filters: HashMap<String, HashMap<usize, Sbbf>> = HashMap::new();
    if enable_bloom_filter {
        for column in pruning_predicate.literal_columns() {
            let Some(info) = columns.get(&column) else {
                continue;
            };

            for row_group_idx in candidate_row_groups {
                if let Some(filter) = builder
                    .get_row_group_column_bloom_filter(*row_group_idx, info.parquet_leaf_idx)
                    .await
                    .map_err(|e| {
                        DataFusionError::Execution(format!("Failed to read bloom filter: {e}"))
                    })?
                {
                    bloom_filters
                        .entry(column.clone())
                        .or_default()
                        .insert(*row_group_idx, filter);
                }
            }
        }
    }

    let stats = ParquetRowGroupPruningStatistics {
        metadata: Arc::clone(metadata.metadata()),
        row_groups: candidate_row_groups.to_vec(),
        columns,
        bloom_filters,
        enable_stats: enable_row_group_stats_pruning,
        min_cache: RefCell::new(HashMap::new()),
        max_cache: RefCell::new(HashMap::new()),
        null_cache: RefCell::new(HashMap::new()),
        row_counts_cache: RefCell::new(None),
    };

    let keep = pruning_predicate.prune(&stats)?;
    if keep.len() != candidate_row_groups.len() {
        return Err(DataFusionError::Execution(
            "Row group pruning result length mismatch".to_string(),
        ));
    }

    let kept = candidate_row_groups
        .iter()
        .copied()
        .zip(keep.into_iter())
        .filter_map(|(idx, keep)| keep.then_some(idx))
        .collect::<Vec<_>>();

    Ok(Some(kept))
}

fn collect_get_field_typed_leaf_paths(
    logical_file_schema: &Schema,
    expr: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    out: &mut HashSet<String>,
) {
    if let Some(fun) = expr.as_any().downcast_ref::<ScalarFunctionExpr>()
        && fun.name() == "get_field_typed"
        && fun.args().len() == 3
        && let Some((root, path)) = jsonfusion_root_and_path(expr)
        && !path.trim().is_empty()
        && let Some(normalized) = normalize_jsonfusion_leaf_path(logical_file_schema, &root, &path)
    {
        out.insert(normalized);
    }

    for child in expr.children() {
        collect_get_field_typed_leaf_paths(logical_file_schema, child, out);
    }
}

fn jsonfusion_root_and_path(
    expr: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
) -> Option<(String, String)> {
    if let Some(column) = expr.as_any().downcast_ref::<Column>() {
        return Some((column.name().to_string(), String::new()));
    }

    let fun = expr.as_any().downcast_ref::<ScalarFunctionExpr>()?;
    if fun.name() != "get_field_typed" || !matches!(fun.args().len(), 2 | 3) {
        return None;
    }

    let key = extract_literal_string(fun.args().get(1))?;
    let (root, mut path) = jsonfusion_root_and_path(fun.args().first()?)?;
    if !path.is_empty() {
        path.push('.');
    }
    path.push_str(&key);
    Some((root, path))
}

fn extract_literal_string(
    expr: Option<&Arc<dyn datafusion::physical_expr::PhysicalExpr>>,
) -> Option<String> {
    let literal = expr?.as_any().downcast_ref::<Literal>()?;
    match literal.value() {
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => Some(s.clone()),
        _ => None,
    }
}

fn rewrite_get_field_typed_to_leaf_columns(
    logical_file_schema: &Schema,
    expr: Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    columns: &HashMap<String, LeafColumnInfo>,
) -> Result<Arc<dyn datafusion::physical_expr::PhysicalExpr>> {
    if let Some(fun) = expr.as_any().downcast_ref::<ScalarFunctionExpr>()
        && fun.name() == "get_field_typed"
        && fun.args().len() == 3
        && let Some((root, path)) = jsonfusion_root_and_path(&expr)
        && !path.trim().is_empty()
        && let Some(leaf) = normalize_jsonfusion_leaf_path(logical_file_schema, &root, &path)
        && let Some(info) = columns.get(&leaf)
    {
        return Ok(Arc::new(Column::new(&leaf, info.prune_idx)));
    }

    let children = expr.children();
    if children.is_empty() {
        return Ok(expr);
    }

    let mut changed = false;
    let rewritten_children = children
        .into_iter()
        .map(|child| {
            let rewritten = rewrite_get_field_typed_to_leaf_columns(
                logical_file_schema,
                Arc::clone(child),
                columns,
            )?;
            changed |= !Arc::ptr_eq(child, &rewritten);
            Ok(rewritten)
        })
        .collect::<Result<Vec<_>>>()?;

    if !changed {
        return Ok(expr);
    }

    expr.with_new_children(rewritten_children)
}

fn normalize_jsonfusion_leaf_path(schema: &Schema, root: &str, path: &str) -> Option<String> {
    let data_type = schema.field_with_name(root).ok()?.data_type().clone();
    let segments: Vec<&str> = path.split('.').collect();
    let resolved = resolve_segments_against_schema(&data_type, &segments)?;
    Some(format!("{root}.{}", resolved.join(".")))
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

fn split_root_and_path(leaf: &str) -> Option<(&str, &str)> {
    leaf.split_once('.')
}

fn leaf_type_from_schema(schema: &Schema, root: &str, path: &str) -> Option<DataType> {
    let mut current = schema.field_with_name(root).ok()?.data_type().clone();
    for segment in path.split('.') {
        let DataType::Struct(fields) = &current else {
            return None;
        };
        let field = fields.iter().find(|field| field.name() == segment)?;
        current = field.data_type().clone();
    }
    if current.is_nested() || matches!(current, DataType::Null) {
        return None;
    }
    Some(current)
}

fn pruning_data_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(DataType::Utf8),
        DataType::Boolean => Some(DataType::Boolean),
        DataType::Int8 => Some(DataType::Int8),
        DataType::Int16 => Some(DataType::Int16),
        DataType::Int32 => Some(DataType::Int32),
        DataType::Int64 => Some(DataType::Int64),
        DataType::UInt8 => Some(DataType::UInt8),
        DataType::UInt16 => Some(DataType::UInt16),
        DataType::UInt32 => Some(DataType::UInt32),
        DataType::UInt64 => Some(DataType::UInt64),
        DataType::Float32 => Some(DataType::Float32),
        DataType::Float64 => Some(DataType::Float64),
        DataType::Timestamp(unit, tz) => Some(DataType::Timestamp(*unit, tz.clone())),
        _ => None,
    }
}

fn parquet_leaf_path_to_index(parquet_schema: &SchemaDescriptor) -> HashMap<String, usize> {
    let mut map = HashMap::with_capacity(parquet_schema.columns().len());
    for (idx, col) in parquet_schema.columns().iter().enumerate() {
        map.insert(col.path().parts().join("."), idx);
    }
    map
}

fn row_groups_for_range(
    metadata: &parquet::file::metadata::ParquetMetaData,
    range: &FileRange,
) -> Vec<usize> {
    metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter_map(|(idx, group)| {
            let col = group.column(0);
            let offset = col
                .dictionary_page_offset()
                .unwrap_or_else(|| col.data_page_offset());
            range.contains(offset).then_some(idx)
        })
        .collect()
}

fn build_leaf_projection_mask(
    parquet_schema: &SchemaDescriptor,
    physical_file_schema: &Schema,
    projected_schema: &Schema,
    adapted_projections: &[usize],
) -> ProjectionMask {
    let mut leaf_specs = Vec::new();
    for field in projected_schema.fields().iter() {
        let prefix = field.name().to_string();
        collect_leaf_specs(field, prefix, &mut leaf_specs);
    }

    let mut path_to_leaf_idx = HashMap::<String, usize>::new();
    let mut root_to_first_leaf = HashMap::<String, usize>::new();
    let mut column_paths = Vec::with_capacity(parquet_schema.columns().len());
    for (leaf_idx, col) in parquet_schema.columns().iter().enumerate() {
        let parts = col.path().parts();
        let path = parts.join(".");
        column_paths.push(path.clone());
        path_to_leaf_idx.insert(path.clone(), leaf_idx);
        if let Some(root) = parts.first() {
            root_to_first_leaf.entry(root.clone()).or_insert(leaf_idx);
        }
    }

    let mut leaf_indices = Vec::new();
    for spec in leaf_specs {
        match spec {
            LeafSpec::Exact(path) => {
                if let Some(idx) = path_to_leaf_idx.get(&path) {
                    leaf_indices.push(*idx);
                }
            }
            LeafSpec::Prefix(prefix) => {
                let dot_prefix = format!("{prefix}.");
                for (leaf_idx, path) in column_paths.iter().enumerate() {
                    if path == &prefix || path.starts_with(&dot_prefix) {
                        leaf_indices.push(leaf_idx);
                    }
                }
            }
        }
    }

    // Ensure every projected root column is present in the output by including at least one leaf
    // from that root. This is required for schema evolution, where some files may not contain any
    // of the requested leaf fields, but the root column still needs to exist for casting.
    let mut required_roots = Vec::new();
    for root_idx in adapted_projections {
        let root_name = physical_file_schema.field(*root_idx).name().to_string();
        required_roots.push(root_name);
    }
    for root in required_roots {
        let covered = leaf_indices.iter().any(|leaf_idx| {
            parquet_schema
                .columns()
                .get(*leaf_idx)
                .is_some_and(|col| col.path().parts().first().is_some_and(|p| p == &root))
        });
        if !covered && let Some(first) = root_to_first_leaf.get(&root) {
            leaf_indices.push(*first);
        }
    }

    leaf_indices.sort_unstable();
    leaf_indices.dedup();
    ProjectionMask::leaves(parquet_schema, leaf_indices)
}

#[derive(Debug)]
enum LeafSpec {
    Exact(String),
    Prefix(String),
}

fn collect_leaf_specs(field: &FieldRef, prefix: String, out: &mut Vec<LeafSpec>) {
    match field.data_type() {
        DataType::Struct(fields) => {
            for child in fields.iter() {
                let next = format!("{prefix}.{}", child.name());
                collect_leaf_specs(child, next, out);
            }
        }
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::FixedSizeList(_, _)
        | DataType::Map(_, _) => out.push(LeafSpec::Prefix(prefix)),
        _ => {
            out.push(LeafSpec::Exact(prefix));
        }
    }
}
