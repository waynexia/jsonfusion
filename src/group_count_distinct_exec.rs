use std::any::Any;
use std::cell::Cell;
use std::fmt;
use std::sync::{Arc, Mutex};

use ahash::RandomState;
use arrow::array::{
    Array, ArrayRef, Int64Array, LargeStringArray, LargeStringBuilder, StringArray, StringBuilder,
    StringViewArray, StringViewBuilder, make_array,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType, PlanProperties};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, RecordOutput,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, SendableRecordBatchStream,
    Statistics,
};
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::{DataFusionError, Result, internal_err};
use datafusion_physical_expr_common::binary_map::{ArrowBytesMap, OutputType};
use datafusion_physical_expr_common::binary_view_map::ArrowBytesViewMap;
use futures::StreamExt;
use hashbrown::HashMap;
use hashbrown::hash_table::HashTable;
use tokio::sync::mpsc;
use tokio::task::JoinError;

const NULL_GROUP_SENTINEL: u32 = u32::MAX;

#[derive(Clone)]
struct InputMetrics {
    rows: Count,
    batches: Count,
}

#[derive(Debug)]
enum StringArrayAny<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StringArrayAny<'a> {
    fn try_new(array: &'a ArrayRef) -> Result<Self> {
        match array.data_type() {
            DataType::Utf8 => array
                .as_any()
                .downcast_ref::<StringArray>()
                .map(Self::Utf8)
                .ok_or_else(|| DataFusionError::Internal("expected Utf8 StringArray".to_string())),
            DataType::LargeUtf8 => array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map(Self::LargeUtf8)
                .ok_or_else(|| {
                    DataFusionError::Internal("expected LargeUtf8 LargeStringArray".to_string())
                }),
            DataType::Utf8View => array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .map(Self::Utf8View)
                .ok_or_else(|| {
                    DataFusionError::Internal("expected Utf8View StringViewArray".to_string())
                }),
            other => {
                internal_err!("JsonFusionGroupCountDistinctExec expected string array, got {other}")
            }
        }
    }

    fn null_count(&self) -> usize {
        match self {
            Self::Utf8(values) => values.null_count(),
            Self::LargeUtf8(values) => values.null_count(),
            Self::Utf8View(values) => values.null_count(),
        }
    }

    fn is_null(&self, idx: usize) -> bool {
        match self {
            Self::Utf8(values) => values.is_null(idx),
            Self::LargeUtf8(values) => values.is_null(idx),
            Self::Utf8View(values) => values.is_null(idx),
        }
    }

    fn value(&self, idx: usize) -> &str {
        match self {
            Self::Utf8(values) => values.value(idx),
            Self::LargeUtf8(values) => values.value(idx),
            Self::Utf8View(values) => values.value(idx),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct GroupIndex {
    by_key: HashMap<String, u32, RandomState>,
    by_id: Vec<String>,
}

impl GroupIndex {
    fn id_for_key(&mut self, key: &str) -> Result<u32> {
        if let Some(id) = self.by_key.get(key) {
            return Ok(*id);
        }

        let id = u32::try_from(self.by_id.len()).map_err(|_| {
            DataFusionError::Execution("JsonFusionGroupCountDistinctExec group id overflow".into())
        })?;
        self.by_key.insert(key.to_string(), id);
        self.by_id.push(key.to_string());
        Ok(id)
    }

    fn key_for_id(&self, id: usize) -> Option<&str> {
        self.by_id.get(id).map(|value| value.as_str())
    }

    fn len(&self) -> usize {
        self.by_id.len()
    }
}

#[derive(Debug, Clone, Default)]
struct DistinctMembership {
    null_group: bool,
    first_word: u64,
    overflow_words: Vec<u64>,
}

impl DistinctMembership {
    fn record_group(&mut self, group_id: u32) {
        if group_id == NULL_GROUP_SENTINEL {
            self.null_group = true;
            return;
        }

        let idx = group_id as usize;
        let word = idx / 64;
        let bit = idx % 64;
        let mask = 1u64 << bit;

        if word == 0 {
            self.first_word |= mask;
            return;
        }

        let word_idx = word - 1;
        if self.overflow_words.len() <= word_idx {
            self.overflow_words.resize(word_idx + 1, 0);
        }
        self.overflow_words[word_idx] |= mask;
    }

    fn merge_from(&mut self, other: &DistinctMembership) {
        self.null_group |= other.null_group;
        self.first_word |= other.first_word;

        if other.overflow_words.len() > self.overflow_words.len() {
            self.overflow_words.resize(other.overflow_words.len(), 0);
        }
        for (dst, src) in self
            .overflow_words
            .iter_mut()
            .zip(other.overflow_words.iter())
        {
            *dst |= *src;
        }
    }
}

#[derive(Debug)]
enum DistinctMap {
    Utf8(ArrowBytesMap<i32, u32>),
    LargeUtf8(ArrowBytesMap<i64, u32>),
    Utf8View(ArrowBytesViewMap<u32>),
}

impl DistinctMap {
    fn try_new(data_type: &DataType) -> Result<Self> {
        match data_type {
            DataType::Utf8 => Ok(Self::Utf8(ArrowBytesMap::new(OutputType::Utf8))),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(ArrowBytesMap::new(OutputType::Utf8))),
            DataType::Utf8View => Ok(Self::Utf8View(ArrowBytesViewMap::new(OutputType::Utf8View))),
            other => {
                internal_err!("JsonFusionGroupCountDistinctExec unsupported distinct type: {other}")
            }
        }
    }

    fn into_state(self) -> ArrayRef {
        match self {
            Self::Utf8(map) => map.into_state(),
            Self::LargeUtf8(map) => map.into_state(),
            Self::Utf8View(map) => map.into_state(),
        }
    }
}

#[derive(Debug)]
struct PartitionResult {
    count_all: Vec<u64>,
    null_count_all: u64,
    distinct_values: ArrayRef,
    distinct_hashes: Vec<u64>,
    distinct_memberships: Vec<DistinctMembership>,
    distinct_type: DataType,
}

#[derive(Debug, Clone)]
enum OwnedStringArray {
    Utf8(Arc<StringArray>),
    LargeUtf8(Arc<LargeStringArray>),
    Utf8View(Arc<StringViewArray>),
}

impl OwnedStringArray {
    fn try_new(array: &ArrayRef) -> Result<Self> {
        match array.data_type() {
            DataType::Utf8 => array
                .as_any()
                .downcast_ref::<StringArray>()
                .map(|values| Self::Utf8(Arc::new(values.clone())))
                .ok_or_else(|| DataFusionError::Internal("expected Utf8 StringArray".to_string())),
            DataType::LargeUtf8 => array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map(|values| Self::LargeUtf8(Arc::new(values.clone())))
                .ok_or_else(|| {
                    DataFusionError::Internal("expected LargeUtf8 LargeStringArray".to_string())
                }),
            DataType::Utf8View => array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .map(|values| Self::Utf8View(Arc::new(values.clone())))
                .ok_or_else(|| {
                    DataFusionError::Internal("expected Utf8View StringViewArray".to_string())
                }),
            other => {
                internal_err!("JsonFusionGroupCountDistinctExec expected string array, got {other}")
            }
        }
    }

    fn value(&self, idx: usize) -> &str {
        match self {
            Self::Utf8(values) => values.value(idx),
            Self::LargeUtf8(values) => values.value(idx),
            Self::Utf8View(values) => values.value(idx),
        }
    }
}

#[derive(Debug)]
struct ShardEntry {
    hash: u64,
    offset: usize,
    len: usize,
    membership: DistinctMembership,
}

#[derive(Debug)]
struct ShardTable {
    table: HashTable<ShardEntry>,
    bytes: Vec<u8>,
}

impl ShardTable {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            table: HashTable::with_capacity(capacity),
            bytes: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.table.len()
    }

    fn merge(&mut self, hash: u64, value: &[u8], membership: DistinctMembership) {
        let bytes = &self.bytes;
        if let Some(entry) = self.table.find_mut(hash, |entry| {
            entry.len == value.len()
                && bytes
                    .get(entry.offset..entry.offset + entry.len)
                    .is_some_and(|existing| existing == value)
        }) {
            entry.membership.merge_from(&membership);
            return;
        }

        let offset = self.bytes.len();
        self.bytes.extend_from_slice(value);
        let len = value.len();
        self.table.insert_unique(
            hash,
            ShardEntry {
                hash,
                offset,
                len,
                membership,
            },
            |entry| entry.hash,
        );
    }
}

#[derive(Debug)]
struct ShardAggregate {
    distinct_by_group: Vec<u64>,
    distinct_null_group: u64,
    distinct_values: usize,
}

#[derive(Debug)]
struct ShardBatchItem {
    hash: u64,
    value_idx: usize,
    membership: DistinctMembership,
}

#[derive(Debug)]
struct ShardBatch {
    store: OwnedStringArray,
    items: Vec<ShardBatchItem>,
}

#[derive(Debug)]
enum ShardMessage {
    Batch(ShardBatch),
    Finish { group_count: usize },
}

fn process_shard_stream(
    mut receiver: mpsc::UnboundedReceiver<ShardMessage>,
) -> Result<ShardAggregate> {
    let mut table = ShardTable::with_capacity(0);
    let mut group_count: Option<usize> = None;

    while let Some(message) = receiver.blocking_recv() {
        match message {
            ShardMessage::Batch(batch) => {
                for item in batch.items {
                    let value = batch.store.value(item.value_idx);
                    table.merge(item.hash, value.as_bytes(), item.membership);
                }
            }
            ShardMessage::Finish {
                group_count: received,
            } => {
                group_count = Some(received);
                break;
            }
        }
    }

    let group_count = group_count.ok_or_else(|| {
        DataFusionError::Execution(
            "JsonFusionGroupCountDistinctExec shard worker missing finish".into(),
        )
    })?;

    let mut distinct_by_group = vec![0u64; group_count];
    let mut distinct_null_group = 0u64;
    for entry in table.table.iter() {
        let membership = &entry.membership;
        if membership.null_group {
            distinct_null_group += 1;
        }

        let mut remaining = membership.first_word;
        while remaining != 0 {
            let bit = remaining.trailing_zeros() as usize;
            if bit < distinct_by_group.len() {
                distinct_by_group[bit] += 1;
            }
            remaining &= remaining - 1;
        }

        for (word_idx, word) in membership.overflow_words.iter().enumerate() {
            let base = (word_idx + 1) * 64;
            let mut remaining = *word;
            while remaining != 0 {
                let bit = remaining.trailing_zeros() as usize;
                let idx = base + bit;
                if idx < distinct_by_group.len() {
                    distinct_by_group[idx] += 1;
                }
                remaining &= remaining - 1;
            }
        }
    }

    Ok(ShardAggregate {
        distinct_by_group,
        distinct_null_group,
        distinct_values: table.len(),
    })
}

#[derive(Debug)]
pub struct JsonFusionGroupCountDistinctExec {
    schema: SchemaRef,
    input: Arc<dyn ExecutionPlan>,
    root_column: String,
    group_path: String,
    distinct_path: String,
    group_returns_json: bool,
    metrics: ExecutionPlanMetricsSet,
    cache: PlanProperties,
}

impl JsonFusionGroupCountDistinctExec {
    pub fn try_new(
        schema: SchemaRef,
        input: Arc<dyn ExecutionPlan>,
        root_column: String,
        group_path: String,
        distinct_path: String,
        group_returns_json: bool,
    ) -> Result<Self> {
        if schema.fields().len() != 3 {
            return internal_err!(
                "JsonFusionGroupCountDistinctExec expects 3 output fields, got {}",
                schema.fields().len()
            );
        }
        if !matches!(
            schema.field(0).data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return internal_err!(
                "JsonFusionGroupCountDistinctExec expects string group field, got {}",
                schema.field(0).data_type()
            );
        }
        if schema.field(1).data_type() != &DataType::Int64
            || schema.field(2).data_type() != &DataType::Int64
        {
            return internal_err!(
                "JsonFusionGroupCountDistinctExec expects Int64 count fields, got {}, {}",
                schema.field(1).data_type(),
                schema.field(2).data_type()
            );
        }

        let eq_properties =
            datafusion::physical_expr::EquivalenceProperties::new(Arc::clone(&schema));
        let cache = PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        );

        Ok(Self {
            schema,
            input,
            root_column,
            group_path,
            distinct_path,
            group_returns_json,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }
}

impl DisplayAs for JsonFusionGroupCountDistinctExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "JsonFusionGroupCountDistinctExec(group={}.{}, distinct={}.{}, partitions={})",
                self.root_column,
                self.group_path,
                self.root_column,
                self.distinct_path,
                self.input
                    .properties()
                    .output_partitioning()
                    .partition_count()
            ),
            DisplayFormatType::TreeRender => write!(f, "JsonFusionGroupCountDistinctExec"),
        }
    }
}

impl ExecutionPlan for JsonFusionGroupCountDistinctExec {
    fn name(&self) -> &str {
        "JsonFusionGroupCountDistinctExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "JsonFusionGroupCountDistinctExec expects 1 child, got {}",
                children.len()
            );
        }
        Ok(Arc::new(Self {
            schema: Arc::clone(&self.schema),
            input: Arc::clone(&children[0]),
            root_column: self.root_column.clone(),
            group_path: self.group_path.clone(),
            distinct_path: self.distinct_path.clone(),
            group_returns_json: self.group_returns_json,
            metrics: ExecutionPlanMetricsSet::new(),
            cache: self.cache.clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("JsonFusionGroupCountDistinctExec only supports partition 0");
        }

        let schema = Arc::clone(&self.schema);
        let schema_for_stream = Arc::clone(&schema);
        let input = Arc::clone(&self.input);
        let root_column = self.root_column.clone();
        let group_path = self.group_path.clone();
        let distinct_path = self.distinct_path.clone();
        let group_returns_json = self.group_returns_json;
        let metrics = self.metrics.clone();

        let stream = futures::stream::once(async move {
            let baseline_metrics = BaselineMetrics::new(&metrics, 0);
            let compute_timer = baseline_metrics.elapsed_compute().timer();
            let partition_compute_time =
                MetricBuilder::new(&metrics).subset_time("partition_compute_time", 0);
            let partition_wait_time =
                MetricBuilder::new(&metrics).subset_time("partition_wait_time", 0);
            let merge_compute_time =
                MetricBuilder::new(&metrics).subset_time("merge_compute_time", 0);
            let finalize_time = MetricBuilder::new(&metrics).subset_time("finalize_time", 0);

            let input_metrics = InputMetrics {
                rows: MetricBuilder::new(&metrics).counter("input_rows", 0),
                batches: MetricBuilder::new(&metrics).counter("input_batches", 0),
            };
            let input_partitions = MetricBuilder::new(&metrics).counter("input_partitions", 0);
            let group_count_metric = MetricBuilder::new(&metrics).counter("group_count", 0);
            let distinct_values_metric = MetricBuilder::new(&metrics).counter("distinct_values", 0);
            let merge_input_distinct_values_metric =
                MetricBuilder::new(&metrics).counter("merge_input_distinct_values", 0);

            let root_index = schema_index(&input.schema(), &root_column)?;
            let group_segments = split_path(&group_path)?;
            let distinct_segments = split_path(&distinct_path)?;

            let group_index = Arc::new(Mutex::new(GroupIndex::default()));

            let partitions = input.properties().output_partitioning().partition_count();
            input_partitions.add(partitions);
            let distinct_hash_builder = RandomState::new();
            let mut tasks = futures::stream::FuturesUnordered::new();
            for input_partition in 0..partitions {
                let input = Arc::clone(&input);
                let context = Arc::clone(&context);
                let group_segments = group_segments.clone();
                let distinct_segments = distinct_segments.clone();
                let group_index = Arc::clone(&group_index);
                let input_metrics = input_metrics.clone();
                let partition_compute_time = partition_compute_time.clone();
                let distinct_hash_builder = distinct_hash_builder.clone();
                tasks.push(tokio::spawn(async move {
                    let stream = input.execute(input_partition, context)?;
                    let timer = partition_compute_time.timer();
                    let result = collect_partition_result(
                        stream,
                        root_index,
                        &group_segments,
                        &distinct_segments,
                        distinct_hash_builder,
                        group_index,
                        input_metrics,
                    )
                    .await;
                    timer.done();
                    result
                }));
            }

            let mut total_count_all: Vec<u64> = Vec::new();
            let mut total_null_count_all: u64 = 0;
            let mut distinct_type: Option<DataType> = None;
            let mut merge_input_distinct_values: usize = 0;

            let mut shard_count = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 32);
            if partitions <= 1 || shard_count <= 1 {
                shard_count = 1;
            } else {
                shard_count = shard_count.next_power_of_two();
            }
            let shard_mask = shard_count - 1;

            let mut shard_senders = Vec::with_capacity(shard_count);
            let mut shard_tasks = Vec::with_capacity(shard_count);
            for _ in 0..shard_count {
                let (sender, receiver) = mpsc::unbounded_channel::<ShardMessage>();
                shard_senders.push(sender);
                shard_tasks.push(tokio::task::spawn_blocking(move || process_shard_stream(receiver)));
            }

            while let Some(result) = {
                let wait_timer = partition_wait_time.timer();
                let result = tasks.next().await;
                wait_timer.done();
                result
            } {
                let partial = join_handle_result(result)??;

                if total_count_all.len() < partial.count_all.len() {
                    total_count_all.resize(partial.count_all.len(), 0);
                }
                for (idx, count) in partial.count_all.iter().enumerate() {
                    total_count_all[idx] += count;
                }
                total_null_count_all += partial.null_count_all;

                merge_input_distinct_values += partial.distinct_hashes.len();
                if distinct_type.is_none() {
                    distinct_type = Some(partial.distinct_type.clone());
                } else if distinct_type.as_ref() != Some(&partial.distinct_type) {
                    return internal_err!(
                        "JsonFusionGroupCountDistinctExec type mismatch: expected={}, incoming={}",
                        distinct_type.as_ref().expect("set"),
                        partial.distinct_type
                    );
                }

                if partial.distinct_values.len() != partial.distinct_memberships.len()
                    || partial.distinct_values.len() != partial.distinct_hashes.len()
                {
                    return internal_err!(
                        "JsonFusionGroupCountDistinctExec state mismatch: {} values, {} hashes, {} memberships",
                        partial.distinct_values.len(),
                        partial.distinct_hashes.len(),
                        partial.distinct_memberships.len()
                    );
                }

                if !partial.distinct_hashes.is_empty() {
                    let store = OwnedStringArray::try_new(&partial.distinct_values)?;
                    let mut shard_items = (0..shard_count)
                        .map(|_| Vec::<ShardBatchItem>::new())
                        .collect::<Vec<_>>();

                    for (value_idx, (hash, membership)) in partial
                        .distinct_hashes
                        .into_iter()
                        .zip(partial.distinct_memberships.into_iter())
                        .enumerate()
                    {
                        let shard_idx = (hash as usize) & shard_mask;
                        shard_items[shard_idx].push(ShardBatchItem {
                            hash,
                            value_idx,
                            membership,
                        });
                    }

                    for (shard_idx, items) in shard_items.into_iter().enumerate() {
                        if items.is_empty() {
                            continue;
                        }
                        shard_senders[shard_idx]
                            .send(ShardMessage::Batch(ShardBatch {
                                store: store.clone(),
                                items,
                            }))
                            .map_err(|_| {
                                DataFusionError::Execution(
                                    "JsonFusionGroupCountDistinctExec shard worker dropped".into(),
                                )
                            })?;
                    }
                }
            }

            let group_index = {
                let guard = group_index
                    .lock()
                    .map_err(|_| DataFusionError::Execution("group index mutex poisoned".into()))?;
                guard.clone()
            };
            let group_count = group_index.len();
            group_count_metric.add(group_count);
            if total_count_all.len() < group_count {
                total_count_all.resize(group_count, 0);
            }

            let merge_timer = merge_compute_time.timer();
            merge_input_distinct_values_metric.add(merge_input_distinct_values);

            for sender in shard_senders {
                sender
                    .send(ShardMessage::Finish { group_count })
                    .map_err(|_| {
                        DataFusionError::Execution(
                            "JsonFusionGroupCountDistinctExec shard worker dropped".into(),
                        )
                    })?;
            }

            let mut distinct_by_group = vec![0u64; group_count];
            let mut distinct_null_group = 0u64;
            let mut distinct_values_total = 0usize;
            for task in shard_tasks {
                let shard = join_handle_result(task.await)??;
                distinct_values_total += shard.distinct_values;
                distinct_null_group += shard.distinct_null_group;
                for (idx, count) in shard.distinct_by_group.into_iter().enumerate() {
                    distinct_by_group[idx] += count;
                }
            }

            distinct_values_metric.add(distinct_values_total);
            merge_timer.done();

            let finalize_timer = finalize_time.timer();
            let batch = build_output_batch(
                &schema_for_stream,
                &total_count_all,
                total_null_count_all,
                &distinct_by_group,
                distinct_null_group,
                &group_index,
                group_returns_json,
            )?;
            let batch = batch.record_output(&baseline_metrics);
            compute_timer.done();
            baseline_metrics.done();
            finalize_timer.done();

            Ok(batch)
        })
        .boxed();

        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn statistics(&self) -> Result<Statistics> {
        Ok(Statistics::new_unknown(self.schema.as_ref()))
    }
}

fn schema_index(schema: &SchemaRef, name: &str) -> Result<usize> {
    schema
        .index_of(name)
        .map_err(|e| DataFusionError::Internal(format!("{e}")))
}

fn split_path(path: &str) -> Result<Vec<String>> {
    if path.trim().is_empty() {
        return internal_err!("JsonFusionGroupCountDistinctExec requires non-empty paths");
    }
    Ok(path.split('.').map(|s| s.to_string()).collect())
}

fn join_handle_result<T>(res: std::result::Result<T, JoinError>) -> Result<T> {
    res.map_err(|e| DataFusionError::Execution(format!("Join error: {e}")))
}

struct ResolvedStructPath {
    parents: Vec<ArrayRef>,
    leaf: ArrayRef,
}

fn resolve_struct_path(root: &ArrayRef, segments: &[String]) -> Result<ResolvedStructPath> {
    let mut current = Arc::clone(root);
    let mut parents: Vec<ArrayRef> = Vec::with_capacity(segments.len());

    for segment in segments {
        let Some(struct_array) = current.as_any().downcast_ref::<arrow::array::StructArray>()
        else {
            return internal_err!("JsonFusionGroupCountDistinctExec expected struct path");
        };
        let DataType::Struct(fields) = current.data_type() else {
            return internal_err!("JsonFusionGroupCountDistinctExec expected struct path");
        };
        let child_idx = fields
            .iter()
            .position(|field| field.name() == segment)
            .ok_or_else(|| {
                DataFusionError::Execution(format!(
                    "JsonFusionGroupCountDistinctExec missing field '{segment}'"
                ))
            })?;
        parents.push(Arc::clone(&current));
        current = struct_array.column(child_idx).clone();
    }

    Ok(ResolvedStructPath {
        parents,
        leaf: current,
    })
}

fn apply_parent_nulls(array: ArrayRef, parents: &[ArrayRef]) -> Result<ArrayRef> {
    if parents.is_empty() {
        return Ok(array);
    }

    if array
        .nulls()
        .is_some_and(|buffer| buffer.null_count() == array.len())
    {
        return Ok(array);
    }

    let mut combined: Option<NullBuffer> = None;
    for parent in parents {
        let Some(parent_nulls) = parent.nulls() else {
            continue;
        };

        combined = NullBuffer::union(combined.as_ref(), Some(parent_nulls));
    }

    let mut nulls = combined;
    if nulls
        .as_ref()
        .is_some_and(|buffer| buffer.null_count() == 0)
    {
        nulls = None;
    }

    if nulls.is_none() && array.nulls().is_none() {
        return Ok(array);
    }

    let data = array.to_data();
    let data = data
        .into_builder()
        .nulls(nulls)
        .build()
        .map_err(DataFusionError::from)?;
    Ok(make_array(data))
}

async fn collect_partition_result(
    mut stream: SendableRecordBatchStream,
    root_index: usize,
    group_segments: &[String],
    distinct_segments: &[String],
    distinct_hash_builder: RandomState,
    group_index: Arc<Mutex<GroupIndex>>,
    input_metrics: InputMetrics,
) -> Result<PartitionResult> {
    let mut count_all: Vec<u64> = Vec::new();
    let mut null_count_all: u64 = 0;

    let mut local_group_ids: HashMap<String, u32, RandomState> =
        HashMap::with_hasher(RandomState::new());

    let mut distinct_type: Option<DataType> = None;
    let mut distinct_map: Option<DistinctMap> = None;
    let mut distinct_memberships: Vec<DistinctMembership> = Vec::new();
    let mut group_ids: Vec<u32> = Vec::new();
    let mut distinct_group_ids: Vec<u32> = Vec::new();

    while let Some(batch) = stream.next().await {
        let batch = batch?;
        input_metrics.rows.add(batch.num_rows());
        input_metrics.batches.add(1);
        let root = batch.column(root_index);

        let resolved_group = resolve_struct_path(root, group_segments)?;
        let resolved_distinct = resolve_struct_path(root, distinct_segments)?;

        let group_leaf =
            apply_parent_nulls(Arc::clone(&resolved_group.leaf), &resolved_group.parents)?;
        let distinct_leaf = apply_parent_nulls(
            Arc::clone(&resolved_distinct.leaf),
            &resolved_distinct.parents,
        )?;

        let group_values = StringArrayAny::try_new(&group_leaf)?;
        let group_has_nulls = group_values.null_count() > 0;
        let distinct_null_count = distinct_leaf.null_count();
        let distinct_has_nulls = distinct_null_count > 0;

        group_ids.clear();
        group_ids.reserve(batch.num_rows());
        if distinct_has_nulls {
            distinct_group_ids.clear();
            distinct_group_ids.reserve(batch.num_rows() - distinct_null_count);
        }

        for row in 0..batch.num_rows() {
            let group_id = if group_has_nulls && group_values.is_null(row) {
                NULL_GROUP_SENTINEL
            } else {
                let key = group_values.value(row);
                if let Some(id) = local_group_ids.get(key) {
                    *id
                } else {
                    let id = {
                        let mut guard = group_index.lock().map_err(|_| {
                            DataFusionError::Execution("group index mutex poisoned".into())
                        })?;
                        guard.id_for_key(key)?
                    };
                    local_group_ids.insert(key.to_string(), id);
                    id
                }
            };

            group_ids.push(group_id);

            if group_id == NULL_GROUP_SENTINEL {
                null_count_all += 1;
            } else {
                let idx = group_id as usize;
                if count_all.len() <= idx {
                    count_all.resize(idx + 1, 0);
                }
                count_all[idx] += 1;
            }

            if distinct_has_nulls && !distinct_leaf.is_null(row) {
                distinct_group_ids.push(group_id);
            }
        }

        if distinct_leaf.null_count() == batch.num_rows() {
            continue;
        }

        let distinct_values_for_map = if distinct_has_nulls {
            let predicate = arrow::compute::is_not_null(distinct_leaf.as_ref())
                .map_err(DataFusionError::from)?;
            arrow::compute::filter(distinct_leaf.as_ref(), &predicate)
                .map_err(DataFusionError::from)?
        } else {
            Arc::clone(&distinct_leaf)
        };

        if distinct_map.is_none() {
            let dtype = distinct_values_for_map.data_type().clone();
            distinct_type = Some(dtype.clone());
            distinct_map = Some(DistinctMap::try_new(&dtype)?);
        }

        let Some(distinct_map) = distinct_map.as_mut() else {
            return internal_err!("JsonFusionGroupCountDistinctExec distinct map missing");
        };

        let membership_index = Cell::new(0usize);
        let group_ids_for_distinct = if distinct_has_nulls {
            distinct_group_ids.as_slice()
        } else {
            group_ids.as_slice()
        };
        match distinct_map {
            DistinctMap::Utf8(map) => {
                let distinct_memberships_ptr: *mut Vec<DistinctMembership> =
                    &mut distinct_memberships;
                map.insert_if_new(
                    &distinct_values_for_map,
                    |_value| unsafe {
                        let distinct_memberships = &mut *distinct_memberships_ptr;
                        let payload = distinct_memberships.len() as u32;
                        distinct_memberships.push(DistinctMembership::default());
                        payload
                    },
                    |payload| {
                        let idx = membership_index.get();
                        membership_index.set(idx + 1);
                        let group_id = group_ids_for_distinct[idx];
                        unsafe {
                            let distinct_memberships = &mut *distinct_memberships_ptr;
                            distinct_memberships[payload as usize].record_group(group_id);
                        }
                    },
                );
            }
            DistinctMap::LargeUtf8(map) => {
                let distinct_memberships_ptr: *mut Vec<DistinctMembership> =
                    &mut distinct_memberships;
                map.insert_if_new(
                    &distinct_values_for_map,
                    |_value| unsafe {
                        let distinct_memberships = &mut *distinct_memberships_ptr;
                        let payload = distinct_memberships.len() as u32;
                        distinct_memberships.push(DistinctMembership::default());
                        payload
                    },
                    |payload| {
                        let idx = membership_index.get();
                        membership_index.set(idx + 1);
                        let group_id = group_ids_for_distinct[idx];
                        unsafe {
                            let distinct_memberships = &mut *distinct_memberships_ptr;
                            distinct_memberships[payload as usize].record_group(group_id);
                        }
                    },
                );
            }
            DistinctMap::Utf8View(map) => {
                let distinct_memberships_ptr: *mut Vec<DistinctMembership> =
                    &mut distinct_memberships;
                map.insert_if_new(
                    &distinct_values_for_map,
                    |_value| unsafe {
                        let distinct_memberships = &mut *distinct_memberships_ptr;
                        let payload = distinct_memberships.len() as u32;
                        distinct_memberships.push(DistinctMembership::default());
                        payload
                    },
                    |payload| {
                        let idx = membership_index.get();
                        membership_index.set(idx + 1);

                        let group_id = group_ids_for_distinct[idx];
                        unsafe {
                            let distinct_memberships = &mut *distinct_memberships_ptr;
                            distinct_memberships[payload as usize].record_group(group_id);
                        }
                    },
                );
            }
        }

        debug_assert_eq!(membership_index.get(), group_ids_for_distinct.len());
        debug_assert_eq!(membership_index.get(), distinct_values_for_map.len());
    }

    let distinct_type = distinct_type.unwrap_or(DataType::Utf8);
    let distinct_values = if let Some(distinct_map) = distinct_map {
        distinct_map.into_state()
    } else {
        match distinct_type {
            DataType::LargeUtf8 => {
                Arc::new(LargeStringArray::from(Vec::<Option<&str>>::new())) as ArrayRef
            }
            DataType::Utf8View => Arc::new(StringViewArray::from(Vec::<Option<&str>>::new())) as _,
            _ => Arc::new(StringArray::from(Vec::<Option<&str>>::new())) as ArrayRef,
        }
    };

    let mut distinct_hashes = vec![0u64; distinct_values.len()];
    if !distinct_hashes.is_empty() {
        create_hashes(
            [&distinct_values],
            &distinct_hash_builder,
            &mut distinct_hashes,
        )?;
    }

    Ok(PartitionResult {
        count_all,
        null_count_all,
        distinct_values,
        distinct_hashes,
        distinct_memberships,
        distinct_type,
    })
}

fn build_output_batch(
    schema: &SchemaRef,
    count_all: &[u64],
    null_count_all: u64,
    distinct_by_group: &[u64],
    distinct_null_group: u64,
    group_index: &GroupIndex,
    group_returns_json: bool,
) -> Result<RecordBatch> {
    let mut groups_out: Vec<Option<String>> = Vec::new();
    let mut count_all_out: Vec<i64> = Vec::new();
    let mut users_out: Vec<i64> = Vec::new();

    for group_id in 0..group_index.len() {
        let count = count_all.get(group_id).copied().unwrap_or_default();
        if count == 0 {
            continue;
        }

        let group = group_index
            .key_for_id(group_id)
            .map(|value| {
                if group_returns_json {
                    quote_json_string(value)
                } else {
                    Ok(value.to_string())
                }
            })
            .transpose()?;

        groups_out.push(group);
        count_all_out.push(count as i64);
        users_out.push(distinct_by_group.get(group_id).copied().unwrap_or_default() as i64);
    }

    if null_count_all > 0 {
        groups_out.push(None);
        count_all_out.push(null_count_all as i64);
        users_out.push(distinct_null_group as i64);
    }

    let group_array: ArrayRef = match schema.field(0).data_type() {
        DataType::Utf8 => {
            let total_group_bytes = groups_out
                .iter()
                .map(|value| value.as_ref().map_or(0, |value| value.len()))
                .sum();
            let mut builder = StringBuilder::with_capacity(groups_out.len(), total_group_bytes);
            for value in groups_out {
                match value {
                    Some(value) => builder.append_value(&value),
                    None => builder.append_null(),
                }
            }
            Arc::new(builder.finish())
        }
        DataType::LargeUtf8 => {
            let total_group_bytes = groups_out
                .iter()
                .map(|value| value.as_ref().map_or(0, |value| value.len()))
                .sum();
            let mut builder =
                LargeStringBuilder::with_capacity(groups_out.len(), total_group_bytes);
            for value in groups_out {
                match value {
                    Some(value) => builder.append_value(&value),
                    None => builder.append_null(),
                }
            }
            Arc::new(builder.finish())
        }
        DataType::Utf8View => {
            let mut builder = StringViewBuilder::with_capacity(groups_out.len());
            for value in groups_out {
                match value {
                    Some(value) => builder.append_value(&value),
                    None => builder.append_null(),
                }
            }
            Arc::new(builder.finish())
        }
        other => {
            return internal_err!(
                "JsonFusionGroupCountDistinctExec expected string group type, got {other}"
            );
        }
    };

    let batch = RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            group_array,
            Arc::new(Int64Array::from(count_all_out)),
            Arc::new(Int64Array::from(users_out)),
        ],
    )?;
    Ok(batch)
}

fn quote_json_string(value: &str) -> Result<String> {
    if value
        .bytes()
        .any(|byte| matches!(byte, b'"' | b'\\' | 0x00..=0x1f))
    {
        return serde_json::to_string(value).map_err(|e| {
            DataFusionError::Execution(format!("Failed to serialize JSON string: {e}"))
        });
    }

    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    out.push_str(value);
    out.push('"');
    Ok(out)
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{Field, Schema};

    use super::*;

    #[test]
    fn test_group_index_assigns_ids_stably() -> Result<()> {
        let mut index = GroupIndex::default();
        let like = index.id_for_key("app.bsky.feed.like")?;
        let post = index.id_for_key("app.bsky.feed.post")?;
        assert_ne!(like, post);
        assert_eq!(index.id_for_key("app.bsky.feed.like")?, like);
        Ok(())
    }

    #[test]
    fn test_exec_schema_validation() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Utf8, true)]));
        let input_schema = Arc::new(Schema::new(vec![Field::new("data", DataType::Utf8, true)]));
        let input = Arc::new(datafusion::physical_plan::empty::EmptyExec::new(
            input_schema,
        ));
        let err = JsonFusionGroupCountDistinctExec::try_new(
            schema,
            input,
            "data".to_string(),
            "commit.collection".to_string(),
            "did".to_string(),
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("expects 3 output fields"));
    }
}
