mod convert_writer;
mod create_table_state;
mod get_field_typed;
mod get_field_typed_type_inference;
mod group_count_distinct_exec;
mod json_display;
mod logging;
mod manifest;
mod parquet_leaf_projection;
mod pg_hooks;
mod physical_optimizer;
mod schema;
mod sql_ast_rewriter;
mod table_hints;
mod table_options;
mod table_provider;
mod type_planner;
mod value_counts_exec;

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use clap::Parser;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::optimizer::analyzer::resolve_grouping_function::ResolveGroupingFunction;
use datafusion::optimizer::analyzer::type_coercion::TypeCoercion;
use datafusion::physical_optimizer::optimizer::PhysicalOptimizer;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_pg_catalog::pg_catalog::context::EmptyContextProvider;
use datafusion_postgres::auth::AuthManager;
use datafusion_postgres::{QueryHook, ServerOptions, serve_with_hooks};
use object_store::local::LocalFileSystem;
use tracing::warn;
use url::Url;

use crate::table_provider::JsonFusionCatalogProviderList;

#[derive(Debug, Parser)]
#[command(
    name = "jsonfusion",
    version,
    about = "Postgres-compatible server for JSONFusion tables"
)]
struct Cli {
    /// Base directory for JSONFusion data (tables, manifests).
    ///
    /// Default is `./jsonfusion`.
    #[arg(long, default_value = "./jsonfusion", value_name = "DIR")]
    base_dir: PathBuf,

    /// Host/IP address to bind the Postgres-compatible server.
    ///
    /// Default is `127.0.0.1`.
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    host: String,

    /// Port to bind the Postgres-compatible server.
    ///
    /// Default is `5432`.
    #[arg(long, default_value_t = 5432, value_name = "PORT")]
    port: u16,

    /// Enable in-memory scan cache for Parquet leaf projections.
    ///
    /// Default is `true`.
    #[arg(
        long,
        default_value_t = true,
        value_name = "BOOL",
        action = clap::ArgAction::Set
    )]
    scan_cache: bool,

    /// Maximum bytes for the in-memory scan cache (0 disables caching).
    ///
    /// Default is `268435456` (256 MiB).
    #[arg(long, default_value_t = 256 * 1024 * 1024, value_name = "BYTES")]
    scan_cache_max_bytes: usize,

    /// Enable the specialized `GROUP BY` + `count(distinct ...)` physical plan rewrite.
    ///
    /// Default is `true`.
    #[arg(
        long,
        default_value_t = true,
        value_name = "BOOL",
        action = clap::ArgAction::Set
    )]
    group_count_distinct_pushdown: bool,

    /// Target number of partitions for query execution.
    ///
    /// Smaller values can improve cold-run latency on single-file tables by reducing shuffle
    /// overhead; larger values can improve throughput for wide scans.
    ///
    /// Default is `8`.
    #[arg(long, default_value_t = 8, value_name = "N")]
    target_partitions: usize,
}

#[tokio::main]
async fn main() -> Result<(), std::io::Error> {
    logging::init_tracing();

    let Cli {
        base_dir,
        host,
        port,
        scan_cache,
        scan_cache_max_bytes,
        group_count_distinct_pushdown,
        target_partitions,
    } = Cli::parse();
    parquet_leaf_projection::set_scan_cache_config(scan_cache, scan_cache_max_bytes);

    // Create shared state for CREATE TABLE parsing (JSONFUSION type hints, table options, ...)
    let create_table_state: Arc<RwLock<create_table_state::JsonFusionCreateTableState>> = Arc::new(
        RwLock::new(create_table_state::JsonFusionCreateTableState::default()),
    );

    // Configure a larger batch size for better OLAP throughput
    let mut config = SessionConfig::new()
        .with_batch_size(16 * 1024)
        .with_information_schema(true)
        .with_default_catalog_and_schema("jsonfusion", "public")
        .with_create_default_catalog_and_schema(false);
    config
        .options_mut()
        .execution
        .skip_physical_aggregate_schema_check = true;
    config.options_mut().execution.target_partitions = target_partitions;

    // configure a memory limit of 1GB with 20%  slop
    let runtime_env = RuntimeEnvBuilder::new()
        .with_memory_limit(1024 * 1024 * 1024, 0.80)
        .build_arc()
        .unwrap();

    // Register local filesystem object store for file:// URLs
    let local_fs = Arc::new(LocalFileSystem::new());
    let object_store_url = Url::parse("file://").unwrap();
    runtime_env.register_object_store(&object_store_url, local_fs);

    // Create the catalog system and load existing tables
    let catalog_list = Arc::new(JsonFusionCatalogProviderList::new(
        base_dir,
        create_table_state.clone(),
    ));
    if let Err(e) = catalog_list.load_existing_tables().await {
        warn!(error = %e, "Failed to load some existing tables");
    }

    // Create a SessionState using the config and runtime_env
    let mut physical_optimizer_rules = PhysicalOptimizer::default().rules;
    let filter_pushdown_idx = physical_optimizer_rules
        .iter()
        .position(|rule| rule.name() == "FilterPushdown")
        .unwrap_or(physical_optimizer_rules.len());
    physical_optimizer_rules.insert(
        filter_pushdown_idx,
        Arc::new(physical_optimizer::JsonFusionPruneParquetSchemaRule::new()),
    );
    physical_optimizer_rules.insert(
        filter_pushdown_idx + 1,
        Arc::new(physical_optimizer::JsonFusionValueCountsPushdownRule {}),
    );
    if group_count_distinct_pushdown {
        let combine_aggregate_insert_idx = physical_optimizer_rules
            .iter()
            .position(|rule| rule.name() == "CombinePartialFinalAggregate")
            .map(|idx| idx + 1)
            .unwrap_or(physical_optimizer_rules.len());
        physical_optimizer_rules.insert(
            combine_aggregate_insert_idx,
            Arc::new(physical_optimizer::JsonFusionGroupCountDistinctPushdownRule {}),
        );
    }

    let state = SessionStateBuilder::new()
        .with_config(config)
        .with_runtime_env(runtime_env)
        .with_expr_planners(vec![Arc::new(
            sql_ast_rewriter::JsonFusionExprPlanner::new(),
        )])
        .with_type_planner(Arc::new(type_planner::JsonTypePlanner::new()))
        .with_catalog_list(catalog_list)
        // include support for built in functions and configurations
        .with_default_features()
        .with_analyzer_rules(vec![
            Arc::new(get_field_typed_type_inference::GetFieldTypedTypeInferenceRule::new()),
            Arc::new(ResolveGroupingFunction::new()),
            Arc::new(TypeCoercion::new()),
        ])
        .with_physical_optimizer_rules(physical_optimizer_rules)
        .build();

    // Create a SessionContext
    let session_context = Arc::new(SessionContext::from(state));
    datafusion_pg_catalog::setup_pg_catalog(&session_context, "jsonfusion", EmptyContextProvider)
        .unwrap();

    // Register json_display UDF
    session_context.register_udf(json_display::json_display_udf());
    session_context.register_udf(get_field_typed::get_field_typed_udf());

    // Start the Postgres compatible server with SSL/TLS
    let server_options = ServerOptions::new().with_host(host).with_port(port);

    let hooks: Vec<Arc<dyn QueryHook>> = vec![
        Arc::new(pg_hooks::JsonFusionCreateTableHook::new(
            create_table_state.clone(),
        )),
        Arc::new(pg_hooks::JsonFusionBulkLoadHook::new()),
    ];

    serve_with_hooks(
        session_context,
        &server_options,
        Arc::new(AuthManager::new()),
        hooks,
    )
    .await
}
