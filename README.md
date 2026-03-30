JSONFusion
----------

A generic JSON implementation based on Apache DataFusion & Apache Parquet. Providing ingestion and query capabilities.

## Quick Taste

Create a table with JSONFusion column:

```sql
CREATE TABLE record (
    id INT,
    data JSONFUSION (
        -- with optional hints
        age INT NOT NULL,
        active BOOLEAN
    )
);
```

Ingest JSON value in String:

```sql
INSERT INTO record VALUES (1, '{"age":21,"active":true}');
INSERT INTO record VALUES (2, '{"age":"nope","active":"yes"}');
```

Query JSON data with dot-path:

```sql
SELECT data.age + 1 AS age_plus_one,
    CASE WHEN data.active THEN 1 ELSE 0 END AS active_flag
FROM record
```

## Benchmark

This repo can achieves (unofficial) #3(cold) and #2(warm) on [JSONBench](https://jsonbench.com/) with 1 million scale, considering both flattening and non-flattening.

| query | cold      | warm      |
| :---- | :-------- | :-------- |
| q1    | 13.481 ms | 8.201 ms  |
| q2    | 62.418 ms | 23.320 ms |
| q3    | 41.694 ms | 13.038 ms |
| q4    | 46.296 ms | 7.842 ms  |
| q5    | 48.616 ms | 15.661 ms |

## Brief Methodology

JSON data are parsed and converted into typed Struct column on ingestion. Then stored as parquet files. Each parquet file can have different but determined schema, they are merged into one uniform schema on querying.