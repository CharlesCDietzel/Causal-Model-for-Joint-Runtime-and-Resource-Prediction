"""Helpers of the job scripts in jobs/ that run without Spark or the TPC-DS kit."""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import graph  # noqa: E402
import tpcds_data  # noqa: E402


def test_query_tables_ignore_comments_and_column_prefixes():
    # q25's header comment mentions customers; its columns (ss_customer_sk) must not count.
    assert sorted(tpcds_data.query_tables("q25")) == [
        "catalog_sales", "date_dim", "item", "store", "store_returns", "store_sales"]


def test_ddl_types_map_to_arrow():
    assert tpcds_data._arrow_type("integer") == pa.int32()
    assert tpcds_data._arrow_type("decimal(7,2)") == pa.decimal128(7, 2)
    assert tpcds_data._arrow_type("date") == pa.date32()
    assert tpcds_data._arrow_type("char(16)") == pa.string()


def test_each_scale_factor_is_its_own_dataset(tmp_path):
    data = tpcds_data.dataset(tmp_path, 4)
    assert data == tmp_path / "sf4"
    for index in (1, 0):
        path = tpcds_data.part_path(data, "store_sales", index)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    path.with_suffix(".done").touch()  # completion markers are not parts
    assert [p.name for p in tpcds_data.parts(data, "store_sales")] == [
        "part-00000.parquet", "part-00001.parquet"]


def test_rmat_edges_are_in_range_and_heavy_tailed():
    src, dst = graph.rmat(np.random.default_rng(0), 200_000, 16)
    assert src.min() >= 0 and max(src.max(), dst.max()) < 2**16
    degrees = np.bincount(src)
    assert degrees.max() > 50 * degrees[degrees > 0].mean()
