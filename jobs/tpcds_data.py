"""TPC-DS tables as Parquet, from the TPC-DS kit's dsdgen, for jobs/tpcds.py.

    python jobs/tpcds_data.py build KIT
    python jobs/tpcds_data.py generate ROOT --kit KIT --scale SF [--query q25] [--workers W]

``build`` clones the kit (gregrahn/tpcds-kit at KIT_COMMIT) into KIT and compiles dsdgen;
it needs gcc, make, flex and bison. ``generate`` writes the tables a query reads, at scale
factor SF, to ROOT/sf<SF>/<table>/part-NNNNN.parquet. A run at input fraction f of an
s_target at scale factor S reads the dataset at SF = f x S, the way TPC-DS is scaled:

- Each scale factor is its own dataset. Taking a prefix of one large dataset's pieces, as
  the points and the graph do, fails here: dsdgen writes catalog_sales in date order, so
  the first pieces are the first weeks of sales and a date-filtered query reads nothing
  (query 40 was empty below 4% of SF 7). Joins between two fact tables on customer and
  item would also match in proportion to f^2.
- Scale factors are whole numbers: dsdgen writes nothing for SF 0.5, so f x S >= 1.
- Fact tables are generated in PIECES_PER_SCALE x SF pieces with dsdgen's -PARALLEL and
  -CHILD, for parallelism and similar part sizes. dsdgen splits a table only from 1 million
  rows in its own unit (tickets or orders for the sales tables): store_sales from SF 5,
  catalog_sales from SF 7, web_sales above SF 10. Below that, piece 1 holds the whole
  table. Returns are written with their sales.
- Dimension tables are generated whole.

dsdgen is deterministic (fixed seed), so every node writes identical copies (decision 5).
Parts are uncompressed, with row groups of about ROW_GROUP_BYTES, since Spark's Parquet
reader holds each task's row group in user memory (see jobs/points.py). Column names and
types come from the kit's tools/tpcds.sql.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

KIT_REPO = "https://github.com/gregrahn/tpcds-kit.git"
KIT_COMMIT = "5a3a81796992b725c2a8b216767e142609966752"  # 2020-03-11, the latest
# GCC 10+ rejects the kit's duplicate global definitions without -fcommon, and GCC 14+
# rejects its implicit declarations unless compiled as C89.
KIT_CC = "gcc -std=gnu89 -fcommon"
PIECES_PER_SCALE = 4
ROW_GROUP_BYTES = 8 * 2**20
QUERIES = Path(__file__).resolve().parent / "tpcds"
# A fact table -> the tables one dsdgen run of it writes.
FACTS = {
    "store_sales": ("store_sales", "store_returns"),
    "catalog_sales": ("catalog_sales", "catalog_returns"),
    "web_sales": ("web_sales", "web_returns"),
    "inventory": ("inventory",),
}
FACT_TABLES = frozenset(t for written in FACTS.values() for t in written)
DIMENSIONS = (
    "call_center", "catalog_page", "customer", "customer_address", "customer_demographics",
    "date_dim", "household_demographics", "income_band", "item", "promotion", "reason",
    "ship_mode", "store", "time_dim", "warehouse", "web_page", "web_site",
)
TABLES = tuple(sorted(FACT_TABLES)) + DIMENSIONS


def dataset(root: str | Path, scale: int) -> Path:
    return Path(root) / f"sf{scale}"


def part_path(out: str | Path, table: str, index: int) -> Path:
    return Path(out) / table / f"part-{index:05d}.parquet"


def parts(out: str | Path, table: str) -> list[Path]:
    return sorted((Path(out) / table).glob("part-*.parquet"))


def query_text(name: str) -> str:
    return (QUERIES / f"{name}.sql").read_text()


def query_tables(name: str) -> list[str]:
    """The TPC-DS tables a query reads, by name."""
    text = re.sub(r"--[^\n]*", "", query_text(name)).lower()
    return [t for t in TABLES if re.search(rf"\b{t}\b", text)]


# The kit.


def build(kit: Path) -> Path:
    """Clone and compile the kit; returns its tools directory, which holds dsdgen."""
    tools = kit / "tools"
    if (tools / "dsdgen").exists() and (tools / "tpcds.idx").exists():
        return tools
    if not kit.exists():
        subprocess.run(["git", "clone", "-q", KIT_REPO, str(kit)], check=True)
    subprocess.run(["git", "-C", str(kit), "checkout", "-q", KIT_COMMIT], check=True)
    subprocess.run(["make", "-C", str(tools), "-f", "Makefile.suite", "OS=LINUX",
                    "YACC=bison -y", "LEX=flex", f"CC={KIT_CC}", f"-j{os.cpu_count() or 1}"],
                   check=True, capture_output=True)  # dsdgen, dsqgen and tpcds.idx
    return tools


def _arrow_type(sql: str) -> pa.DataType:
    sql = sql.lower()
    if sql.startswith(("integer", "int")):
        return pa.int32()
    if sql.startswith("bigint"):
        return pa.int64()
    if sql.startswith("decimal"):
        precision, scale = (int(v) for v in re.findall(r"\d+", sql))
        return pa.decimal128(precision, scale)
    if sql.startswith("date"):
        return pa.date32()
    if sql.startswith("time"):
        return pa.time32("s")
    return pa.string()  # char(n), varchar(n)


def schemas(tools: Path) -> dict[str, pa.Schema]:
    """Column names and types of every table, from the kit's DDL."""
    ddl = (tools / "tpcds.sql").read_text()
    result = {}
    for name, body in re.findall(r"create table (\w+)\s*\((.*?)\n\);", ddl, re.S | re.I):
        fields = []
        for line in body.splitlines():
            match = re.match(r"\s*(\w+)\s+(\w+(?:\(\s*\d+\s*(?:,\s*\d+\s*)?\))?)", line)
            if match and match.group(1).lower() != "primary":
                fields.append(pa.field(match.group(1), _arrow_type(match.group(2))))
        result[name.lower()] = pa.schema(fields)
    return result


def dsdgen(tools: Path, out: Path, table: str, scale: int, chunks: int | None = None,
           child: int | None = None) -> None:
    argv = ["./dsdgen", "-SCALE", str(scale), "-TABLE", table, "-DIR", str(out),
            "-FORCE", "Y", "-QUIET", "Y", "-TERMINATE", "N"]
    if chunks is not None:
        argv += ["-PARALLEL", str(chunks), "-CHILD", str(child)]
    subprocess.run(argv, cwd=tools, check=True, capture_output=True)


def to_parquet(dat: Path, schema: pa.Schema, path: Path) -> None:
    """One dsdgen file to one Parquet part; empty fields are nulls."""
    table = pacsv.read_csv(
        dat,
        read_options=pacsv.ReadOptions(column_names=schema.names, encoding="latin1"),
        parse_options=pacsv.ParseOptions(delimiter="|", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=schema, null_values=[""],
                                             strings_can_be_null=True),
    )
    rows = max(1, int(table.num_rows * ROW_GROUP_BYTES / max(table.nbytes, 1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    pq.write_table(table, partial, compression="none", row_group_size=rows)
    partial.rename(path)  # a part that exists is complete


def write_fact(tools: str, out: str, fact: str, scale: int, pieces: int, child: int,
               schema: dict[str, pa.Schema]) -> None:
    """One piece of a fact table and its returns; pieces dsdgen leaves empty get no part."""
    written = FACTS[fact]
    done = part_path(out, written[0], child - 1).with_suffix(".done")
    if done.exists():
        return
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        dsdgen(Path(tools), Path(scratch), fact, scale, pieces, child)
        for table in written:
            dat = Path(scratch) / f"{table}_{child}_{pieces}.dat"
            if dat.exists() and dat.stat().st_size > 0:
                to_parquet(dat, schema[table], part_path(out, table, child - 1))
    done.parent.mkdir(parents=True, exist_ok=True)
    done.touch()  # a piece may write no part, so completion is marked separately


def write_dimension(tools: str, out: str, table: str, scale: int,
                    schema: dict[str, pa.Schema]) -> None:
    path = part_path(out, table, 0)
    if path.exists():
        return
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        dsdgen(Path(tools), Path(scratch), table, scale)
        to_parquet(Path(scratch) / f"{table}.dat", schema[table], path)


def generate(root: Path, tools: Path, scale: int, tables: list[str], workers: int) -> Path:
    """The dataset at one scale factor; returns its directory."""
    out = dataset(root, scale)
    out.mkdir(parents=True, exist_ok=True)
    schema = schemas(tools)
    facts = sorted({f for f, written in FACTS.items() if set(written) & set(tables)})
    pieces = PIECES_PER_SCALE * scale
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(write_fact, str(tools), str(out), fact, scale, pieces, child,
                               schema)
                   for fact in facts for child in range(1, pieces + 1)]
        futures += [pool.submit(write_dimension, str(tools), str(out), table, scale, schema)
                    for table in tables if table not in FACT_TABLES]
        for future in futures:
            future.result()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("kit")
    gen = sub.add_parser("generate")
    gen.add_argument("root")
    gen.add_argument("--kit", required=True)
    gen.add_argument("--scale", type=int, required=True)
    gen.add_argument("--query", default="q25")
    gen.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build(Path(args.kit)))
        return
    if args.scale < 1:
        parser.error("dsdgen generates whole scale factors only (--scale >= 1)")
    tools = build(Path(args.kit))
    print(generate(Path(args.root), tools, args.scale, query_tables(args.query), args.workers))


if __name__ == "__main__":
    main()
