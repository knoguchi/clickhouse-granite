"""clickhouse-granite: fill the tables from a GGUF file, or print the CREATE FUNCTION statements."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clickhouse-granite")
    sub = p.add_subparsers(dest="cmd", required=True)

    ld = sub.add_parser("load", help="fill the tables of sql/schema.sql from a GGUF file")
    ld.add_argument("gguf")
    ld.add_argument("--db", required=True, help="ClickHouse data directory, with sql/schema.sql already run on it")
    ld.add_argument("--model", default="granite", help="model name stored in every row (default: granite)")

    fn = sub.add_parser("functions", help="print CREATE FUNCTION llm_generate and queryLLM for a GGUF model")
    fn.add_argument("gguf", help="the GGUF file (only its hyperparameters are read)")
    fn.add_argument("--model", default="granite")
    fn.add_argument("--n", type=int, default=32, help="most tokens queryLLM generates")
    fn.add_argument("--max-tokens", type=int, default=256, help="most tokens llm_generate generates")

    a = p.parse_args(argv)
    if a.cmd == "load":
        from .load import load_gguf

        load_gguf(a.gguf, a.db, a.model)
    else:
        from .sql import functions_sql

        sys.stdout.write(functions_sql(a.gguf, a.model, a.n, a.max_tokens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
