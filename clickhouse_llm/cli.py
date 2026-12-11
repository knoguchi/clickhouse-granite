"""clickhouse-llm: fill the tables from a GGUF file, or print the CREATE FUNCTION statements."""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clickhouse-llm")
    sub = p.add_subparsers(dest="cmd", required=True)

    ld = sub.add_parser("load", help="fill the tables of sql/schema.sql from a GGUF file")
    ld.add_argument("gguf")
    ld.add_argument("--db", required=True, help="ClickHouse data directory, with sql/schema.sql already run on it")
    ld.add_argument("--model", required=True, help="the model's name: the first argument of queryLLM")

    stage = sub.add_parser("load-stage", help="load a contiguous layer range from a GGUF file")
    stage.add_argument("gguf")
    stage.add_argument("--db", required=True)
    stage.add_argument("--model", required=True)
    stage.add_argument("--start", required=True, type=int, help="first layer, inclusive")
    stage.add_argument("--end", required=True, type=int, help="last layer boundary, exclusive")

    pipeline = sub.add_parser("generate", help="generate text through an ordered ClickHouse pipeline")
    pipeline.add_argument("text")
    pipeline.add_argument("--model", required=True)
    pipeline.add_argument("--stage", action="append", required=True, metavar="URL", help="stage HTTP endpoint, in order")
    pipeline.add_argument("--max-tokens", type=int, default=32)
    pipeline.add_argument("--timeout", type=int, default=600, help="HTTP timeout in seconds")
    pipeline.add_argument("--raw-prompt", action="store_true", help="tokenize text without the chat template")

    dr = sub.add_parser("drop", help="remove a model from a data directory")
    dr.add_argument("--db", required=True)
    dr.add_argument("--model", required=True)

    fn = sub.add_parser("functions", help="print the CREATE FUNCTION statements of sql/schema.sql")
    fn.add_argument("--n", type=int, default=32, help="most tokens queryLLM generates")
    fn.add_argument("--max-tokens", type=int, default=256, help="most tokens llm_generate generates")

    a = p.parse_args(argv)
    if a.cmd == "load":
        from .load import load_gguf

        load_gguf(a.gguf, a.db, a.model)
    elif a.cmd == "load-stage":
        from .pipeline import load_stage

        load_stage(a.gguf, a.db, a.model, a.start, a.end)
    elif a.cmd == "generate":
        from .pipeline import Pipeline

        route = Pipeline(
            a.model, a.stage, user=os.environ.get("CLICKHOUSE_USER", "default"),
            password=os.environ.get("CLICKHOUSE_PASSWORD", ""), timeout=a.timeout,
        )
        print(route.ask(a.text, a.max_tokens, raw_prompt=a.raw_prompt))
    elif a.cmd == "drop":
        from .load import drop

        drop(a.db, a.model)
    else:
        from .sql import functions_sql

        sys.stdout.write(functions_sql(a.n, a.max_tokens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
