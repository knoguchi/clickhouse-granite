#!/usr/bin/env python3
"""ClickHouse executable UDF (executable_pool, JSONEachRow): text <-> tokens through llama-server.

    llm_udf.py chat       URL   {"model": m, "text": question}   -> {"result": prompt text}
    llm_udf.py template   URL   {"model": m, "messages": json}   -> {"result": prompt text}
    llm_udf.py tokenize   URL   {"model": m, "text": text}       -> {"result": [ids]}
    llm_udf.py detokenize URL   {"model": m, "tokens": [ids]}    -> {"result": text}

URL is the llama-server for the model, e.g. http://127.0.0.1:18731. llm_functions.xml sets it.
ClickHouse keeps the process running and writes one JSON row per line; one row is answered per line.
Standard library only: ClickHouse runs this file directly, outside the project's environment.
"""

import json
import sys
import urllib.request


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main() -> None:
    mode, url = sys.argv[1], sys.argv[2].rstrip("/")
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json.loads(line)
        if mode == "chat":
            result = post(url, "/apply-template", {"messages": [{"role": "user", "content": row["text"]}]})["prompt"]
        elif mode == "template":  # messages: an OpenAI-style message list, as a JSON string
            messages = json.loads(row["messages"])
            result = post(url, "/apply-template", {"messages": messages})["prompt"]
        elif mode == "tokenize":
            body = {"content": row["text"], "add_special": False, "parse_special": True}
            result = post(url, "/tokenize", body)["tokens"]
        elif mode == "detokenize":
            result = post(url, "/detokenize", {"tokens": [int(t) for t in row["tokens"]]})["content"]
        else:
            raise SystemExit(f"llm_udf: unknown mode {mode!r}")
        sys.stdout.write(json.dumps({"result": result}, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
