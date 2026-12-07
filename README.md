# clickhouse-granite

## Purpose

This project runs a large language model (LLM) inside a single ClickHouse `SELECT`.
The weights of IBM Granite 3.1 1B-A400M are stored in ordinary ClickHouse tables, and the whole generation loop is one SQL function built on a recursive CTE.
Its answers match llama.cpp's greedy output token for token.

```sql
SELECT queryLLM('granite', 'What is the capital of Japan?')
```

```
The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok
```

It is an experiment in expressing inference as SQL, and it takes about 2 minutes per answer.
The blog post [I asked ClickHouse for the capital of Japan](https://knoguchi.github.io/2026/12/06/i-asked-clickhouse-for-the-capital-of-japan/) explains how it works.

| Path | Contents |
|---|---|
| `sql/schema.sql` | The tables and the `llm_generate` and `queryLLM` functions |
| `config/` | ClickHouse server config, the tokenizer UDFs and the OpenAI-compatible HTTP handler |
| `clickhouse_granite/` | The Python loader that fills the tables from a GGUF file |

## Installation

You need these tools.

- ClickHouse, tested with 26.11
- `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp). It only converts text to tokens and back, and does no inference.
- Python 3 to run `config/llm_udf.py`, which ClickHouse calls to reach llama-server. It uses only the standard library.
- [uv](https://docs.astral.sh/uv/) for the loader

Download `granite-3.1-1b-a400m-instruct-Q8_0.gguf` from
[lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF) into `models/`.

Run all commands from the repository root. Create the tables and functions in a new data directory.

```bash
clickhouse local --path data/granite --queries-file sql/schema.sql
```

Fill the tables from the GGUF file. This takes about a minute and about 3.7 GB of disk.

```bash
uv run clickhouse-granite load models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/granite
```

## Running

Start `llama-server` for tokenization.

```bash
llama-server -m models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --host 127.0.0.1 --port 18731
```

In another terminal, start ClickHouse. It listens on 127.0.0.1, with the native protocol on port 19000 and HTTP on port 18123.

```bash
clickhouse server --config-file=config/config.xml
```

In a third terminal, ask a question with `clickhouse client`.

```bash
clickhouse client --port 19000
```

```sql
SELECT queryLLM('granite', 'What is the capital of Japan?')
FORMAT TSVRaw
```

```
The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok

1 row in set. Elapsed: 111.259 sec. Processed 32.65 million rows, 101.12 GB (293.47 thousand rows/s., 908.83 MB/s.)
Peak memory usage: 172.12 MiB.
```

`llm_generate('granite', prompt, max_tokens)` returns the generated token IDs for a prompt you have already formatted, up to 256 tokens.
The question must be a constant, so `queryLLM` cannot take a different question for each row of a table.

The same server answers an OpenAI-compatible API. Streaming is not supported.

```bash
curl -s http://127.0.0.1:18123/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "granite", "messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32}'
```

To compare with llama.cpp, ask llama-server itself with greedy decoding. The `content` should be the same text, and `timings` shows how long llama.cpp took.

```bash
curl -s http://127.0.0.1:18731/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32, "temperature": 0}'
```

Without a server, `clickhouse local` can run the same query while the database is not open elsewhere.

```bash
clickhouse local --path data/granite --format TSVRaw --query "SELECT queryLLM('granite', 'What is the capital of Japan?')" -- --user_defined_executable_functions_config=config/llm_functions.xml --user_scripts_path=config/
```
