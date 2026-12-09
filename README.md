# clickhouse-granite

## Purpose

This project runs a large language model (LLM) inside a single ClickHouse `SELECT`.
The weights of IBM Granite 3.1 1B-A400M are stored in ordinary ClickHouse tables, and the whole generation loop is one SQL function built on a recursive CTE.
The tokenizer and the chat template are SQL functions too, so nothing runs outside ClickHouse.
Its answers match llama.cpp's greedy output token for token.
Qwen3 0.6B and Qwen3 30B-A3B run the same way (see [Other models](#other-models)).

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
| `sql/schema.sql` | The tables and the functions: `llm_tokenize`, `llm_detokenize`, `llm_chat`, `llm_apply_template`, `llm_generate` and `queryLLM` |
| `config/` | ClickHouse server config and the OpenAI-compatible HTTP handler |
| `clickhouse_granite/` | The Python loader that fills the tables from a GGUF file, and the generator of the functions in `sql/schema.sql` |

## Installation

You need these tools.

- ClickHouse, tested with 26.11
- [uv](https://docs.astral.sh/uv/) for the loader

Download `granite-3.1-1b-a400m-instruct-Q8_0.gguf` from
[lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF) into `models/`.

Run all commands from the repository root. Create the tables and functions in a new data directory.

```bash
clickhouse local --path data/granite --queries-file sql/schema.sql
```

Fill the tables from the GGUF file: the weights, the vocabulary and the tokenizer's BPE merges. This takes about a minute and about 3.7 GB of disk.

```bash
uv run clickhouse-granite load models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/granite
```

## Running

Start ClickHouse. It listens on 127.0.0.1, with the native protocol on port 19000 and HTTP on port 18123.

```bash
clickhouse server --config-file=config/config.xml
```

In another terminal, ask a question with `clickhouse client`.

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
`llm_chat('granite', question)` formats a question with the chat template, `llm_tokenize` and `llm_detokenize` convert text to token IDs and back.
The arguments must be constants, so `queryLLM` cannot take a different question for each row of a table.

The same server answers an OpenAI-compatible API. Streaming is not supported.

```bash
curl -s http://127.0.0.1:18123/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "granite", "messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32}'
```

To compare with llama.cpp, start `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and ask it with greedy decoding. The `content` should be the same text, and `timings` shows how long llama.cpp took.

```bash
llama-server -m models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --host 127.0.0.1 --port 18731
curl -s http://127.0.0.1:18731/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32, "temperature": 0}'
```

Without a server, `clickhouse local` can run the same query while the database is not open elsewhere.

```bash
clickhouse local --path data/granite --format TSVRaw --query "SELECT queryLLM('granite', 'What is the capital of Japan?')"
```

## Other models

The loader also takes GGUF files of the Qwen3 architectures, dense (`qwen3`) and MoE (`qwen3moe`).
The functions are the same for every model: they read the model's hyperparameters, tokenizer and chat template from the `models` table, so one database holds several models and the first argument picks one.
For Qwen3 0.6B, download `Qwen3-0.6B-Q8_0.gguf` from [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) into `models/` and load it next to Granite.

```bash
uv run clickhouse-granite load models/Qwen3-0.6B-Q8_0.gguf --db data/granite --model qwen3-0.6b
clickhouse local --path data/granite --format Vertical --query "SELECT queryLLM('granite', 'What is the capital of Japan?') AS granite, queryLLM('qwen3-0.6b', 'What is the capital of Japan?') AS qwen3_0_6b"
```

```
granite:    The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok
qwen3_0_6b: The capital of Japan is **Osaka City**.
```

That is Qwen3 0.6B's own greedy answer: llama.cpp gives the same tokens.
The chat template turns thinking off, so the answer starts right away.

Every table is partitioned by model.
Loading a model ends by merging its partition into one part per table, so no merge starts later in the middle of a query, and removing a model drops its partitions.

```bash
uv run clickhouse-granite drop --db data/granite --model qwen3-0.6b
```

| Model | Tables | Answer above | Machine |
|---|---|---|---|
| Granite 3.1 1B-A400M | 3.7 GB | 111 s, 32 tokens | Apple Silicon Mac |
| Qwen3 0.6B | 2.5 GB | 53 s, 11 tokens | Apple Silicon Mac |
| Qwen3 30B-A3B | 79 GB | 435 s, 10 tokens: "The capital of Japan is **Tokyo**." | x86-64 Linux, 28 cores, 30 GB RAM |
