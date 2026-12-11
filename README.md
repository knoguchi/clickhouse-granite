# clickhouse-llm

## Purpose

This project runs a large language model (LLM) inside a single ClickHouse `SELECT`.
The weights are stored in ordinary ClickHouse tables, and the whole generation loop is one SQL function built on a recursive CTE.
The tokenizer and the chat template are SQL functions too, so nothing runs outside ClickHouse.
One database holds several models, and the first argument of `queryLLM` picks one.
The answers match llama.cpp's greedy output token for token.

```sql
SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')
```

```
The capital of Japan is **Tokyo**.
```

It is an experiment in expressing inference as SQL, and that answer takes about 6 minutes on a Linux machine with 30 GB of RAM.
Two blog posts explain how it works:
[I asked ClickHouse for the capital of Japan](https://knoguchi.github.io/2026/12/06/i-asked-clickhouse-for-the-capital-of-japan/)
and [Qwen3 30B-A3B in one ClickHouse SELECT, tokenizer included](https://knoguchi.github.io/2026/12/08/qwen3-30b-in-one-clickhouse-select/).

| Path | Contents |
|---|---|
| `sql/schema.sql` | The tables and the functions: `llm_tokenize`, `llm_detokenize`, `llm_chat`, `llm_apply_template`, `llm_generate` and `queryLLM` |
| `config/` | ClickHouse server config and the OpenAI-compatible HTTP handler |
| `clickhouse_llm/` | The Python loader that fills the tables from a GGUF file, and the generator of the functions in `sql/schema.sql` |

## Installation

You need these tools.

- ClickHouse, tested with 26.11
- [uv](https://docs.astral.sh/uv/) for the loader

Download the GGUF files of the models you want into `models/`.

| Model | GGUF file | Tables |
|---|---|---:|
| Qwen3 30B-A3B | `Qwen3-30B-A3B-Q8_0.gguf` from [Qwen/Qwen3-30B-A3B-GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) | 77 GB |
| Qwen3 0.6B | `Qwen3-0.6B-Q8_0.gguf` from [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | 2.0 GB |
| Granite 3.1 1B-A400M | `granite-3.1-1b-a400m-instruct-Q8_0.gguf` from [lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF](https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF) | 3.7 GB |

Run all commands from the repository root. Create the tables and functions in a new data directory.

```bash
clickhouse local --path data/llm --queries-file sql/schema.sql
```

Load each model under a name of your choice, which is the first argument of `queryLLM`.
The loader fills the tables from the GGUF file (the weights, the vocabulary and the tokenizer's BPE merges) and then merges each table into one part.
Qwen3 30B-A3B takes about half an hour, the small models about a minute.

```bash
uv run clickhouse-llm load models/Qwen3-30B-A3B-Q8_0.gguf --db data/llm --model qwen3-30b-a3b
uv run clickhouse-llm load models/Qwen3-0.6B-Q8_0.gguf --db data/llm --model qwen3-0.6b
uv run clickhouse-llm load models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --db data/llm --model granite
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
SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')
FORMAT TSVRaw
```

```
The capital of Japan is **Tokyo**.

1 row in set. Elapsed: 360.184 sec. Processed 22.97 million rows, 202.92 GB (63.78 thousand rows/s., 563.39 MB/s.)
Peak memory usage: 506.40 MiB.
```

`llm_generate('qwen3-30b-a3b', prompt, max_tokens)` returns the generated token IDs for a prompt you have already formatted, up to 256 tokens.
`llm_chat('qwen3-30b-a3b', question)` formats a question with the chat template, and `llm_tokenize` and `llm_detokenize` convert text to token IDs and back.
The arguments must be constants, so `queryLLM` cannot take a different question or model for each row of a table.

The same server answers an OpenAI-compatible API. Streaming is not supported.

```bash
curl -s http://127.0.0.1:18123/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "qwen3-30b-a3b", "messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32}'
```

`GET /v1/models` lists the loaded models.

To compare with llama.cpp, start `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and ask it with greedy decoding. The `content` should be the same text, and `timings` shows how long llama.cpp took. For Qwen3, turn thinking off as the SQL chat template does.

```bash
llama-server -m models/Qwen3-30B-A3B-Q8_0.gguf --host 127.0.0.1 --port 18731
curl -s http://127.0.0.1:18731/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is the capital of Japan?"}], "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
```

Without a server, `clickhouse local` can run the same query while the database is not open elsewhere.

```bash
clickhouse local --path data/llm --format TSVRaw --query "SELECT queryLLM('qwen3-30b-a3b', 'What is the capital of Japan?')"
```

## Distributed generation

Install ClickHouse and `uv`, then download the Granite 3.1 1B-A400M Q8_0 GGUF
listed under Installation into `models/`. From the repository root, run:

```bash
scripts/setup_cluster.sh models/granite-3.1-1b-a400m-instruct-Q8_0.gguf
scripts/demo_granite.sh "What is the capital of Japan?" 8
```

Setup starts three local ClickHouse servers with data in `data/granite-cluster`
and HTTP ports 18133–18135. Rerun the same setup command to reuse loaded data
and start any stopped servers. If loading was interrupted, setup retries the
unfinished nodes and keeps the completed ones. The demo starts any stopped servers
in an already configured cluster before generating text. If a node fails to start,
setup prints its startup output, which is also saved as `startup.log` in that node’s
data directory.

Use `scripts/setup_cluster.sh stop` to stop the servers and `scripts/setup_cluster.sh start`
to restart them using the existing data, without the GGUF file.
For a throughput comparison, pass `--baseline` to the initial setup. If you already
have a cluster, use a separate directory and port range for the comparison:

```bash
export CLUSTER_DIR="$PWD/data/granite-benchmark"
export BASE_HTTP_PORT=18233
scripts/setup_cluster.sh models/granite-3.1-1b-a400m-instruct-Q8_0.gguf --baseline
scripts/demo_granite.sh "What is the capital of Japan?" 8
```

The demo measures generated tokens divided by elapsed generation time, including prefill.
Tokenizer, text decoding and model loading are outside the timed region. With a baseline,
both runs use the same prompt token IDs and output limit, and the script checks their output
token IDs for equality. Use `RUNS=3 scripts/demo_granite.sh` to compare median throughput
across repeated runs.

Use `load-stage` to split a GGUF across ClickHouse servers. Each server loads a contiguous,
zero-based, half-open range of Transformer layers. The first server holds the tokenizer and
input embeddings. The last holds the output norm and projection, including the copy of the
embedding matrix needed for a tied head.

For example, split Qwen3 0.6B's 28 layers across two data directories. Use the same GGUF and
model name on both nodes. Load the directories while their servers are stopped.

```bash
for stage in 0 1; do
    clickhouse local --path "data/stage-${stage}" --queries-file sql/schema.sql
done

uv run clickhouse-llm load-stage models/Qwen3-0.6B-Q8_0.gguf \
    --db data/stage-0 --model qwen3-0.6b --start 0 --end 14
uv run clickhouse-llm load-stage models/Qwen3-0.6B-Q8_0.gguf \
    --db data/stage-1 --model qwen3-0.6b --start 14 --end 28
```

To run both servers on localhost, start one per terminal from the repository root. Set
`stage=0` in the first terminal and `stage=1` in the second.

```bash
stage=0
db="data/stage-${stage}"
clickhouse server --config-file=config/config.xml -- \
    --path="${db}/" --tmp_path="${db}/tmp/" --user_files_path="${db}/user_files/" \
    --format_schema_path="${db}/format_schemas/" --logger.log="${db}/server.log" \
    --logger.errorlog="${db}/server.err.log" \
    --http_port="$((18123 + stage))" --tcp_port="$((19000 + stage))"
```

List the servers' HTTP endpoints in layer order. For remote servers, use their direct,
private HTTP(S) endpoints. The CLI can read `CLICKHOUSE_USER` and `CLICKHOUSE_PASSWORD`
for servers configured with authentication.

```bash
uv run clickhouse-llm generate "What is the capital of Japan?" --model qwen3-0.6b \
    --stage http://127.0.0.1:18123 --stage http://127.0.0.1:18124 --max-tokens 32
```

The Python coordinator verifies that the loaded ranges cover the checkpoint in order and that
all stages loaded the same GGUF. Stage 0 embeds the entire prompt during prefill. Each stage
runs its local layers with the same causal attention used by the single-server query. The
coordinator relays ordered `(pos UInt32, x Array(Float32))` rows in ClickHouse RowBinary format.
The last stage runs the greedy output head on the final position. During decode the coordinator
feeds each chosen token back into stage 0 with its absolute position. `--raw-prompt` accepts text
that already includes any desired chat formatting.

Each generation uses a separate HTTP session on every node. Its stage-local KV cache is a
temporary Memory table. The sessions must reach the same servers for the whole generation.
The CLI drops the temporary tables on exit, and ClickHouse expires abandoned sessions.
After a stage error, run the generation again from the prompt. For multi-turn use, supply the
conversation history with `--raw-prompt`; KV caches live for a single generation. The distributed
entry point is the CLI. The existing `queryLLM` and OpenAI-compatible handler run on a server
loaded with the full model.

Every recursive CTE reads local tables. The HTTP pipeline works independently of the
[recursive GLOBAL JOIN fix](https://github.com/ClickHouse/ClickHouse/pull/139645).

## Models

The functions are the same for every model.
They read the model's hyperparameters, stop tokens, tokenizer regexes and chat template strings from its row of the `models` table, and its weights, vocabulary and merges from its partition of the other tables.

The loader takes GGUF files whose architecture (`general.architecture`, llama.cpp's name for the kind of network) is `granitemoe`, `qwen3` (dense Qwen3, such as Qwen3 0.6B) or `qwen3moe` (Qwen3 mixture of experts, such as Qwen3 30B-A3B).

The weight tables are partitioned by model and `models` is a key-value table, so removing a model drops its partitions and its row.

```bash
uv run clickhouse-llm drop --db data/llm --model qwen3-0.6b
```

The three models in one database on the same Linux machine with 30 GB of RAM, each answering "What is the capital of Japan?":

| Model | Answer | Time |
|---|---|---:|
| Qwen3 30B-A3B | The capital of Japan is \*\*Tokyo\*\*. | 387 s |
| Qwen3 0.6B | The capital of Japan is \*\*Osaka City\*\*. | 67 s |
| Granite 3.1 1B-A400M | The capital of Japan is Tokyo. It's the largest city in Japan and has been the country's capital since 1868. Tok | 147 s |

Qwen3 0.6B's wrong answer is its own: llama.cpp gives the same tokens.
