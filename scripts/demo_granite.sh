#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cluster_dir=${CLUSTER_DIR:-"$repo/data/granite-cluster"}
if (( $# > 2 )); then
    printf 'Usage: %s [prompt] [max-tokens]\n' "$0" >&2
    exit 2
fi
if [[ ! -s "$cluster_dir/cluster.tsv" ]]; then
    printf 'No configured cluster at %s. Run this from the repository root:\n' "$cluster_dir" >&2
    printf '  scripts/setup_cluster.sh models/granite-3.1-1b-a400m-instruct-Q8_0.gguf\n' >&2
    exit 1
fi
"$repo/scripts/setup_cluster.sh" start >&2
IFS=$'\t' read -r model stages base_port baseline < "$cluster_dir/cluster.tsv"

uv run --project "$repo" python - "$model" "$stages" "$base_port" "$baseline" \
    "${1:-What is the capital of Japan?}" "${2:-8}" "${RUNS:-1}" <<'PY'
import sys
from statistics import median
from time import perf_counter

from clickhouse_llm.pipeline import Pipeline
from clickhouse_llm.sql import RecursiveSQL, _quote
from clickhouse_llm.tokenizer import lit

model, stages, base_port, baseline, question, max_tokens, runs = sys.argv[1:]
stages, base_port, baseline, max_tokens, runs = map(int, (stages, base_port, baseline, max_tokens, runs))
if not 1 <= max_tokens <= 256 or runs < 1:
    raise SystemExit("Expected max-tokens in [1, 256] and RUNS >= 1")

urls = [f"http://127.0.0.1:{base_port + index}/" for index in range(stages + baseline)]
route = Pipeline(model, urls[:stages])
model_sql = _quote(model)
(prompt,), = route._rows(route._query(
    urls[0], f"SELECT llm_tokenize({model_sql}, llm_chat({model_sql}, {lit(question)})) FORMAT JSONCompactEachRow",
))


def single_node():
    sql = RecursiveSQL(model_sql).tokens_select(prompt, max_tokens) + " FORMAT JSONCompactEachRow"
    (tokens,), = route._rows(route._query(urls[-1], sql))
    return tokens


modes = {"Cluster": lambda: route.generate(prompt, max_tokens)}
if baseline:
    modes["Single node"] = single_node
rates = {mode: [] for mode in modes}
for run in range(runs):
    results = {}
    # Alternate who goes first so a repeat comparison does not always favor the later run.
    ordered = list(modes) if run % 2 == 0 else list(reversed(modes))
    for mode in ordered:
        start = perf_counter()
        tokens = modes[mode]()
        elapsed = perf_counter() - start
        rate = len(tokens) / elapsed
        results[mode] = tokens
        rates[mode].append(rate)
        print(f"{mode}, run {run + 1}: {len(tokens)} generated tokens in {elapsed:.3f} s ({rate:.3f} tokens/s)", flush=True)
    if baseline and results["Cluster"] != results["Single node"]:
        raise SystemExit("Cluster and single node generated different token IDs")

generated = results["Cluster"]
(answer,), = route._rows(route._query(
    urls[0], f"SELECT toValidUTF8(llm_detokenize({model_sql}, {RecursiveSQL.prompt_sql(generated)})) FORMAT JSONCompactEachRow",
))
print(f"Prompt: {question}")
print(f"Granite: {answer}")
if baseline:
    clustered, single = map(median, (rates["Cluster"], rates["Single node"]))
    print("Greedy token IDs match.")
    if single:
        print(f"Cluster / single-node throughput: {clustered / single:.3f}× (median across {runs} run(s))")
    else:
        print("No output tokens to compare.")
else:
    print("Use setup_cluster.sh with --baseline for a single-node comparison.")
PY
