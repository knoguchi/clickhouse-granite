#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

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
question=${1:-What is the capital of Japan?}
max_tokens=${2:-8}
runs=${RUNS:-1}
if [[ ! $max_tokens =~ ^[1-9][0-9]{0,2}$ || ! $runs =~ ^[1-9][0-9]*$ ]] || (( max_tokens > 256 )); then
    printf 'Expected max-tokens in [1, 256] and RUNS >= 1\n' >&2
    exit 2
fi

"$repo/scripts/setup_cluster.sh" start >&2
IFS=$'\t' read -r model stages base_port baseline < "$cluster_dir/cluster.tsv"
tcp_base=$((base_port + stages + baseline))
hosts="127.0.0.1:$tcp_base"
for (( index=1; index<stages; index++ )); do
    hosts+=",127.0.0.1:$((tcp_base + index))"
done
client=(clickhouse client --host 127.0.0.1 "--param_model=$model")
initiator=("${client[@]}" --port "$tcp_base" "--param_hosts=$hosts")

"${initiator[@]}" "--param_stages=$stages" --query "
    WITH arraySort(groupArray((layer_start, layer_end))) AS ranges
    SELECT throwIf(
        count() != {stages:UInt32} OR uniqExact((checkpoint, n_layer, hidden_size)) != 1
        OR countIf(layer_start >= layer_end) != 0 OR max(layer_end) != any(n_layer)
        OR arrayMap(x -> x.1, ranges) != arrayConcat([toUInt32(0)], arrayPopBack(arrayMap(x -> x.2, ranges))),
        'Distributed stages must cover one checkpoint in contiguous layer ranges'
    )
    FROM remote({hosts:String}, currentDatabase(), 'llm_pipeline_stages')
    WHERE model = {model:String}
    FORMAT Null"

# Verify the recursive broadcast against the actual shards before running expensive inference.
if ! "${initiator[@]}" "--param_depth=$((stages + 2))" "--param_stages=$stages" --query "
    WITH RECURSIVE route AS (
        SELECT toUInt32(0) AS boundary
        UNION ALL
        SELECT stage.layer_end
        FROM remote({hosts:String}, currentDatabase(), 'llm_pipeline_stages') AS stage
        GLOBAL INNER JOIN (SELECT boundary FROM route) AS previous ON stage.layer_start = previous.boundary
        WHERE stage.model = {model:String}
    )
    SELECT throwIf(count() != {stages:UInt32} + 1, 'Recursive stage routing failed')
    FROM route
    SETTINGS max_recursive_cte_evaluation_depth = {depth:UInt32}
    FORMAT Null"; then
    printf 'This demo requires the recursive GLOBAL JOIN fix (ClickHouse PR #139645).\n' >&2
    exit 1
fi

prompt=$("${initiator[@]}" "--param_question=$question" --query \
    'SELECT llm_chat({model:String}, {question:String}) FORMAT TSVRaw')
tmpdir=$(mktemp -d)
trap 'rm -f -- "$tmpdir/elapsed" "$tmpdir/cluster" "$tmpdir/single"; rmdir -- "$tmpdir"' EXIT

measure() {
    local mode=$1 port=$2 query=$3 elapsed count rate
    measured_tokens=$("${client[@]}" --port "$port" "--param_hosts=$hosts" "--param_prompt=$prompt" \
        "--param_limit=$max_tokens" --time --query "$query FORMAT TSVRaw" 2>"$tmpdir/elapsed") || {
        cat "$tmpdir/elapsed" >&2
        return 1
    }
    elapsed=$(awk '/^[0-9]+[.]?[0-9]*$/ { time=$0 } END { if (time == "") exit 1; print time }' "$tmpdir/elapsed")
    count=$(awk -v tokens="$measured_tokens" 'BEGIN { print (tokens == "[]" ? 0 : split(tokens, parts, ",")) }')
    rate=$(awk -v count="$count" -v elapsed="$elapsed" 'BEGIN { print (elapsed > 0 ? count/elapsed : 0) }')
    printf '%s\n' "$rate" >> "$tmpdir/$mode"
    printf '%s, run %s: %s generated tokens in %.3f s (%.3f tokens/s)\n' "$mode" "$run" "$count" "$elapsed" "$rate"
}

cluster_sql='SELECT llm_generate_distributed({model:String}, {hosts:String}, {prompt:String}, {limit:UInt32})'
single_sql='SELECT llm_generate({model:String}, {prompt:String}, {limit:UInt32})'
for (( run=1; run<=runs; run++ )); do
    if (( baseline && run % 2 == 0 )); then
        measure single "$((tcp_base + stages))" "$single_sql"
        single=$measured_tokens
    fi
    measure cluster "$tcp_base" "$cluster_sql"
    generated=$measured_tokens
    if (( baseline )); then
        if (( run % 2 == 1 )); then
            measure single "$((tcp_base + stages))" "$single_sql"
            single=$measured_tokens
        fi
        if [[ "$generated" != "$single" ]]; then
            printf 'Cluster and single node generated different token IDs\n' >&2
            exit 1
        fi
    fi
done

printf 'Prompt: %s\nGranite: ' "$question"
"${initiator[@]}" "--param_tokens=$generated" --query \
    'SELECT toValidUTF8(llm_detokenize({model:String}, {tokens:Array(UInt32)})) FORMAT TSVRaw'
if (( baseline )); then
    printf 'Greedy token IDs match.\n'
    median() {
        sort -n "$1" | awk '{ r[NR]=$1 } END { print (r[int((NR+1)/2)] + r[int((NR+2)/2)])/2 }'
    }
    awk -v cluster="$(median "$tmpdir/cluster")" -v single="$(median "$tmpdir/single")" -v runs="$runs" '
        BEGIN {
            if (single > 0) printf "Cluster / single-node throughput: %.3f× (median across %s run(s))\n", cluster/single, runs
            else print "No output tokens to compare."
        }'
else
    printf 'Use setup_cluster.sh with --baseline for a single-node comparison.\n'
fi
