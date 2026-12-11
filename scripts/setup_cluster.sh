#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cluster_dir=${CLUSTER_DIR:-"$repo/data/granite-cluster"}
uv_project=(uv run --project "$repo")

usage() {
    printf '%s\n' "Usage: $0 GGUF [STAGES] [--baseline]" "       $0 start|stop" >&2
    exit 2
}

lock_cluster() {
    cluster_dir=$(cd -- "$cluster_dir" && pwd)
    exec 9>"$cluster_dir/.setup.lock"
    if ! "${uv_project[@]}" python -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' 9<&9; then
        printf 'Could not lock %s. Wait for any other cluster command to finish.\n' "$cluster_dir" >&2
        exit 1
    fi
}

write_state() {
    local path=$1 contents=$2
    printf '%s\n' "$contents" > "$path.tmp"
    mv -f -- "$path.tmp" "$path"
}

read_manifest() {
    if [[ ! -s "$cluster_dir/cluster.tsv" ]]; then
        printf 'No configured cluster at %s\n' "$cluster_dir" >&2
        exit 1
    fi
    IFS=$'\t' read -r model stages base_port baseline < "$cluster_dir/cluster.tsv"
}

node_dir() {
    if (( $1 == stages )); then
        printf '%s/baseline' "$cluster_dir"
    else
        printf '%s/stage-%s' "$cluster_dir" "$1"
    fi
}

node_running() {
    local db=$1 tcp_port=${2:-} pid command
    [[ -s "$db/server.pid" ]] || return 1
    read -r pid < "$db/server.pid"
    [[ $pid =~ ^[0-9]+$ ]] || return 1
    command=$(ps -ww -p "$pid" -o args=) || return 1
    [[ $command == *clickhouse* && $command == *"--path=$db/"* ]] || return 1
    [[ -z "$tcp_port" || $command == *"--tcp_port=$tcp_port "* || $command == *"--tcp_port=$tcp_port" ]]
}

stop_node() {
    local db=$1 pid attempt
    if node_running "$db"; then
        read -r pid < "$db/server.pid"
        kill -TERM "$pid"
        for (( attempt=0; attempt<90; attempt++ )); do
            if ! node_running "$db"; then
                return 0
            fi
            sleep 1
        done
        printf 'ClickHouse is still shutting down at %s\n' "$db" >&2
        return 1
    fi
}

stage_http_ready() {
    local port=$1
    [[ $(curl -fsS --max-time 2 "http://127.0.0.1:$port/llm/stage-ready" 2>/dev/null) == stage-ready ]]
}

install_stage_sql() {
    local tcp_base=$1 index port
    for (( index=0; index<stages; index++ )); do
        clickhouse client --host 127.0.0.1 --port "$((tcp_base + index))" --queries-file "$repo/sql/staged.sql" || return
    done
    {
        for (( index=0; index<stages; index++ )); do
            port=$((base_port + index))
            printf "CREATE DICTIONARY IF NOT EXISTS llm_stage_%s (request String, response String)\n" "$port"
            printf "PRIMARY KEY request SOURCE(HTTP(URL 'http://127.0.0.1:%s/llm/stage?wait_end_of_query=1' FORMAT 'RowBinary'))\n" "$port"
            printf 'LAYOUT(COMPLEX_KEY_DIRECT());\n'
        done
        printf 'CREATE OR REPLACE FUNCTION llm_dispatch_stage AS (stage_idx_, stage_request_) -> multiIf(\n'
        for (( index=0; index<stages; index++ )); do
            port=$((base_port + index))
            printf "    stage_idx_ = %s, dictGet('llm_stage_%s', 'response', tuple(stage_request_)),\n" "$index" "$port"
        done
        printf "    toString(throwIf(stage_idx_ >= %s, 'No configured stage for this index')));\n" "$stages"
    } | clickhouse client --host 127.0.0.1 --port "$tcp_base" --multiquery
}

start_nodes() {
    local index db port tcp_port attempt ready launch_pid startup_log status
    local tcp_base=$((base_port + stages + baseline))
    if (( tcp_base + stages + baseline > 65536 )); then
        printf 'HTTP and native port ranges exceed 65535\n' >&2
        return 1
    fi
    local -a started=()
    for (( index=0; index<stages+baseline; index++ )); do
        db=$(node_dir "$index")
        port=$((base_port + index))
        tcp_port=$((tcp_base + index))
        startup_log="$db/startup.log"
        launch_pid=
        ready=0
        if node_running "$db" && { ! node_running "$db" "$tcp_port" || { (( index < stages )) && ! stage_http_ready "$port"; }; }; then
            printf 'Restarting %s with the stage query handler and native port %s\n' "$db" "$tcp_port"
            stop_node "$db" || break
        fi
        if ! node_running "$db"; then
            if [[ ! -d "$db" ]]; then
                printf 'ClickHouse data directory is missing at %s\n' "$db" >&2
                break
            fi
            if curl -s --connect-timeout 1 --max-time 2 -o /dev/null "http://127.0.0.1:$port/ping"; then
                printf 'HTTP port %s is already in use\n' "$port" >&2
                break
            fi
            started+=("$db")
            # Keep startup output even if ClickHouse exits before initializing its own logger.
            nohup clickhouse server --config-file="$repo/config/config.xml" --pid-file="$db/server.pid" -- \
                --path="$db/" --tmp_path="$db/tmp/" --user_files_path="$db/user_files/" \
                --format_schema_path="$db/format_schemas/" --logger.log="$db/server.log" \
                --logger.errorlog="$db/server.err.log" --http_port="$port" --tcp_port="$tcp_port" \
                --background_schedule_pool_size=16 --background_buffer_flush_schedule_pool_size=4 \
                --background_message_broker_schedule_pool_size=4 --background_distributed_schedule_pool_size=4 \
                </dev/null >"$startup_log" 2>&1 9>&- &
            launch_pid=$!
        fi
        for (( attempt=0; attempt<45; attempt++ )); do
            if node_running "$db" "$tcp_port" && {
                if (( index < stages )); then stage_http_ready "$port"
                else curl -fsS --max-time 1 "http://127.0.0.1:$port/ping" >/dev/null 2>&1
                fi
            }; then
                ready=1
                break
            fi
            if [[ -n "$launch_pid" ]] && ! kill -0 "$launch_pid" 2>/dev/null; then
                status=0
                wait "$launch_pid" || status=$?
                printf 'ClickHouse exited during startup on port %s (exit %s).\n' "$port" "$status" >&2
                break
            fi
            sleep 1
        done
        if (( ! ready )); then
            printf 'ClickHouse did not start on port %s.\n' "$port" >&2
            if [[ -s "$startup_log" ]]; then
                printf 'Startup output from %s\n' "$startup_log" >&2
                tail -n 30 "$startup_log" >&2
            fi
            if [[ -s "$db/server.err.log" ]]; then
                printf 'ClickHouse error log at %s\n' "$db/server.err.log" >&2
                if [[ ! -s "$startup_log" ]]; then
                    tail -n 30 "$db/server.err.log" >&2
                fi
            fi
            if [[ -n "$launch_pid" ]] && ! node_running "$db"; then
                kill -TERM "$launch_pid" 2>/dev/null || true
            fi
            break
        fi
        printf '%s http://127.0.0.1:%s\n' "$(basename "$db")" "$port"
    done
    if (( ! ready )); then
        for db in ${started[@]+"${started[@]}"}; do stop_node "$db" || true; done
        return 1
    fi
    clickhouse client --host 127.0.0.1 --port "$tcp_base" --queries-file "$repo/sql/distributed.sql" || return
    install_stage_sql "$tcp_base"
}

case ${1:-} in
    start)
        [[ $# == 1 ]] || usage
        [[ -d "$cluster_dir" ]] || { printf 'Run setup first for %s\n' "$cluster_dir" >&2; exit 1; }
        lock_cluster
        read_manifest
        start_nodes
        exit
        ;;
    stop)
        [[ $# == 1 ]] || usage
        [[ -d "$cluster_dir" ]] || exit 0
        lock_cluster
        [[ -s "$cluster_dir/cluster.tsv" ]] || exit 0
        read_manifest
        status=0
        for (( index=0; index<stages+baseline; index++ )); do
            stop_node "$(node_dir "$index")" || status=1
        done
        exit "$status"
        ;;
    "") usage ;;
esac

gguf=$1
shift
stages=3
baseline=0
if [[ ${1:-} =~ ^[1-9][0-9]*$ ]]; then
    stages=$1
    shift
fi
if [[ ${1:-} == --baseline ]]; then
    baseline=1
    shift
fi
[[ $# == 0 && -f $gguf ]] || usage
base_port=${BASE_HTTP_PORT:-18133}
model=granite
if [[ ! $base_port =~ ^[1-9][0-9]{0,4}$ ]] || (( base_port + 2 * (stages + baseline) > 65536 )); then
    printf 'Invalid HTTP port range\n' >&2
    exit 2
fi

model_info=$("${uv_project[@]}" python - "$gguf" <<'PY'
import hashlib
import sys

from clickhouse_llm.reader import Config, GGUFModel

config = Config.from_gguf(GGUFModel(sys.argv[1]))
if config.arch != "granitemoe":
    raise SystemExit(f"Expected a Granite MoE GGUF, got {config.arch}")
with open(sys.argv[1], "rb") as source:
    print(config.n_layer, hashlib.file_digest(source, "sha256").hexdigest())
PY
)
read -r n_layers checkpoint <<< "$model_info"
if (( stages < 2 || stages > n_layers )); then
    printf 'Choose 2 to %s stages for this model\n' "$n_layers" >&2
    exit 2
fi

mkdir -p -- "$cluster_dir"
lock_cluster
manifest="$cluster_dir/cluster.tsv"
setup_state="$cluster_dir/setup.tsv"
layout=$(printf '%s\t%s\t%s\t%s' "$model" "$stages" "$base_port" "$baseline")
spec=$(printf '%s\t%s\t%s' "$layout" "$n_layers" "$checkpoint")

if [[ -f "$setup_state" ]]; then
    if [[ $(cat -- "$setup_state") != "$spec" ]]; then
        printf 'Setup arguments differ from %s. Use the original options or a new CLUSTER_DIR.\n' "$cluster_dir" >&2
        exit 1
    fi
elif [[ -f "$manifest" ]]; then
    # A completed cluster from an older script has no setup state. Check stage 0's checkpoint.
    if [[ $(cat -- "$manifest") != "$layout" ]]; then
        printf 'Setup arguments differ from %s. Use the original options or a new CLUSTER_DIR.\n' "$cluster_dir" >&2
        exit 1
    fi
    db=$(node_dir 0)
    query="SELECT checkpoint FROM llm_pipeline_stages WHERE model = 'granite' AND layer_start = 0"
    if node_running "$db"; then
        existing_checkpoint=$(curl -fsS --max-time 5 --data-binary "$query" "http://127.0.0.1:$base_port/")
    else
        existing_checkpoint=$(clickhouse local --path "$db" --query "$query")
    fi
    if [[ "$existing_checkpoint" != "$checkpoint" ]]; then
        printf 'GGUF checkpoint differs from %s. Use the original GGUF or a new CLUSTER_DIR.\n' "$cluster_dir" >&2
        exit 1
    fi
    write_state "$setup_state" "$spec"
else
    for db in "$cluster_dir"/stage-* "$cluster_dir"/baseline; do
        if [[ -e "$db" ]]; then
            printf 'Existing node data without setup metadata at %s. Use a new CLUSTER_DIR.\n' "$db" >&2
            exit 1
        fi
    done
    write_state "$setup_state" "$spec"
fi

if [[ ! -f "$manifest" ]]; then
    for (( index=0; index<stages+baseline; index++ )); do
        db=$(node_dir "$index")
        if [[ -f "$db/.loaded" ]]; then
            printf 'Reusing loaded data at %s\n' "$db"
            continue
        fi
        clickhouse local --path "$db" --queries-file "$repo/sql/schema.sql"
        if (( index == stages )); then
            "${uv_project[@]}" clickhouse-llm load "$gguf" --db "$db" --model "$model"
        else
            "${uv_project[@]}" clickhouse-llm load-stage "$gguf" --db "$db" --model "$model" \
                --start "$(( index * n_layers / stages ))" --end "$(( (index + 1) * n_layers / stages ))"
        fi
        write_state "$db/.loaded" "$checkpoint"
    done
    write_state "$manifest" "$layout"
else
    printf 'Reusing loaded cluster at %s\n' "$cluster_dir"
fi
start_nodes
