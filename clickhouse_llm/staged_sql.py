"""Generate the SQL for stage-sized HTTP requests between ClickHouse servers."""

from __future__ import annotations

from .sql import EMPTY, MAX_LAYERS, RecursiveSQL, rms_norm

# The wire format uses JSON for row metadata and base64-packed Float32 vectors.
# Keeping the floats in binary avoids rounding and reduces the KV transfer size.
WIRE_ROW = "Tuple(String, Int32, UInt32, UInt32, String, String)"
WIRE_ROWS = f"Array({WIRE_ROW})"


class StageSQL(RecursiveSQL):
    """Run a contiguous range of layers against the worker's local weight tables."""

    def __init__(self):
        super().__init__("stage_model", layer_limit="stage_end")

    def _stage_head(self) -> str:
        """Only the last position on the last stage needs a greedy prediction."""
        return f"""SELECT 'tok' AS o_kind, toInt32(stage_end) AS o_layer, toUInt32(0) AS o_t,
       f.pos + 1 AS o_pos, argMax(u.token_id, dotProduct(u.vec, f.h)) AS o_token,
       {EMPTY} AS o_x, {EMPTY} AS o_v, toUInt32(0) AS o_lim
FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = stage_model) AS u
INNER JOIN
(
    SELECT s.pos AS pos, {rms_norm('s.x', 'nw.vec')} AS h, toUInt8(1) AS one
    FROM r AS s CROSS JOIN {self.vector_rel('output_norm', '(-1)')} AS nw
    WHERE s.kind = 'x' AND s.layer = stage_end AND stage_end = g_n_layer
    ORDER BY s.pos DESC LIMIT 1
) AS f ON u.one = f.one
GROUP BY f.pos"""

    def forward(self) -> str:
        step = self._state_union([self._carry(), self._layer_branch("new_kv"), self._stage_head()])
        return f"""WITH RECURSIVE
decode_stage_request_ AS stage_payload,
JSONExtract(stage_payload, 'Tuple(String, {WIRE_ROWS})') AS stage_input,
stage_input.1 AS stage_model,
(SELECT any(layer_start) FROM llm_pipeline_stages WHERE model = stage_model) AS stage_start,
(SELECT any(layer_end) FROM llm_pipeline_stages WHERE model = stage_model) AS stage_end,
{self.hyper()},
r AS
(
    SELECT kind, layer, pos AS t, pos, token, x, v, toUInt32(0) AS lim
    FROM
    (
        SELECT row.1 AS kind, row.2 AS layer, row.3 AS pos, row.4 AS token,
               llm_unpack_stage_vector(row.5) AS x, llm_unpack_stage_vector(row.6) AS v
        FROM (SELECT arrayJoin(stage_input.2) AS row)
        WHERE row.1 != 'input'
        UNION ALL
        SELECT 'x', toInt32(stage_start), i.pos, i.token,
               arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec), {EMPTY}
        FROM (SELECT token_id, vec FROM vocab WHERE model = stage_model) AS v
        INNER JOIN
        (
            SELECT row.3 AS pos, row.4 AS token FROM (SELECT arrayJoin(stage_input.2) AS row)
            WHERE row.1 = 'input'
        ) AS i ON v.token_id = i.token
    )
    WHERE throwIf(
        stage_start >= stage_end OR stage_end > g_n_layer
        OR (kind = 'x' AND layer != stage_start)
        OR (kind = 'kv' AND (layer < stage_start OR layer >= stage_end)),
        'Stage request does not match the loaded layer range'
    ) = 0
    UNION ALL
    {step}
)
SELECT toJSONString(groupArray((
    kind, layer, pos, token, llm_pack_stage_vector(x), llm_pack_stage_vector(v)
)))
FROM r
WHERE kind IN ('new_kv', 'tok') OR (kind = 'x' AND layer = stage_end AND stage_end < g_n_layer)
SETTINGS max_recursive_cte_evaluation_depth = {MAX_LAYERS + 2}"""


def coordinator_sql() -> str:
    # The singleton arrayJoin materializes the reply before the state update reads it repeatedly.
    return f"""WITH RECURSIVE
    llm_tokenize(staged_model_, staged_prompt_) AS prompt_ids,
    least(toUInt32(staged_limit_), 256) AS token_limit,
    if(throwIf(staged_count_ < 1 OR staged_count_ > {MAX_LAYERS}, 'Invalid stage count') = 0,
        toUInt32(staged_count_), toUInt32(0)) AS stage_count,
    (SELECT any(stop) FROM models WHERE model = staged_model_) AS stop_tokens,
    generation AS
    (
        SELECT
            toUInt32(0) AS stage,
            arrayMap((p, id) -> ('input', toInt32(0), toUInt32(p - 1), id, '', ''),
                     arrayEnumerate(prompt_ids), prompt_ids) AS activations,
            arrayMap(i -> CAST([] AS {WIRE_ROWS}), range(stage_count)) AS caches,
            CAST([] AS Array(UInt32)) AS tokens,
            toUInt8(empty(prompt_ids) OR token_limit = 0) AS done
        UNION ALL
        SELECT
            toUInt32(if(last_stage, 0, s.stage + 1)) AS stage,
            if(last_stage, [('input', toInt32(0), prediction.3, prediction.4, '', '')],
                arrayFilter(row -> row.1 = 'x', response)) AS activations,
            arrayMap((cache, index) -> if(index = s.stage + 1,
                         arrayConcat(cache, arrayMap(row -> ('kv', row.2, row.3, row.4, row.5, row.6),
                                      arrayFilter(row -> row.1 = 'new_kv', response))), cache),
                     s.caches, arrayEnumerate(s.caches)) AS caches,
            if(last_stage AND NOT has(stop_tokens, prediction.4), arrayPushBack(s.tokens, prediction.4),
               s.tokens) AS tokens,
            toUInt8(last_stage AND (has(stop_tokens, prediction.4) OR length(s.tokens) + 1 >= token_limit)) AS done
        FROM
        (
            SELECT *, arrayFirst(row -> row.1 = 'tok', response) AS prediction
            FROM
            (
                SELECT g.stage AS stage, g.caches AS caches, g.tokens AS tokens,
                       length(g.activations) AS input_count, g.stage + 1 = stage_count AS last_stage,
                       arrayJoin([JSONExtract(llm_dispatch_stage(g.stage, toJSONString((
                           staged_model_, arrayConcat(g.activations, g.caches[g.stage + 1])
                       ))), '{WIRE_ROWS}')]) AS response
                FROM generation AS g WHERE NOT g.done
            )
        ) AS s
        WHERE throwIf(
            if(last_stage, countEqual(arrayMap(row -> row.1, response), 'tok') != 1,
               countEqual(arrayMap(row -> row.1, response), 'x') != input_count),
            'Stage response did not contain the expected output rows'
        ) = 0
    )
SELECT tokens FROM generation WHERE done
SETTINGS max_recursive_cte_evaluation_depth = {MAX_LAYERS * 256 + 1},
         short_circuit_function_evaluation = 'force_enable'"""


def functions_sql() -> str:
    return (
        "-- Generated by clickhouse-llm staged-functions. Install on all stages.\n"
        "CREATE OR REPLACE FUNCTION llm_pack_stage_vector AS (vector_) ->\n"
        "    base64Encode(right(formatRowNoNewline('RowBinary', vector_), 4 * length(vector_)));\n"
        "CREATE OR REPLACE FUNCTION llm_unpack_stage_vector AS (bytes_) ->\n"
        "    reinterpret(base64Decode(bytes_), 'Array(Float32)');\n"
        "CREATE OR REPLACE FUNCTION llm_forward_stage AS (decode_stage_request_) -> (\n"
        f"{StageSQL().forward()}\n);\n"
        "CREATE OR REPLACE FUNCTION llm_generate_staged AS "
        "(staged_model_, staged_prompt_, staged_limit_, staged_count_) -> (\n"
        f"{coordinator_sql()}\n);\n"
    )
