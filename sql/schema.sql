-- The tables the model runs from, and the SQL functions that run it.
-- Run this file on an empty data directory, then fill the tables with `clickhouse-granite load`.
-- Every table carries `model` so several models can live side by side.

-- Input embedding, one row per token.
CREATE TABLE IF NOT EXISTS vocab
(
    model      LowCardinality(String),
    token_id   UInt32,
    text       String,
    token_type UInt8,
    vec        Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, token_id);

-- Output projection (copied from vocab when the model ties embeddings).
CREATE TABLE IF NOT EXISTS unembed
(
    model    LowCardinality(String),
    token_id UInt32,
    vec      Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, token_id);

-- Attention projections (attn_q, attn_k, attn_v, attn_output); one row per output dimension.
CREATE TABLE IF NOT EXISTS weights
(
    model  LowCardinality(String),
    tensor LowCardinality(String),
    layer  Int32,
    expert UInt16,                         -- 0 for non-MoE tensors
    row_id UInt32,
    vec    Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, tensor, layer, expert, row_id);

-- One row per FFN neuron: the key/value view of SwiGLU.
--   out = Σ_i silu(gate_i · h) * (up_i · h) * value_i
-- value_i is column i of ffn_down(_exps): what neuron i writes to the residual stream.
CREATE TABLE IF NOT EXISTS ffn_neurons
(
    model     LowCardinality(String),
    layer     Int32,
    expert    UInt16,
    neuron_id UInt32,
    gate      Array(Float32),
    up        Array(Float32),
    value     Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, layer, expert, neuron_id)
-- small fixed granules so that selecting a few experts reads only their rows
-- (adaptive granularity would make ~800-row granules that straddle experts)
SETTINGS index_granularity = 32, index_granularity_bytes = 0;

-- 1-D tensors: normalisation weights (attn_norm, ffn_norm, output_norm) and biases.
CREATE TABLE IF NOT EXISTS vectors
(
    model LowCardinality(String),
    kind  LowCardinality(String),         -- e.g. attn_norm, ffn_norm, output_norm, attn_q.bias
    layer Int32,                          -- -1 outside blocks
    vec   Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, kind, layer);

-- MoE router: one key per expert; router logit = key · h.
CREATE TABLE IF NOT EXISTS router
(
    model  LowCardinality(String),
    layer  Int32,
    expert UInt16,
    key    Array(Float32)
)
ENGINE = MergeTree ORDER BY (model, layer, expert)
SETTINGS index_granularity = 32, index_granularity_bytes = 0;

-- llm_generate(model, prompt, max_tokens) generates up to max_tokens token ids for a prompt string,
-- greedily, and stops at the end-of-text token. The whole generation is the one recursive SELECT
-- below. queryLLM(model, question) applies the chat template, generates up to 32 tokens and returns
-- the text. llm_tokenize, llm_chat and llm_detokenize are executable UDFs (config/llm_functions.xml)
-- that call llama-server.
--
-- These two statements are generated for Granite 3.1 1B-A400M by
--   clickhouse-granite functions models/granite-3.1-1b-a400m-instruct-Q8_0.gguf
-- and must not be edited by hand.

CREATE OR REPLACE FUNCTION llm_generate AS (llm_model_, llm_prompt_, llm_max_tokens_) -> (
WITH RECURSIVE r AS
(
SELECT 'x' AS kind, toInt32(0) AS layer, toUInt32(i.ix) AS t, toUInt32(i.ix) AS pos,
       toUInt32(i.tok) AS token, arrayMap(e -> toFloat32(e * toFloat64(12.0)), v.vec) AS x,
       CAST([] AS Array(Float32)) AS v, toUInt32(i.n + (least(toUInt32(llm_max_tokens_), 256))) AS lim
FROM
(
    SELECT k - 1 AS ix, toks[k] AS tok, length(toks) AS n  -- not "k - 1 AS k": the alias would replace k in toks[k]
    FROM (SELECT llm_tokenize(if(throwIf(llm_model_ != 'granite', 'llm_generate is installed for model ' || 'granite') = 0, llm_model_, ''), llm_prompt_) AS toks)
    ARRAY JOIN arrayEnumerate(toks) AS k
) AS i
INNER JOIN (SELECT token_id, vec FROM vocab WHERE model = 'granite') AS v ON v.token_id = i.tok
UNION ALL
SELECT o_kind AS kind, toInt32(o_layer) AS layer, toUInt32(o_t) AS t, toUInt32(o_pos) AS pos,
       toUInt32(o_token) AS token, o_x AS x, o_v AS v, toUInt32(o_lim) AS lim
FROM
(
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
SELECT 'kv' AS o_kind, c.layer AS o_layer, c.t AS o_t, c.pos AS o_pos, c.token AS o_token,
       c.x AS o_x, c.v AS o_v, c.lim AS o_lim
FROM r AS c
CROSS JOIN (SELECT count() AS n FROM r WHERE kind = 'x' HAVING n > 0) AS busy
WHERE c.kind = 'kv'
    )
    UNION ALL
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
WITH
h1 AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + toFloat64(9.999999974752427e-07))) * g), s.x, nw.vec) AS h FROM r AS s CROSS JOIN (SELECT vec FROM vectors WHERE model = 'granite' AND kind = 'attn_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24)) AS nw WHERE s.kind = 'x' AND s.layer < 24
),
qkv AS
(
SELECT s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim, any(s.x) AS x, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_q')))) AS q, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_k')))) AS k, arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArrayIf((w.row_id, dotProduct(w.vec, s.h)), w.tensor = 'attn_v')))) AS v
FROM h1 AS s
CROSS JOIN (SELECT tensor, row_id, vec FROM weights WHERE model = 'granite' AND tensor IN ('attn_q', 'attn_k', 'attn_v') AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24) AND expert = 0) AS w
GROUP BY s.t
),
rot AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, arrayMap(i -> toFloat32(s.q[i + 1] * cos((toFloat64(s.pos) * pow(toFloat64(1500000.0), -2 * intDiv((i % 64), 2) / 64))) + if((i % 64) % 2 = 0, -s.q[i + 2], s.q[i]) * sin((toFloat64(s.pos) * pow(toFloat64(1500000.0), -2 * intDiv((i % 64), 2) / 64)))), range(length(s.q))) AS q, arrayMap(i -> toFloat32(s.k[i + 1] * cos((toFloat64(s.pos) * pow(toFloat64(1500000.0), -2 * intDiv((i % 64), 2) / 64))) + if((i % 64) % 2 = 0, -s.k[i + 2], s.k[i]) * sin((toFloat64(s.pos) * pow(toFloat64(1500000.0), -2 * intDiv((i % 64), 2) / 64)))), range(length(s.k))) AS k, s.v AS v FROM qkv AS s
),
att AS
(
SELECT t, pos, layer, lim, x, k, v, arrayFlatten(arrayMap(hh -> arrayMap(sc -> arrayMap(e -> arrayMap(se -> arrayMap(z -> toFloat32(z / se), arrayReduce('sumForEach', arrayMap((wj, vj) -> arrayMap(z -> z * wj, arraySlice(vj, intDiv(hh, 2) * 64 + 1, 64)), e, Vs))), [arraySum(e)])[1], [arrayMap(mx -> arrayMap(s0 -> exp(s0 - mx), sc), [arrayMax(sc)])[1]])[1], [arrayMap(qh -> arrayMap(kk -> dotProduct(qh, arraySlice(kk, intDiv(hh, 2) * 64 + 1, 64)) * toFloat64(0.015625), Ks), [arraySlice(q, hh * 64 + 1, 64)])[1]])[1], range(16))) AS att
FROM
(
    SELECT new, t, pos, layer, lim, x, q, k, v,
           groupArray(k) OVER w AS Ks, groupArray(v) OVER w AS Vs
    FROM
    (
        SELECT 1 AS new, s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, s.q AS q, s.k AS k, s.v AS v
        FROM rot AS s
        UNION ALL
        SELECT 0, toUInt32(0), c.pos, toInt32(0), toUInt32(0), CAST([] AS Array(Float32)), CAST([] AS Array(Float32)), c.x, c.v
        FROM r AS c WHERE c.kind = 'kv' AND c.layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24)
    )
    WINDOW w AS (ORDER BY pos ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
WHERE new = 1
),
x1 AS
(
SELECT s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim, any(s.k) AS k, any(s.v) AS v, arrayMap((a, b) -> toFloat32(a + toFloat64(0.2199999988079071) * b), any(s.x), arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort(groupArray((w.row_id, dotProduct(w.vec, s.att))))))) AS x
FROM att AS s
CROSS JOIN (SELECT tensor, row_id, vec FROM weights WHERE model = 'granite' AND tensor IN ('attn_output') AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24) AND expert = 0) AS w
GROUP BY s.t
),
h2 AS
(
SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.k AS k, s.v AS v, s.x AS x, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + toFloat64(9.999999974752427e-07))) * g), s.x, nw.vec) AS h FROM x1 AS s CROSS JOIN (SELECT vec FROM vectors WHERE model = 'granite' AND kind = 'ffn_norm' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24)) AS nw
),
routed AS
(
SELECT t, pos, layer, lim, k, v, x, h, expert, e / sum(e) OVER (PARTITION BY t) AS w
FROM
(
    SELECT t, pos, layer, lim, k, v, x, h, expert, exp(logit - max(logit) OVER (PARTITION BY t)) AS e
    FROM
    (
        SELECT s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.k AS k, s.v AS v, s.x AS x, s.h AS h, ro.expert AS expert, dotProduct(ro.key, s.h) AS logit
        FROM h2 AS s
        CROSS JOIN (SELECT expert, key FROM router WHERE model = 'granite' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24)) AS ro
        ORDER BY t, logit DESC
        LIMIT 8 BY t
    )
)
),
ff AS
(
SELECT t, any(pos) AS pos, any(layer) AS layer, any(lim) AS lim, any(k) AS k, any(v) AS v, any(x) AS x,
       sumForEach(arrayMap(z -> z * c, value)) AS out
FROM
(
    SELECT wt.t AS t, wt.pos AS pos, wt.layer AS layer, wt.lim AS lim, wt.k AS k, wt.v AS v, wt.x AS x,
           n.value AS value, dotProduct(n.gate, wt.h) AS gs,
           wt.w * (gs / (1 + exp(-gs))) * dotProduct(n.up, wt.h) AS c
    FROM (SELECT expert, gate, up, value FROM ffn_neurons WHERE model = 'granite' AND layer IN (SELECT layer FROM r WHERE kind = 'x' AND layer < 24)) AS n
    INNER JOIN routed AS wt ON wt.expert = n.expert
)
GROUP BY t
)
SELECT kd AS o_kind, if(kd = 'kv', layer, layer + 1) AS o_layer, t AS o_t, pos AS o_pos, 0 AS o_token,
       if(kd = 'kv', k, x2) AS o_x, if(kd = 'kv', v, CAST([] AS Array(Float32))) AS o_v, lim AS o_lim
FROM (SELECT f.t AS t, f.pos AS pos, f.layer AS layer, f.lim AS lim, f.k AS k, f.v AS v, arrayMap((a, b) -> toFloat32(a + toFloat64(0.2199999988079071) * b), f.x, f.out) AS x2 FROM ff AS f)
ARRAY JOIN ['kv', 'x'] AS kd
    )
    UNION ALL
    SELECT o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim FROM
    (
WITH
f AS
(
SELECT s.t AS t, s.pos AS pos, s.lim AS lim, arrayMap((v, g) -> toFloat32(v * (1 / sqrt(arraySum(arrayMap(e -> e * e, s.x)) / length(s.x) + toFloat64(9.999999974752427e-07))) * g), s.x, nw.vec) AS h, toUInt8(1) AS one FROM r AS s CROSS JOIN (SELECT vec FROM vectors WHERE model = 'granite' AND kind = 'output_norm' AND layer = -1) AS nw WHERE s.kind = 'x' AND s.layer = 24
),
lg AS
(
SELECT f.t AS t, any(f.pos) AS pos, any(f.lim) AS lim,
       argMax(u.token_id, dotProduct(u.vec, f.h)) AS next,
       arrayMap(p -> toFloat32(p.2 / toFloat64(6.0)), arraySort(groupArray((u.token_id, dotProduct(u.vec, f.h))))) AS logits
FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = 'granite') AS u
INNER JOIN f ON f.one = u.one
GROUP BY f.t
),
nx AS
(
SELECT g.t AS t, g.pos AS pos, g.lim AS lim, g.next AS next, g.logits AS logits, g.t = max(g.t) OVER () AND g.pos + 1 < g.lim AND g.next NOT IN (0) AS more FROM lg AS g
)
SELECT kd AS o_kind, if(kd = 'tok', 24, 0) AS o_layer, if(kd = 'tok', g.t, 0) AS o_t, g.pos + 1 AS o_pos,
       if(kd = 'tok', g.next, 0) AS o_token,
       if(kd = 'tok', g.logits, arrayMap(e -> toFloat32(e * toFloat64(12.0)), v.vec)) AS o_x,
       CAST([] AS Array(Float32)) AS o_v, g.lim AS o_lim
FROM (SELECT token_id, vec FROM vocab WHERE model = 'granite') AS v
INNER JOIN nx AS g ON g.next = v.token_id
ARRAY JOIN if(g.more, ['tok', 'x'], ['tok']) AS kd
    )
)
)
SELECT arrayMap(p -> p.2, arraySort(groupArray((r.pos, r.token)))) FROM r WHERE r.kind = 'tok' AND r.pos >= r.lim - (least(toUInt32(llm_max_tokens_), 256)) AND r.pos < r.lim AND r.token NOT IN (0)
SETTINGS max_recursive_cte_evaluation_depth = 6435
);

CREATE OR REPLACE FUNCTION queryLLM AS (llm_model_, llm_question_) -> llm_detokenize(llm_model_, llm_generate(llm_model_, llm_chat(if(throwIf(llm_model_ != 'granite', 'llm_generate is installed for model ' || 'granite') = 0, llm_model_, ''), llm_question_), 32));

