"""The whole generation as one SELECT: a recursive CTE folds the step function over the state.

    WITH RECURSIVE r AS (
        <the prompt's embeddings: 'x' rows of layer 0>
        UNION ALL
        <one step: the next state from the previous one>
    )
    SELECT pos, token, x FROM r WHERE kind = 'tok'

The state is a set of rows, never written to a table: each iteration of the
recursive CTE sees only the rows the previous iteration produced, so the step

    - carries the KV cache ('kv' rows) forward unchanged, while there is work left,
    - runs layer L on the 'x' rows (L < n_layer) -> 'kv' rows of L, 'x' rows of L + 1,
    - or runs the output head (L = n_layer) -> a 'tok' row per position, and the chosen token's
      embedding as the 'x' row of layer 0 at the next position, until n_new tokens are made.

'tok' rows are produced once and not carried: the result of a recursive CTE is the union of all
iterations, so the outer SELECT collects them. When the last head step emits no 'x' row, the next
iteration carries nothing either, and the recursion stops.

Nothing is written anywhere: no table, no INSERT, no temporary table. It is a pure function of
the prompt and the weight tables. Inside the recursion a scalar subquery on ``r`` reads as NULL,
so the current layer reaches the weight tables as ``layer IN (SELECT layer FROM r ...)`` (an IN
subquery still drives the primary key), and norm weights and biases are JOINed, not subqueried.
The big tables are the left side of their joins: an idle branch (no rows on the right) reads nothing.

The step is analysed and planned again on every iteration, and a CTE is expanded at each
reference, so each branch is one chain in which every CTE is read exactly once (see _layer_branch).
"""

from __future__ import annotations


def _quote(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


# The model's hyperparameters, read from its row of ``models`` once per query and bound by name
# (WITH (SELECT ...) AS g_...): constants, also inside the recursion.
HYPER = {
    "g_n_layer": "n_layer",
    "g_n_head": "n_head",
    "g_n_head_kv": "n_head_kv",
    "g_head_dim": "head_dim",
    "g_rope_base": "rope_base",
    "g_rope_neox": "rope_neox",
    "g_rms_eps": "rms_eps",
    "g_attn_scale": "attn_scale",
    "g_embedding_scale": "embedding_scale",
    "g_residual_scale": "residual_scale",
    "g_logit_scale": "logit_scale",
    "g_n_expert_used": "n_expert_used",
    "g_stop": "stop",
}

# The recursion depth setting must be a literal: enough steps for this many layers.
MAX_LAYERS = 128


def rms_norm(x: str, w: str) -> str:
    inv = f"(1 / sqrt(arraySum(arrayMap(e -> e * e, {x})) / length({x}) + g_rms_eps))"
    return f"arrayMap((v, g) -> toFloat32(v * {inv} * g), {x}, {w})"


def residual_add(x: str, f: str) -> str:
    return f"arrayMap((a, b) -> toFloat32(a + g_residual_scale * b), {x}, {f})"


def rope(x: str, pos: str) -> str:
    """Rotary position embedding of every head in ``x`` (all heads concatenated) at position ``pos``.

    Element i belongs to head i / head_dim; j = i % head_dim is its index inside the head.
    Pair m turns by pos * base^(-2m / head_dim). The pairs are adjacent elements (2m, 2m+1), as
    llama.cpp does for Granite, or with rope_neox the two halves of the head (m, m + head_dim/2),
    as for Qwen3.
    """
    j, half = "(i % g_head_dim)", "intDiv(g_head_dim, 2)"
    m = f"if(g_rope_neox = 1, {j} % {half}, intDiv({j}, 2))"
    # neox, first half: x cos - x[+half] sin; second half: x cos + x[-half] sin
    # pairs, even: x cos - x[+1] sin; odd: x cos + x[-1] sin
    partner = (
        f"if(g_rope_neox = 1, if({j} < {half}, -{x}[i + {half} + 1], {x}[i - {half} + 1]), "
        f"if({j} % 2 = 0, -{x}[i + 2], {x}[i]))"
    )
    angle = f"(toFloat64({pos}) * pow(g_rope_base, -2 * {m} / g_head_dim))"
    return f"arrayMap(i -> toFloat32({x}[i + 1] * cos({angle}) + {partner} * sin({angle})), range(length({x})))"


def head_rms_norm(x: str, w: str) -> str:
    """RMSNorm of each head of ``x`` (heads concatenated) with the same weight ``w`` (head_dim)."""
    return (
        f"arrayFlatten(arrayMap(hh -> arrayMap(sl -> {rms_norm('sl', w)}, "
        f"[arraySlice({x}, hh * g_head_dim + 1, g_head_dim)])[1], range(intDiv(length({x}), g_head_dim))))"
    )


def with_sql(ctes: list[tuple[str, str]]) -> str:
    """``WITH name AS (body), ...`` from a list of (name, body)."""
    return "WITH\n" + ",\n".join(f"{name} AS\n(\n{body.strip()}\n)" for name, body in ctes) + "\n"


EMPTY = "CAST([] AS Array(Float32))"
OUT = "o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim"


class RecursiveSQL:
    def __init__(self, model: str, stop: list[int] | None = None, *, layer_limit: str = "g_n_layer"):
        """``model``: the model's name as an SQL expression (a literal, or a function parameter).
        ``stop``: token ids after which no further token is generated; by default the model's own."""
        self.m = model
        self.stop = "g_stop" if stop is None else "CAST([" + ", ".join(str(int(s)) for s in stop) + "] AS Array(UInt32))"
        # the current layer, for the weight tables' primary key (an IN subquery: a scalar
        # subquery on r reads as NULL inside the recursion)
        self.layer_limit = layer_limit
        self.L = f"(SELECT layer FROM r WHERE kind = 'x' AND layer < {self.layer_limit})"

    def hyper(self) -> str:
        # assumeNotNull: a scalar subquery is Nullable, and Nullable would spread through every array
        return ",\n".join(
            f"assumeNotNull((SELECT any({col}) FROM models WHERE model = {self.m})) AS {name}" for name, col in HYPER.items()
        )

    def vector_rel(self, kind: str, layer: str) -> str:
        """Subquery (layer, vec) for rows of ``vectors`` (no scalar subquery, so it also works inside
        a recursive CTE)."""
        return f"(SELECT layer, vec FROM vectors WHERE model = {self.m} AND kind = {_quote(kind)} AND layer IN {layer})"

    @staticmethod
    def prompt_sql(prompt: list[int] | str) -> str:
        """The prompt as an SQL expression of type Array(UInt32): a literal for a list of ids,
        or any expression (e.g. a function that tokenizes text)."""
        if isinstance(prompt, str):
            return prompt
        return "CAST([" + ", ".join(str(int(t)) for t in prompt) + "] AS Array(UInt32))"

    @staticmethod
    def n_sql(n_new: int | str) -> str:
        """The number of tokens to generate as SQL: an int, or a constant expression (e.g. from a
        request's max_tokens)."""
        return str(int(n_new)) if isinstance(n_new, int) else f"({n_new})"

    def _anchor(self, prompt: list[int] | str, n_new: int | str) -> str:
        """The prompt's embeddings as 'x' rows of layer 0. Every state row carries ``lim``, the
        position at which generation stops (prompt length + n_new), so the step needs no literal."""
        return f"""SELECT 'x' AS kind, toInt32(0) AS layer, toUInt32(i.ix) AS t, toUInt32(i.ix) AS pos,
       toUInt32(i.tok) AS token, arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec) AS x,
       {EMPTY} AS v, toUInt32(i.n + {self.n_sql(n_new)}) AS lim
FROM
(
    SELECT k - 1 AS ix, toks[k] AS tok, length(toks) AS n  -- not "k - 1 AS k": the alias would replace k in toks[k]
    FROM (SELECT {self.prompt_sql(prompt)} AS toks)
    ARRAY JOIN arrayEnumerate(toks) AS k
) AS i
INNER JOIN (SELECT token_id, vec FROM vocab WHERE model = {self.m}) AS v ON v.token_id = i.tok"""

    def _carry(self) -> str:
        """The KV cache, unchanged, as long as there is an 'x' row to work on."""
        return f"""SELECT 'kv' AS o_kind, c.layer AS o_layer, c.t AS o_t, c.pos AS o_pos, c.token AS o_token,
       c.x AS o_x, c.v AS o_v, c.lim AS o_lim
FROM r AS c
CROSS JOIN (SELECT count() AS n FROM r WHERE kind = 'x' HAVING n > 0) AS busy
WHERE c.kind = 'kv'"""

    def _proj(self, src: str, col: str, cond: str = "") -> str:
        """A projection inside ``GROUP BY s.t``: W · src.col as Array(Float32) in row order.
        ``cond`` picks the weight rows of one tensor out of several."""
        rows = f"(w.row_id, dotProduct(w.vec, {src}.{col}))"
        agg = f"groupArrayIf({rows}, {cond})" if cond else f"groupArray({rows})"
        return f"arrayMap(v -> toFloat32(v), arrayMap(p -> p.2, arraySort({agg})))"

    def _weights(self, kinds: list[str]) -> str:
        return (
            f"(SELECT tensor, row_id, vec FROM weights WHERE model = {self.m} AND tensor IN ({', '.join(map(_quote, kinds))}) "
            f"AND layer IN {self.L} AND expert = 0) AS w"
        )

    def _projection_source(self, src: str, kinds: list[str]) -> str:
        return f"FROM {src} AS s\nCROSS JOIN {self._weights(kinds)}"

    def _router_source(self) -> str:
        return (
            "FROM h2 AS s\n"
            f"        CROSS JOIN (SELECT expert, key FROM router WHERE model = {self.m} AND layer IN {self.L}) AS ro"
        )

    def _ffn_source(self) -> str:
        return (
            f"FROM (SELECT expert, gate, up, value FROM ffn_neurons WHERE model = {self.m} AND layer IN {self.L}) AS n\n"
            "    INNER JOIN routed AS wt ON wt.expert = n.expert"
        )

    def _head_source(self) -> str:
        return (
            f"FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = {self.m}) AS u\n"
            "INNER JOIN f ON f.one = u.one"
        )

    def _attention(self) -> str:
        """Attention of one new token over the keys/values ``Ks``/``Vs`` of every position up to
        its own (Array(Array(Float32)), all KV heads side by side), with its query ``q``:
        per head, softmax(q·k * scale) weighted sum of v; the heads concatenated."""
        # A lambda copies every column it captures once per element it maps over. So the big arrays
        # (Ks, Vs) are only ever mapped over, never captured by a lambda that maps over something
        # else: capturing Vs in a lambda over the 64 output dimensions took 6 GiB for a 50-token
        # prompt. Small values are bound once with arrayMap(name -> ..., [value])[1].
        hd = "g_head_dim"
        kv0 = f"intDiv(hh, intDiv(g_n_head, g_n_head_kv)) * {hd}"  # offset of the head's KV head
        scores = (
            f"arrayMap(qh -> arrayMap(kk -> dotProduct(qh, arraySlice(kk, {kv0} + 1, {hd})) * g_attn_scale, Ks), "
            f"[arraySlice(q, hh * {hd} + 1, {hd})])[1]"
        )
        weighted = f"arrayMap((wj, vj) -> arrayMap(z -> z * wj, arraySlice(vj, {kv0} + 1, {hd})), e, Vs)"
        out = f"arrayMap(se -> arrayMap(z -> toFloat32(z / se), arrayReduce('sumForEach', {weighted})), [arraySum(e)])[1]"
        return (
            f"arrayFlatten(arrayMap(hh -> arrayMap(sc -> arrayMap(e -> {out}, "
            f"[arrayMap(mx -> arrayMap(s0 -> exp(s0 - mx), sc), [arrayMax(sc)])[1]])[1], [{scores}])[1], range(g_n_head)))"
        )

    def _layer_branch(self, kv_kind: str = "kv") -> str:
        """One layer on the 'x' rows, as a chain in which every CTE is read exactly once.

        A CTE is expanded at each reference, and the recursive step is planned again on every
        iteration, so a CTE read twice doubles its whole subtree's planning on every step. The
        chain carries the columns that later steps need (x, k, v, pos, layer, lim) instead of
        joining back, and the K/V of the new tokens leave with the residual stream at the end."""
        L = self.L
        carry = "s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim"
        agg = "s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim"
        q = self._proj("s", "h", "w.tensor = 'attn_q'")
        k = self._proj("s", "h", "w.tensor = 'attn_k'")
        v = self._proj("s", "h", "w.tensor = 'attn_v'")
        o = self._proj("s", "att")
        # A model with attn_q_norm/attn_k_norm (Qwen3) normalises each head of q and k before RoPE;
        # without them (LEFT JOIN: an empty vec) q and k go to RoPE as they are. The input of RoPE
        # is bound once per row with arrayMap(name -> ..., [value])[1], since RoPE reads each
        # element twice.
        rq = f"arrayMap(qq -> {rope('qq', 's.pos')}, [if(length(qn.vec) > 0, {head_rms_norm('s.q', 'qn.vec')}, s.q)])[1]"
        rk = f"arrayMap(kk -> {rope('kk', 's.pos')}, [if(length(kn.vec) > 0, {head_rms_norm('s.k', 'kn.vec')}, s.k)])[1]"
        ctes = [
            (
                "h1",
                f"SELECT {carry}, s.x AS x, {rms_norm('s.x', 'nw.vec')} AS h "
                f"FROM r AS s CROSS JOIN {self.vector_rel('attn_norm', L)} AS nw "
                f"WHERE s.kind = 'x' AND s.layer < {self.layer_limit}",
            ),
            (
                "qkv",
                f"SELECT {agg}, any(s.x) AS x, {q} AS q, {k} AS k, {v} AS v\n"
                f"{self._projection_source('h1', ['attn_q', 'attn_k', 'attn_v'])}\nGROUP BY s.t",
            ),
            (
                "rot",
                f"SELECT {carry}, s.x AS x, {rq} AS q, {rk} AS k, s.v AS v FROM qkv AS s\n"
                f"LEFT JOIN {self.vector_rel('attn_q_norm', L)} AS qn ON qn.layer = s.layer\n"
                f"LEFT JOIN {self.vector_rel('attn_k_norm', L)} AS kn ON kn.layer = s.layer",
            ),
            # every key/value up to the token's position: the cached ones of this layer and the new
            # ones (a new token also sees the new tokens before it), gathered by a running window
            (
                "att",
                f"""
SELECT t, pos, layer, lim, x, k, v, {self._attention()} AS att
FROM
(
    SELECT new, t, pos, layer, lim, x, q, k, v,
           groupArray(k) OVER w AS Ks, groupArray(v) OVER w AS Vs
    FROM
    (
        SELECT 1 AS new, s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim, s.x AS x, s.q AS q, s.k AS k, s.v AS v
        FROM rot AS s
        UNION ALL
        SELECT 0, toUInt32(0), c.pos, toInt32(0), toUInt32(0), {EMPTY}, {EMPTY}, c.x, c.v
        FROM r AS c WHERE c.kind = 'kv' AND c.layer IN {L}
    )
    WINDOW w AS (ORDER BY pos ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
WHERE new = 1""",
            ),
            (
                "x1",
                f"SELECT {agg}, any(s.k) AS k, any(s.v) AS v, {residual_add('any(s.x)', o)} AS x\n"
                f"{self._projection_source('att', ['attn_output'])}\nGROUP BY s.t",
            ),
            (
                "h2",
                f"SELECT {carry}, s.k AS k, s.v AS v, s.x AS x, {rms_norm('s.x', 'nw.vec')} AS h "
                f"FROM x1 AS s CROSS JOIN {self.vector_rel('ffn_norm', L)} AS nw",
            ),
            # the n_expert_used experts with the highest router logits, weighted by the softmax of
            # those logits. A dense model has one expert with a zero key: weight exp(0) / exp(0) = 1.
            (
                "routed",
                f"""
SELECT t, pos, layer, lim, k, v, x, h, expert, e / sum(e) OVER (PARTITION BY t) AS w
FROM
(
    SELECT t, pos, layer, lim, k, v, x, h, expert, exp(logit - max(logit) OVER (PARTITION BY t)) AS e
    FROM
    (
        SELECT {carry}, s.k AS k, s.v AS v, s.x AS x, s.h AS h, ro.expert AS expert, dotProduct(ro.key, s.h) AS logit
        {self._router_source()}
        ORDER BY t, logit DESC
        LIMIT g_n_expert_used BY t
    )
)""",
            ),
            # the neurons are the left side: the hash table is built from the few routed rows,
            # and only the chosen experts' neurons pass the join
            (
                "ff",
                f"""
SELECT t, any(pos) AS pos, any(layer) AS layer, any(lim) AS lim, any(k) AS k, any(v) AS v, any(x) AS x,
       sumForEach(arrayMap(z -> z * c, value)) AS out
FROM
(
    SELECT wt.t AS t, wt.pos AS pos, wt.layer AS layer, wt.lim AS lim, wt.k AS k, wt.v AS v, wt.x AS x,
           n.value AS value, dotProduct(n.gate, wt.h) AS gs,
           wt.w * (gs / (1 + exp(-gs))) * dotProduct(n.up, wt.h) AS c
    {self._ffn_source()}
)
GROUP BY t""",
            ),
        ]
        x2 = residual_add("f.x", "f.out")
        return (
            with_sql(ctes)
            + f"""SELECT kd AS o_kind, if(kd = '{kv_kind}', layer, layer + 1) AS o_layer, t AS o_t, pos AS o_pos, 0 AS o_token,
       if(kd = '{kv_kind}', k, x2) AS o_x, if(kd = '{kv_kind}', v, {EMPTY}) AS o_v, lim AS o_lim
FROM (SELECT f.t AS t, f.pos AS pos, f.layer AS layer, f.lim AS lim, f.k AS k, f.v AS v, {x2} AS x2 FROM ff AS f)
ARRAY JOIN ['{kv_kind}', 'x'] AS kd"""
        )

    def _head_branch(self) -> str:
        """The output head on the 'x' rows of layer n_layer, also as a chain read once: a 'tok' row
        per position, and for the last position (unless the limit or a stop token is reached) the
        chosen token's embedding as the 'x' row of layer 0 at the next position. The big tables are
        the left side of their joins, so an idle head (no rows on the right) reads neither."""
        m = self.m
        ctes = [
            (
                "f",
                f"SELECT s.t AS t, s.pos AS pos, s.lim AS lim, {rms_norm('s.x', 'nw.vec')} AS h, toUInt8(1) AS one "
                f"FROM r AS s CROSS JOIN {self.vector_rel('output_norm', '(-1)')} AS nw "
                f"WHERE s.kind = 'x' AND s.layer = g_n_layer",
            ),
            (
                "lg",
                f"""
SELECT f.t AS t, any(f.pos) AS pos, any(f.lim) AS lim,
       argMax(u.token_id, dotProduct(u.vec, f.h)) AS next,
       arrayMap(p -> toFloat32(p.2 / g_logit_scale), arraySort(groupArray((u.token_id, dotProduct(u.vec, f.h))))) AS logits
{self._head_source()}
GROUP BY f.t""",
            ),
            (
                "nx",
                "SELECT g.t AS t, g.pos AS pos, g.lim AS lim, g.next AS next, g.logits AS logits, "
                f"g.t = max(g.t) OVER () AND g.pos + 1 < g.lim AND NOT has({self.stop}, g.next) AS more FROM lg AS g",
            ),
        ]
        return (
            with_sql(ctes)
            + f"""SELECT kd AS o_kind, if(kd = 'tok', g_n_layer, 0) AS o_layer, if(kd = 'tok', g.t, 0) AS o_t, g.pos + 1 AS o_pos,
       if(kd = 'tok', g.next, 0) AS o_token,
       if(kd = 'tok', g.logits, arrayMap(e -> toFloat32(e * g_embedding_scale), v.vec)) AS o_x,
       {EMPTY} AS o_v, g.lim AS o_lim
FROM (SELECT token_id, vec FROM vocab WHERE model = {m}) AS v
INNER JOIN nx AS g ON g.next = v.token_id
ARRAY JOIN if(g.more, ['tok', 'x'], ['tok']) AS kd"""
        )

    def step(self) -> str:
        return self._state_union([self._carry(), self._layer_branch(), self._head_branch()])

    @staticmethod
    def _state_union(parts: list[str]) -> str:
        union = "\n    UNION ALL\n".join(f"    SELECT {OUT} FROM\n    (\n{p}\n    )" for p in parts)
        return f"""SELECT o_kind AS kind, toInt32(o_layer) AS layer, toUInt32(o_t) AS t, toUInt32(o_pos) AS pos,
       toUInt32(o_token) AS token, o_x AS x, o_v AS v, toUInt32(o_lim) AS lim
FROM
(
{union}
)"""

    @staticmethod
    def n_steps(n_new: int) -> int:
        """A bound on the recursion depth: one step per layer and one for the head, per token."""
        return (n_new + 1) * (MAX_LAYERS + 1)

    def recursive_cte(self, prompt: list[int] | str, n_new: int | str) -> str:
        return f"""WITH RECURSIVE
{self.hyper()},
r AS
(
{self._anchor(prompt, n_new)}
UNION ALL
{self.step()}
)
"""

    def _generated(self, n_new: int | str) -> str:
        """Condition on 'tok' rows of r: the generated tokens (not the prompt's), without stop tokens."""
        return f"r.kind = 'tok' AND r.pos >= r.lim - {self.n_sql(n_new)} AND r.pos < r.lim AND NOT has({self.stop}, r.token)"

    def tokens_select(self, prompt: list[int] | str, n_new: int | str, max_new: int | None = None) -> str:
        """A SELECT returning one value: the generated token ids, Array(UInt32). For use as a scalar
        subquery (``llm_generate``). ``n_new`` may be an SQL expression; then ``max_new`` bounds it
        (the recursion depth setting must be a literal)."""
        if max_new is None:
            max_new = int(n_new)
        return (
            self.recursive_cte(prompt, n_new)
            + f"SELECT arrayMap(p -> p.2, arraySort(groupArray((r.pos, r.token)))) FROM r WHERE {self._generated(n_new)}\n"
            + f"SETTINGS max_recursive_cte_evaluation_depth = {self.n_steps(max_new) + 10}"
        )

    def query(self, prompt: list[int] | str, n_new: int) -> str:
        """The one SELECT, returning JSON rows (pos, token, logits) for every position."""
        return f"""{self.recursive_cte(prompt, n_new)}SELECT pos, token, x FROM r WHERE kind = 'tok' ORDER BY pos
SETTINGS max_recursive_cte_evaluation_depth = {self.n_steps(n_new) + 10}
FORMAT JSONCompactEachRow
"""


def function_sqls(n_new: int = 32, max_tokens: int = 256) -> list[str]:
    """CREATE FUNCTION llm_generate and queryLLM, the same for every model. ``n_new``: queryLLM's
    answer length; ``max_tokens``: the most llm_generate makes (bounds the recursion depth)."""
    # parameter names must not appear as identifiers in the body: a SQL function substitutes them
    # everywhere (a parameter called "model" would replace the column in WHERE model = ...)
    m, p, n, q = "llm_model_", "llm_prompt_", "llm_max_tokens_", "llm_question_"
    # llm_tokenize fails for a model that is not in models
    tokens = RecursiveSQL(m).tokens_select(
        f"llm_tokenize({m}, {p})", f"least(toUInt32({n}), {int(max_tokens)})", max_new=max_tokens
    )
    return [
        f"CREATE OR REPLACE FUNCTION llm_generate AS ({m}, {p}, {n}) -> (\n{tokens}\n)",
        f"CREATE OR REPLACE FUNCTION queryLLM AS ({m}, {q}) -> "
        f"llm_detokenize({m}, llm_generate({m}, llm_chat({m}, {q}), {int(n_new)}))",
    ]


def functions_sql(n_new: int = 32, max_tokens: int = 256) -> str:
    """Every CREATE FUNCTION statement, as it appears in sql/schema.sql: the tokenizer and chat
    template (llm_tokenize, llm_detokenize, llm_apply_template, llm_chat), then llm_generate and
    queryLLM. None depends on a model: they read the model's row of ``models``."""
    from .tokenizer import function_sqls as tokenizer_sqls

    sqls = tokenizer_sqls() + function_sqls(n_new, max(n_new, max_tokens))
    return "".join(s + ";\n\n" for s in sqls)
