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

from pathlib import Path

from .reader import Config, GGUFModel


def _quote(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _f(v: float) -> str:
    """A float literal ClickHouse reads exactly (repr round-trips)."""
    return f"toFloat64({float(v)!r})"


def rms_norm(x: str, w: str, eps: float) -> str:
    inv = f"(1 / sqrt(arraySum(arrayMap(e -> e * e, {x})) / length({x}) + {_f(eps)}))"
    return f"arrayMap((v, g) -> toFloat32(v * {inv} * g), {x}, {w})"


def residual_add(x: str, f: str, s: float = 1.0) -> str:
    return f"arrayMap((a, b) -> toFloat32(a + {_f(s)} * b), {x}, {f})"


def rope(x: str, pos: str, head_dim: int, base: float, neox: bool = False) -> str:
    """Rotary position embedding of every head in ``x`` (all heads concatenated) at position ``pos``.

    Element i belongs to head i / head_dim; j = i % head_dim is its index inside the head.
    Pair m turns by pos * base^(-2m / head_dim). The pairs are adjacent elements (2m, 2m+1), as
    llama.cpp does for Granite, or with ``neox`` the two halves of the head (m, m + head_dim/2),
    as for Qwen3.
    """
    hd = int(head_dim)
    j = f"(i % {hd})"
    if neox:
        half = hd // 2
        m = f"({j} % {half})"
        # first half: x cos - x[+half] sin; second half: x cos + x[-half] sin
        partner = f"if({j} < {half}, -{x}[i + {half + 1}], {x}[i - {half - 1}])"
    else:
        m = f"intDiv({j}, 2)"
        # even: x cos - x[+1] sin; odd: x cos + x[-1] sin
        partner = f"if({j} % 2 = 0, -{x}[i + 2], {x}[i])"
    angle = f"(toFloat64({pos}) * pow({_f(base)}, -2 * {m} / {hd}))"
    return f"arrayMap(i -> toFloat32({x}[i + 1] * cos({angle}) + {partner} * sin({angle})), range(length({x})))"


def head_rms_norm(x: str, w: str, head_dim: int, eps: float) -> str:
    """RMSNorm of each head of ``x`` (heads concatenated) with the same weight ``w`` (head_dim)."""
    hd = int(head_dim)
    return (
        f"arrayFlatten(arrayMap(hh -> arrayMap(sl -> {rms_norm('sl', w, eps)}, "
        f"[arraySlice({x}, hh * {hd} + 1, {hd})])[1], range(intDiv(length({x}), {hd}))))"
    )


def layer_filter(layer: int | str) -> str:
    """WHERE condition on a ``layer`` column: ``layer = 3`` for an int; for an SQL expression,
    ``layer IN <expr>`` (a subquery). Inside a recursive CTE a scalar subquery on the recursive
    table reads as NULL, but an IN subquery works and still drives the primary key."""
    return f"layer = {int(layer)}" if not isinstance(layer, str) else f"layer IN {layer}"


def vector_rel(model: str, kind: str, layer: int | str) -> str:
    """Subquery (vec) for one row of ``vectors``, to CROSS JOIN (no scalar subquery, so it also
    works inside a recursive CTE; a missing layer gives no rows)."""
    return f"(SELECT vec FROM vectors WHERE model = {_quote(model)} AND kind = {_quote(kind)} AND {layer_filter(layer)})"


def with_sql(ctes: list[tuple[str, str]]) -> str:
    """``WITH name AS (body), ...`` from a list of (name, body)."""
    return "WITH\n" + ",\n".join(f"{name} AS\n(\n{body.strip()}\n)" for name, body in ctes) + "\n"


EMPTY = "CAST([] AS Array(Float32))"
OUT = "o_kind, o_layer, o_t, o_pos, o_token, o_x, o_v, o_lim"


class RecursiveSQL:
    def __init__(self, model: str, cfg, stop: tuple[int, ...] = ()):
        """``stop``: token ids (e.g. end of text) after which no further token is generated."""
        self.model, self.cfg, self.stop = model, cfg, tuple(int(s) for s in stop)
        # the current layer, for the weight tables' primary key (an IN subquery: a scalar
        # subquery on r reads as NULL inside the recursion)
        self.L = f"(SELECT layer FROM r WHERE kind = 'x' AND layer < {cfg.n_layer})"

    @staticmethod
    def prompt_sql(prompt: list[int] | str) -> str:
        """The prompt as an SQL expression of type Array(UInt32): a literal for a list of ids,
        or any expression (e.g. a UDF that tokenizes text)."""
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
       toUInt32(i.tok) AS token, arrayMap(e -> toFloat32(e * {_f(self.cfg.embedding_scale)}), v.vec) AS x,
       {EMPTY} AS v, toUInt32(i.n + {self.n_sql(n_new)}) AS lim
FROM
(
    SELECT k - 1 AS ix, toks[k] AS tok, length(toks) AS n  -- not "k - 1 AS k": the alias would replace k in toks[k]
    FROM (SELECT {self.prompt_sql(prompt)} AS toks)
    ARRAY JOIN arrayEnumerate(toks) AS k
) AS i
INNER JOIN (SELECT token_id, vec FROM vocab WHERE model = {_quote(self.model)}) AS v ON v.token_id = i.tok"""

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
        m = _quote(self.model)
        return (
            f"(SELECT tensor, row_id, vec FROM weights WHERE model = {m} AND tensor IN ({', '.join(map(_quote, kinds))}) "
            f"AND layer IN {self.L} AND expert = 0) AS w"
        )

    def _attention(self) -> str:
        """Attention of one new token over the keys/values ``Ks``/``Vs`` of every position up to
        its own (Array(Array(Float32)), all KV heads side by side), with its query ``q``:
        per head, softmax(q·k * scale) weighted sum of v; the heads concatenated."""
        c = self.cfg
        hd, rep, nh = int(c.head_dim), int(c.n_head) // int(c.n_head_kv), int(c.n_head)
        scale = c.attn_scale
        # A lambda copies every column it captures once per element it maps over. So the big arrays
        # (Ks, Vs) are only ever mapped over, never captured by a lambda that maps over something
        # else: capturing Vs in a lambda over the 64 output dimensions took 6 GiB for a 50-token
        # prompt. Small values are bound once with arrayMap(name -> ..., [value])[1].
        kv0 = f"intDiv(hh, {rep}) * {hd}"  # offset of the head's KV head
        scores = (
            f"arrayMap(qh -> arrayMap(kk -> dotProduct(qh, arraySlice(kk, {kv0} + 1, {hd})) * {_f(scale)}, Ks), "
            f"[arraySlice(q, hh * {hd} + 1, {hd})])[1]"
        )
        weighted = f"arrayMap((wj, vj) -> arrayMap(z -> z * wj, arraySlice(vj, {kv0} + 1, {hd})), e, Vs)"
        out = f"arrayMap(se -> arrayMap(z -> toFloat32(z / se), arrayReduce('sumForEach', {weighted})), [arraySum(e)])[1]"
        return (
            f"arrayFlatten(arrayMap(hh -> arrayMap(sc -> arrayMap(e -> {out}, "
            f"[arrayMap(mx -> arrayMap(s0 -> exp(s0 - mx), sc), [arrayMax(sc)])[1]])[1], [{scores}])[1], range({nh})))"
        )

    def _layer_branch(self) -> str:
        """One layer on the 'x' rows, as a chain in which every CTE is read exactly once.

        A CTE is expanded at each reference, and the recursive step is planned again on every
        iteration, so a CTE read twice doubles its whole subtree's planning on every step. The
        chain carries the columns that later steps need (x, k, v, pos, layer, lim) instead of
        joining back, and the K/V of the new tokens leave with the residual stream at the end."""
        c, m, n = self.cfg, _quote(self.model), self.cfg.n_layer
        rs = c.residual_scale
        carry = "s.t AS t, s.pos AS pos, s.layer AS layer, s.lim AS lim"
        agg = "s.t AS t, any(s.pos) AS pos, any(s.layer) AS layer, any(s.lim) AS lim"
        q = self._proj("s", "h", "w.tensor = 'attn_q'")
        k = self._proj("s", "h", "w.tensor = 'attn_k'")
        v = self._proj("s", "h", "w.tensor = 'attn_v'")
        o = self._proj("s", "att")
        if c.qk_norm:
            # the q/k RMSNorm of each head comes before RoPE; it is bound once per row with
            # arrayMap(name -> ..., [value])[1], since RoPE reads each element twice
            nq = head_rms_norm("s.q", "qn.vec", c.head_dim, c.rms_eps)
            nk = head_rms_norm("s.k", "kn.vec", c.head_dim, c.rms_eps)
            rq = f"arrayMap(qq -> {rope('qq', 's.pos', c.head_dim, c.rope_base, c.rope_neox)}, [{nq}])[1]"
            rk = f"arrayMap(kk -> {rope('kk', 's.pos', c.head_dim, c.rope_base, c.rope_neox)}, [{nk}])[1]"
            norms = (
                f" CROSS JOIN {vector_rel(self.model, 'attn_q_norm', self.L)} AS qn"
                f" CROSS JOIN {vector_rel(self.model, 'attn_k_norm', self.L)} AS kn"
            )
        else:
            rq = rope("s.q", "s.pos", c.head_dim, c.rope_base, c.rope_neox)
            rk = rope("s.k", "s.pos", c.head_dim, c.rope_base, c.rope_neox)
            norms = ""
        ctes = [
            (
                "h1",
                f"SELECT {carry}, s.x AS x, {rms_norm('s.x', 'nw.vec', c.rms_eps)} AS h "
                f"FROM r AS s CROSS JOIN {vector_rel(self.model, 'attn_norm', self.L)} AS nw "
                f"WHERE s.kind = 'x' AND s.layer < {n}",
            ),
            (
                "qkv",
                f"SELECT {agg}, any(s.x) AS x, {q} AS q, {k} AS k, {v} AS v\n"
                f"FROM h1 AS s\nCROSS JOIN {self._weights(['attn_q', 'attn_k', 'attn_v'])}\nGROUP BY s.t",
            ),
            ("rot", f"SELECT {carry}, s.x AS x, {rq} AS q, {rk} AS k, s.v AS v FROM qkv AS s{norms}"),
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
        FROM r AS c WHERE c.kind = 'kv' AND c.layer IN {self.L}
    )
    WINDOW w AS (ORDER BY pos ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
)
WHERE new = 1""",
            ),
            (
                "x1",
                f"SELECT {agg}, any(s.k) AS k, any(s.v) AS v, {residual_add('any(s.x)', o, rs)} AS x\n"
                f"FROM att AS s\nCROSS JOIN {self._weights(['attn_output'])}\nGROUP BY s.t",
            ),
            (
                "h2",
                f"SELECT {carry}, s.k AS k, s.v AS v, s.x AS x, {rms_norm('s.x', 'nw.vec', c.rms_eps)} AS h "
                f"FROM x1 AS s CROSS JOIN {vector_rel(self.model, 'ffn_norm', self.L)} AS nw",
            ),
        ]
        if c.n_expert:
            routed = f"""
SELECT t, pos, layer, lim, k, v, x, h, expert, e / sum(e) OVER (PARTITION BY t) AS w
FROM
(
    SELECT t, pos, layer, lim, k, v, x, h, expert, exp(logit - max(logit) OVER (PARTITION BY t)) AS e
    FROM
    (
        SELECT {carry}, s.k AS k, s.v AS v, s.x AS x, s.h AS h, ro.expert AS expert, dotProduct(ro.key, s.h) AS logit
        FROM h2 AS s
        CROSS JOIN (SELECT expert, key FROM router WHERE model = {m} AND layer IN {self.L}) AS ro
        ORDER BY t, logit DESC
        LIMIT {int(c.n_expert_used)} BY t
    )
)"""
        else:  # dense: every token goes to expert 0 with weight 1
            routed = f"SELECT {carry}, s.k AS k, s.v AS v, s.x AS x, s.h AS h, toUInt16(0) AS expert, toFloat64(1) AS w FROM h2 AS s"
        ctes += [
            ("routed", routed),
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
    FROM (SELECT expert, gate, up, value FROM ffn_neurons WHERE model = {m} AND layer IN {self.L}) AS n
    INNER JOIN routed AS wt ON wt.expert = n.expert
)
GROUP BY t""",
            ),
        ]
        x2 = residual_add("f.x", "f.out", rs)
        return (
            with_sql(ctes)
            + f"""SELECT kd AS o_kind, if(kd = 'kv', layer, layer + 1) AS o_layer, t AS o_t, pos AS o_pos, 0 AS o_token,
       if(kd = 'kv', k, x2) AS o_x, if(kd = 'kv', v, {EMPTY}) AS o_v, lim AS o_lim
FROM (SELECT f.t AS t, f.pos AS pos, f.layer AS layer, f.lim AS lim, f.k AS k, f.v AS v, {x2} AS x2 FROM ff AS f)
ARRAY JOIN ['kv', 'x'] AS kd"""
        )

    def _head_branch(self) -> str:
        """The output head on the 'x' rows of layer n_layer, also as a chain read once: a 'tok' row
        per position, and for the last position (unless the limit or a stop token is reached) the
        chosen token's embedding as the 'x' row of layer 0 at the next position. The big tables are
        the left side of their joins, so an idle head (no rows on the right) reads neither."""
        c, m, n = self.cfg, _quote(self.model), self.cfg.n_layer
        stop = f" AND g.next NOT IN ({', '.join(map(str, self.stop))})" if self.stop else ""
        ctes = [
            (
                "f",
                f"SELECT s.t AS t, s.pos AS pos, s.lim AS lim, {rms_norm('s.x', 'nw.vec', c.rms_eps)} AS h, toUInt8(1) AS one "
                f"FROM r AS s CROSS JOIN {vector_rel(self.model, 'output_norm', -1)} AS nw "
                f"WHERE s.kind = 'x' AND s.layer = {n}",
            ),
            (
                "lg",
                f"""
SELECT f.t AS t, any(f.pos) AS pos, any(f.lim) AS lim,
       argMax(u.token_id, dotProduct(u.vec, f.h)) AS next,
       arrayMap(p -> toFloat32(p.2 / {_f(c.logit_scale)}), arraySort(groupArray((u.token_id, dotProduct(u.vec, f.h))))) AS logits
FROM (SELECT token_id, vec, toUInt8(1) AS one FROM unembed WHERE model = {m}) AS u
INNER JOIN f ON f.one = u.one
GROUP BY f.t""",
            ),
            (
                "nx",
                "SELECT g.t AS t, g.pos AS pos, g.lim AS lim, g.next AS next, g.logits AS logits, "
                f"g.t = max(g.t) OVER () AND g.pos + 1 < g.lim{stop} AS more FROM lg AS g",
            ),
        ]
        return (
            with_sql(ctes)
            + f"""SELECT kd AS o_kind, if(kd = 'tok', {n}, 0) AS o_layer, if(kd = 'tok', g.t, 0) AS o_t, g.pos + 1 AS o_pos,
       if(kd = 'tok', g.next, 0) AS o_token,
       if(kd = 'tok', g.logits, arrayMap(e -> toFloat32(e * {_f(c.embedding_scale)}), v.vec)) AS o_x,
       {EMPTY} AS o_v, g.lim AS o_lim
FROM (SELECT token_id, vec FROM vocab WHERE model = {m}) AS v
INNER JOIN nx AS g ON g.next = v.token_id
ARRAY JOIN if(g.more, ['tok', 'x'], ['tok']) AS kd"""
        )

    def step(self) -> str:
        parts = [self._carry(), self._layer_branch(), self._head_branch()]
        union = "\n    UNION ALL\n".join(f"    SELECT {OUT} FROM\n    (\n{p}\n    )" for p in parts)
        return f"""SELECT o_kind AS kind, toInt32(o_layer) AS layer, toUInt32(o_t) AS t, toUInt32(o_pos) AS pos,
       toUInt32(o_token) AS token, o_x AS x, o_v AS v, toUInt32(o_lim) AS lim
FROM
(
{union}
)"""

    def n_steps(self, n_new: int) -> int:
        return (n_new + 1) * (self.cfg.n_layer + 1)

    def recursive_cte(self, prompt: list[int] | str, n_new: int | str) -> str:
        return f"""WITH RECURSIVE r AS
(
{self._anchor(prompt, n_new)}
UNION ALL
{self.step()}
)
"""

    def _generated(self, n_new: int | str) -> str:
        """Condition on 'tok' rows of r: the generated tokens (not the prompt's), without stop tokens."""
        stop = f" AND r.token NOT IN ({', '.join(map(str, self.stop))})" if self.stop else ""
        return f"r.kind = 'tok' AND r.pos >= r.lim - {self.n_sql(n_new)} AND r.pos < r.lim{stop}"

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

    def query(self, prompt: list[int] | str, n_new: int, output: str = "logits") -> str:
        """The one SELECT. ``output="logits"``: JSON rows (pos, token, logits) for every position;
        ``output="text"``: just the generated text, decoded from ``vocab`` (byte-level BPE:
        'Ġ' -> space, 'Ċ' -> newline; other non-ASCII bytes stay as BPE symbols)."""
        if output == "text":
            select = f"""SELECT replaceAll(replaceAll(arrayStringConcat(arrayMap(p -> p.2, arraySort(groupArray((r.pos, v.text))))), 'Ġ', ' '), 'Ċ', '\\n') AS text
FROM r INNER JOIN (SELECT token_id, text FROM vocab WHERE model = {_quote(self.model)}) AS v ON v.token_id = r.token
WHERE {self._generated(n_new)}"""
            fmt = "TSVRaw"
        elif output == "logits":
            select, fmt = "SELECT pos, token, x FROM r WHERE kind = 'tok' ORDER BY pos", "JSONCompactEachRow"
        else:
            raise ValueError(f"output must be 'logits' or 'text', not {output!r}")
        return f"""{self.recursive_cte(prompt, n_new)}{select}
SETTINGS max_recursive_cte_evaluation_depth = {self.n_steps(n_new) + 10}
FORMAT {fmt}
"""


def function_sqls(model: str, cfg, stop: tuple[int, ...], n_new: int, max_tokens: int) -> list[str]:
    """CREATE FUNCTION llm_generate and queryLLM for ``model``. ``n_new``: queryLLM's answer length;
    ``max_tokens``: the most llm_generate makes (bounds the recursion depth)."""
    # parameter names must not appear as identifiers in the body: a SQL function substitutes them
    # everywhere (a parameter called "model" would replace the column in WHERE model = ...)
    m, p, n = "llm_model_", "llm_prompt_", "llm_max_tokens_"
    guard = f"throwIf({m} != {_quote(model)}, 'llm_generate is installed for model ' || {_quote(model)})"
    # the model name llm_tokenize and llm_chat get is the checked one: an argument is evaluated
    # before the function, so a wrong model fails here, with llm_generate's message
    checked = f"if({guard} = 0, {m}, '')"
    tokens = RecursiveSQL(model, cfg, stop).tokens_select(
        f"llm_tokenize({checked}, {p})", f"least(toUInt32({n}), {int(max_tokens)})", max_new=max_tokens
    )
    q = "llm_question_"
    return [
        f"CREATE OR REPLACE FUNCTION llm_generate AS ({m}, {p}, {n}) -> (\n{tokens}\n)",
        f"CREATE OR REPLACE FUNCTION queryLLM AS ({m}, {q}) -> "
        f"llm_detokenize({m}, llm_generate({m}, llm_chat({checked}, {q}), {int(n_new)}))",
    ]


def functions_sql(gguf: str | Path, model: str, n_new: int = 32, max_tokens: int = 256) -> str:
    """The CREATE FUNCTION statements for ``model``, as they appear in sql/schema.sql: the tokenizer
    and chat template (llm_tokenize, llm_detokenize, llm_apply_template, llm_chat), then
    llm_generate and queryLLM."""
    from .tokenizer import TokenizerSQL

    g = GGUFModel(gguf)
    cfg = Config.from_gguf(g)
    sqls = TokenizerSQL(model, g).function_sqls()
    sqls += function_sqls(model, cfg, cfg.stop_tokens(g), n_new, max(n_new, max_tokens))
    return "".join(s + ";\n\n" for s in sqls)
