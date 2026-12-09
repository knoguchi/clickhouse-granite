"""Text <-> tokens and the chat template as SQL functions, the way llama.cpp does them for byte-level
BPE vocabularies (``tokenizer.ggml.model = gpt2``). Nothing runs outside ClickHouse.

    llm_tokenize(model, text)
      1. split off special tokens (control and user-defined tokens, longest first)
      2. pre-tokenize every other piece into words with the vocabulary's regex
      3. write each word's bytes as byte-level BPE symbols (byte 0x20 -> 'Ġ', ...)
      4. merge the adjacent pair with the lowest merge rank until none is left: a recursive CTE,
         one merge per word per iteration, all words at once
      5. look the symbols up in ``vocab``

    llm_detokenize(model, tokens)
      the tokens' text from ``vocab``, each symbol turned back into its byte

    llm_apply_template(model, messages)   messages: an OpenAI-style JSON list
    llm_chat(model, question)             one user message
      the model's chat template, for system, user and assistant messages

RE2 has no lookahead, so the regex alternatives ``\\s+(?!\\S)|\\s+`` become ``\\s+``, and the
lookahead is applied afterwards: a run of two or more whitespace characters followed by more text
gives its last character to the text after it (llama.cpp does the same by hand,
unicode_regex_split_custom_qwen2/gpt2).
"""

from __future__ import annotations

import re

from .reader import GGUFModel

# llama.cpp's unicode_set_whitespace (unicode-data.cpp)
WHITESPACE = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680"
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "\u2028\u2029\u202f\u205f\u3000"
)
WS = "[" + WHITESPACE + "]"
NOT_WS_L_N = "[^" + WHITESPACE + r"\p{L}\p{N}]"

# The pre-tokenizer of each tokenizer.ggml.pre:
#   digits:  a regex whose matches are split off first, one word each (None: no such step)
#   words:   the main regex, without lookahead
#   newline: whether a whitespace word with \r or \n also takes part in the lookahead
PRE = {
    # Qwen2/Qwen3: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    "qwen2": dict(
        digits=None,
        words=r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        rf"| ?{NOT_WS_L_N}+[\r\n]*|{WS}*[\r\n]+|{WS}+",
        newline=False,
    ),
    # Granite (refact): \p{N} first, then 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
    "refact": dict(
        digits=r"\p{N}",
        words=rf"'s|'t|'re|'ve|'m|'ll|'d| ?\p{{L}}+| ?\p{{N}}+| ?{NOT_WS_L_N}+|{WS}+",
        newline=True,
    ),
}


def byte_symbols() -> list[str]:
    """GPT-2's bytes_to_unicode: the symbol of each byte 0..255."""
    keep = {*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAC + 1), *range(0xAE, 0xFF + 1)}
    out, n = [], 0
    for b in range(256):
        if b in keep:
            out.append(chr(b))
        else:
            out.append(chr(256 + n))
            n += 1
    return out


def lit(s: str) -> str:
    """A ClickHouse string literal of ``s``: printable ASCII as is, every other byte as \\xHH."""
    out = []
    for ch in s:
        if ch in "'\\":
            out.append("\\" + ch)
        elif " " <= ch <= "~":
            out.append(ch)
        else:
            out.extend(f"\\x{b:02X}" for b in ch.encode())
    return "'" + "".join(out) + "'"


def split_keep(text: str, regex: str, n: str) -> str:
    """``text`` cut at every match of the constant ``regex``, the matches kept, as
    Array(Tuple(String, UInt8)): (match, 1), (text between matches, 0); empty pieces dropped.
    ``n`` keeps the lambda parameters apart when splits nest."""
    m, parts, i = f"m{n}_", f"parts{n}_", f"i{n}_"
    return (
        f"arrayMap({m} -> arrayMap({parts} -> arrayFilter(x{n}_ -> x{n}_.1 != '', arrayFlatten(arrayMap({i} -> "
        f"if({i} <= length({m}), [({parts}[{i}], toUInt8(0)), ({m}[{i}], toUInt8(1))], [({parts}[{i}], toUInt8(0))]), "
        f"arrayEnumerate({parts})))), [splitByRegexp({regex}, {text})])[1], [extractAll({text}, {regex})])[1]"
    )


# ---------------------------------------------------------------------- chat templates
# Each renders msgs_, an Array(Tuple(role String, content String)), with the prompt for the
# assistant's answer at the end.


def granite_template(msgs: str) -> str:
    """Granite 3.x: a default system message unless the first message is one."""
    default = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
    turn = "'<|start_of_role|>' || {r} || '<|end_of_role|>' || {c} || '<|end_of_text|> '"
    first_sys = f"(length({msgs}) > 0 AND {msgs}[1].1 = 'system')"
    return (
        f"{turn.format(r=lit('system'), c=f'if({first_sys}, {msgs}[1].2, {lit(default)})')} || "
        f"arrayStringConcat(arrayMap(m_ -> {turn.format(r='m_.1', c='m_.2')}, "
        f"arraySlice({msgs}, if({first_sys}, 2, 1)))) || '<|start_of_role|>assistant<|end_of_role|>'"
    )


def qwen3_template(msgs: str) -> str:
    """Qwen3 with thinking off (enable_thinking=false): an empty <think> block opens the answer.
    An assistant message keeps only the text after its </think>; one after the last user message
    keeps its reasoning too, as the template does."""
    last_user = f"arrayLastIndex(m_ -> m_.1 = 'user', {msgs})"
    answer = "trimLeft(splitByString('</think>', m_.2)[-1], '\\n')"
    reasoning = "trimBoth(splitByString('<think>', splitByString('</think>', m_.2)[1])[-1], '\\n')"
    has_think = "position(m_.2, '</think>') > 0"
    assistant = (
        f"'<|im_start|>assistant\\n' || if(i_ > {last_user} AND (i_ = length({msgs}) OR ({has_think} AND {reasoning} != '')), "
        f"'<think>\\n' || if({has_think}, {reasoning}, '') || '\\n</think>\\n\\n' || {answer}, if({has_think}, {answer}, m_.2)) "
        f"|| '<|im_end|>\\n'"
    )
    other = "'<|im_start|>' || m_.1 || '\\n' || m_.2 || '<|im_end|>\\n'"
    return (
        f"arrayStringConcat(arrayMap((m_, i_) -> if(m_.1 = 'assistant', {assistant}, {other}), "
        f"{msgs}, arrayEnumerate({msgs}))) || '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'"
    )


TEMPLATES = {"granite": granite_template, "qwen3": qwen3_template}


def template_kind(g: GGUFModel) -> str:
    t = g.field_value("tokenizer.chat_template") or ""
    if "<|start_of_role|>" in t:
        return "granite"
    if "<|im_start|>" in t and "enable_thinking" in t:
        return "qwen3"
    raise NotImplementedError("unknown chat template")


class TokenizerSQL:
    def __init__(self, model: str, g: GGUFModel):
        if g.field_value("tokenizer.ggml.model") != "gpt2":
            raise NotImplementedError("only byte-level BPE (tokenizer.ggml.model = gpt2) is supported")
        pre = g.field_value("tokenizer.ggml.pre")
        if pre not in PRE:
            raise NotImplementedError(f"pre-tokenizer {pre!r} is not supported, only {', '.join(PRE)}")
        self.model = model
        self.pre = PRE[pre]
        toks, types = g.tokens(), g.token_types()
        # control (3) and user-defined (4) tokens are matched in the text, longest first as llama.cpp does
        special = sorted({toks[i] for i, t in enumerate(types) if t in (3, 4)}, key=lambda s: (-len(s), s))
        self.special_re = "|".join(re.escape(s) for s in special)
        self.template = TEMPLATES[template_kind(g)]

    def constants(self) -> str:
        """The regexes and the byte table, bound once by name (``WITH ... AS tk_...``)."""
        p = self.pre
        consts = {
            "tk_special": lit(self.special_re),
            "tk_words": lit(p["words"]),
            "tk_long_ws": lit("^" + WS + "{2,}$"),
            "tk_bytes": "[" + ", ".join(lit(s) for s in byte_symbols()) + "]",
        }
        if p["digits"]:
            consts["tk_digits"] = lit(p["digits"])
        return ",\n".join(f"{v} AS {k}" for k, v in consts.items())

    def guard(self, arg: str, value: str) -> str:
        """``value``, or an error when the model argument ``arg`` is not the installed model."""
        m = lit(self.model)
        # not if(throwIf(...) = 0, value, value): that is folded to value, and the check is gone
        return f"[{value}][throwIf({arg} != {m}, 'installed for model ' || {m}) + 1]"

    # ------------------------------------------------------------------ pre-tokenizer
    def _lookahead(self, arr: str) -> str:
        """The \\s+(?!\\S) rule on the words ``arr`` of one piece: a whitespace word of two or more
        characters that is not the last gives its last character to the next word, and the next
        word is split again with that character in front."""
        nl = "" if self.pre["newline"] else " AND NOT match({w}, '[\\r\\n]')"
        ws = lambda w: f"(match({w}, tk_long_ws){nl.format(w=w)})"  # noqa: E731
        last = "substringUTF8(a_[i - 1], lengthUTF8(a_[i - 1]), 1)"
        return (
            f"arrayMap(a_ -> arrayFlatten(arrayMap(i -> "
            f"if(i < length(a_) AND {ws('a_[i]')}, [substringUTF8(a_[i], 1, lengthUTF8(a_[i]) - 1)], "
            f"if(i > 1 AND {ws('a_[i - 1]')}, extractAll({last} || a_[i], tk_words), [a_[i]])), "
            f"arrayEnumerate(a_))), [{arr}])[1]"
        )

    def _words(self, piece: str) -> str:
        """The words of a piece of text without special tokens, as Array(String)."""
        words = lambda s: self._lookahead(f"extractAll({s}, tk_words)")  # noqa: E731
        if not self.pre["digits"]:
            return words(piece)
        # digits are split off first, one word each; the text between them is split on its own
        return (
            f"arrayFlatten(arrayMap(q_ -> if(q_.2 = 1, [q_.1], {words('q_.1')}), "
            f"{split_keep(piece, 'tk_digits', 'd')}))"
        )

    def pieces(self, text: str) -> str:
        """Array(Tuple(String, UInt8)): the words of ``text`` in order, (word, 1) for a special token."""
        return (
            f"arrayFlatten(arrayMap(p_ -> if(p_.2 = 1, [p_], arrayMap(w_ -> (w_, toUInt8(0)), {self._words('p_.1')})), "
            f"{split_keep(text, 'tk_special', 's')}))"
        )

    # ------------------------------------------------------------------ the functions
    def tokenize_select(self, text: str) -> str:
        """A SELECT returning the token ids of ``text`` (an SQL expression) as Array(UInt32)."""
        m = lit(self.model)
        return f"""WITH RECURSIVE
{self.constants()},
tk_words AS
(
    SELECT toUInt32(k) AS w, ws[k] AS word FROM (SELECT {self.pieces(text)} AS ws) ARRAY JOIN arrayEnumerate(ws) AS k
),
-- a special token is one symbol; any other word starts as one symbol per byte
tk_bpe AS
(
    SELECT w, if(word.2 = 1, [word.1], arrayMap(i -> tk_bytes[reinterpretAsUInt8(substring(word.1, i, 1)) + 1], range(1, length(word.1) + 1))) AS syms,
           toUInt8(word.2 = 1 OR length(syms) < 2) AS done
    FROM tk_words
    UNION ALL
    -- merge the pair with the lowest rank (the leftmost of equal ones); a word with none is done
    SELECT w, if(p > 0, arrayConcat(arraySlice(syms0, 1, p - 1), [syms0[p] || syms0[p + 1]], arraySlice(syms0, p + 2)), syms0) AS syms,
           toUInt8(p = 0 OR length(syms) < 2) AS done
    FROM
    (
        SELECT pr.w AS w, any(pr.syms) AS syms0,
               if(max(mg.rank) = 0, 0, argMin(pr.k, (if(mg.rank = 0, 4294967295, mg.rank), pr.k))) AS p
        FROM
        (
            SELECT b.w AS w, b.syms AS syms, k, b.syms[k] AS l, b.syms[k + 1] AS r
            FROM tk_bpe AS b ARRAY JOIN arrayEnumerate(arrayPopBack(b.syms)) AS k
            WHERE b.done = 0
        ) AS pr
        LEFT JOIN (SELECT left, right, rank FROM merges WHERE model = {m}) AS mg ON mg.left = pr.l AND mg.right = pr.r
        GROUP BY pr.w
    )
)
SELECT arrayMap(x -> x.2, arraySort(groupArray(((b.w, s), v.token_id))))
FROM (SELECT w, s, syms[s] AS sym FROM tk_bpe ARRAY JOIN arrayEnumerate(syms) AS s WHERE done = 1) AS b
INNER JOIN (SELECT token_id, text FROM vocab WHERE model = {m}) AS v ON v.text = b.sym"""

    def detokenize_select(self, tokens: str) -> str:
        """A SELECT returning the text of the token ids ``tokens`` (an SQL expression of
        Array(UInt32)): normal tokens are byte-level symbols turned back into bytes, special tokens
        are their text."""
        m = lit(self.model)
        decode = "arrayStringConcat(arrayMap(c -> char(indexOf(tk_bytes, c) - 1), extractAll(v.text, '(?s).')))"
        return f"""WITH {self.constants()}
SELECT arrayStringConcat(arrayMap(x -> x.2, arraySort(groupArray((t.i, if(v.token_type IN (3, 4), v.text, {decode}))))))
FROM (SELECT i, toks_[i] AS id FROM (SELECT {tokens} AS toks_) ARRAY JOIN arrayEnumerate(toks_) AS i) AS t
INNER JOIN (SELECT token_id, text, token_type FROM vocab WHERE model = {m}) AS v ON v.token_id = t.id"""

    def function_sqls(self) -> list[str]:
        """CREATE FUNCTION llm_tokenize, llm_detokenize, llm_apply_template and llm_chat."""
        m, t, k, j, q = "llm_model_", "llm_text_", "llm_tokens_", "llm_messages_", "llm_question_"
        # The messages are bound once, as msgs_: the template reads them many times. When the last
        # message is the assistant's, its text is the start of the answer (as llama-server does):
        # the template of the messages before it, then that text.
        render = lambda msgs: (  # noqa: E731
            f"arrayMap(msgs_ -> if(length(msgs_) > 0 AND msgs_[-1].1 = 'assistant', "
            f"arrayMap(msgs_ -> {self.template('msgs_')}, [arrayPopBack(msgs_)])[1] || msgs_[-1].2, "
            f"{self.template('msgs_')}), [{msgs}])[1]"
        )
        messages = f"JSONExtract({self.guard(m, j)}, 'Array(Tuple(role String, content String))')"
        return [
            f"CREATE OR REPLACE FUNCTION llm_tokenize AS ({m}, {t}) -> (\n{self.tokenize_select(self.guard(m, t))}\n)",
            f"CREATE OR REPLACE FUNCTION llm_detokenize AS ({m}, {k}) -> (\n{self.detokenize_select(self.guard(m, k))}\n)",
            f"CREATE OR REPLACE FUNCTION llm_apply_template AS ({m}, {j}) -> {render(messages)}",
            f"CREATE OR REPLACE FUNCTION llm_chat AS ({m}, {q}) -> {render(f'[tuple({lit('user')}, {self.guard(m, q)})]')}",
        ]
