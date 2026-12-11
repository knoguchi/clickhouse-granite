"""Run contiguous Transformer layer ranges on separate ClickHouse servers."""

from __future__ import annotations

import hashlib
import json
import struct
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from .sql import EMPTY, RecursiveSQL, _quote, rms_norm
from .tokenizer import lit


def load_stage(gguf_path: str | Path, db_path: str | Path, model: str, start: int, end: int) -> None:
    """Load the half-open layer range [start, end) into an offline ClickHouse data directory."""
    from .load import load_gguf, run_clickhouse
    from .reader import Config, GGUFModel

    gguf = GGUFModel(gguf_path)
    config = Config.from_gguf(gguf)
    if not 0 <= start < end <= config.n_layer:
        raise ValueError(f"expected 0 <= start < end <= {config.n_layer}")
    available = {info.layer for info in gguf.tensor_infos()}
    if not set(range(start, end)) <= available:
        raise ValueError("GGUF is missing layers in the requested range")

    with open(gguf_path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    load_gguf(
        gguf_path, db_path, model, layers=range(start, end),
        embeddings=start == 0, output=end == config.n_layer,
    )
    run_clickhouse(
        db_path,
        f"INSERT INTO llm_pipeline_stages VALUES "
        f"({_quote(model)}, {start}, {end}, {config.n_layer}, {config.n_embd}, '{digest}');",
    )


class StageSQL(RecursiveSQL):
    def __init__(self, model: str, start: int, end: int):
        super().__init__(model, layer_limit=str(end))
        self.start = start
        self.end = end

    def forward(self, position: int, tokens: list[int] | None) -> str:
        if tokens is None:
            inputs = "SELECT pos, x FROM pipeline_input"
        else:
            inputs = f"SELECT pos + {position} AS pos, x FROM (\n{self._anchor(tokens, 0)}\n)"
        # Layers are visited once per call. Only the KV from earlier calls must be carried.
        step = self._state_union([self._carry(), self._layer_branch("new_kv")])
        return f"""WITH RECURSIVE
{self.hyper()},
r AS
(
    SELECT * FROM
    (
        SELECT 'x' AS kind, toInt32({self.start}) AS layer, toUInt32(i.pos) AS t, toUInt32(i.pos) AS pos,
               toUInt32(0) AS token, i.x AS x, {EMPTY} AS v, toUInt32(0) AS lim
        FROM ({inputs}) AS i
        UNION ALL
        SELECT 'kv', layer, pos, pos, toUInt32(0), x, v, toUInt32(0) FROM pipeline_kv
    )
    UNION ALL
    {step}
)
SELECT kind, layer, pos, x, v FROM r WHERE kind = 'new_kv' OR (kind = 'x' AND layer = {self.end})
SETTINGS max_recursive_cte_evaluation_depth = {self.end - self.start + 2}"""

    def next_token(self, position: int) -> str:
        return f"""WITH {self.hyper()}
SELECT f.pos, argMax(u.token_id, dotProduct(u.vec, f.h))
FROM (SELECT token_id, vec FROM unembed WHERE model = {self.m}) AS u
CROSS JOIN
(
    SELECT s.pos AS pos, {rms_norm('s.x', 'nw.vec')} AS h
    FROM pipeline_result AS s CROSS JOIN {self.vector_rel('output_norm', '(-1)')} AS nw
    WHERE s.kind = 'x' AND s.pos = {position}
) AS f
GROUP BY f.pos
FORMAT JSONCompactEachRow"""


@dataclass(frozen=True)
class Stage:
    url: str
    start: int
    end: int
    n_layer: int
    hidden_size: int
    checkpoint: str


class Pipeline:
    """A fixed route through the servers in layer order. Each generation gets its own sessions."""

    def __init__(
        self, model: str, urls: list[str], *, user: str = "default", password: str = "", timeout: int = 600,
    ):
        if not urls:
            raise ValueError("provide at least one stage URL")
        if timeout < 1:
            raise ValueError("timeout must be positive")
        self.model = _quote(model)
        self.timeout = timeout
        self.headers = {"X-ClickHouse-User": user, "X-ClickHouse-Key": password}
        stages = []
        end = 0
        for url in urls:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or (
                parts.username is not None or parts.query or parts.fragment
            ):
                raise ValueError("stage URLs must be HTTP(S) endpoints without credentials, query or fragment")
            rows = self._rows(self._query(
                url,
                "SELECT layer_start, layer_end, n_layer, hidden_size, checkpoint FROM llm_pipeline_stages "
                f"WHERE model = {self.model} FORMAT JSONCompactEachRow",
            ))
            if len(rows) != 1:
                raise ValueError(f"{url}: expected one loaded stage for {model}")
            stage = Stage(url, *rows[0])
            if stage.start != end or not end < stage.end <= stage.n_layer:
                raise ValueError(f"{url}: expected a stage starting at layer {end}")
            if stages and (stage.n_layer, stage.hidden_size, stage.checkpoint) != (
                stages[0].n_layer, stages[0].hidden_size, stages[0].checkpoint,
            ):
                raise ValueError(f"{url}: stages must use the same GGUF checkpoint")
            stages.append(stage)
            end = stage.end
        if end != stages[0].n_layer:
            raise ValueError(f"pipeline ends at layer {end}, expected {stages[0].n_layer}")
        self.stages = tuple(stages)

    def _query(
        self, url: str, sql: str, *, session: str | None = None, data: bytes | None = None,
        check_session: bool = True, timeout: int | None = None,
    ) -> bytes:
        parameters = {"wait_end_of_query": "1"}
        if session:
            parameters.update(session_id=session, session_timeout="3600")
            if check_session:
                parameters["session_check"] = "1"
        body = sql.encode("utf-8")
        if data is not None:
            body += b"\n" + data
        request = Request(f"{url}?{urlencode(parameters)}", body, self.headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout if timeout is None else timeout) as response:
                result = response.read()
                if response.headers.get("X-ClickHouse-Exception-Code"):
                    raise RuntimeError(f"{url}: {result.decode('utf-8', errors='replace')}")
                return result
        except HTTPError as error:
            raise RuntimeError(f"{url}: {error.read().decode('utf-8', errors='replace').strip()}") from error
        except OSError as error:
            raise RuntimeError(f"{url}: {error}") from error

    @staticmethod
    def _rows(result: bytes) -> list[list]:
        return [json.loads(row) for row in result.split(b"\n") if row]

    @contextmanager
    def _session(self, stage: Stage, session: str):
        def query(sql: str, data: bytes | None = None) -> bytes:
            return self._query(stage.url, sql, session=session, data=data)

        try:
            self._query(
                stage.url, "CREATE TEMPORARY TABLE pipeline_kv "
                "(layer Int32, pos UInt32, x Array(Float32), v Array(Float32)) ENGINE = Memory",
                session=session, check_session=False,
            )
            query(
                "CREATE TEMPORARY TABLE pipeline_result "
                "(kind String, layer Int32, pos UInt32, x Array(Float32), v Array(Float32)) ENGINE = Memory"
            )
            if stage.start:
                query("CREATE TEMPORARY TABLE pipeline_input (pos UInt32, x Array(Float32)) ENGINE = Memory")
            yield query
        finally:
            for table in ("pipeline_kv", "pipeline_result", "pipeline_input"):
                with suppress(RuntimeError):
                    self._query(
                        stage.url, f"DROP TEMPORARY TABLE IF EXISTS {table}",
                        session=session, timeout=min(self.timeout, 2),
                    )

    @staticmethod
    def _check_hidden(data: bytes, width: int, position: int, count: int) -> None:
        # RowBinary: UInt32 position, unsigned LEB128 array length, little-endian Float32 values.
        length = bytearray()
        remaining = width
        while remaining >= 128:
            length.append((remaining & 127) | 128)
            remaining >>= 7
        length.append(remaining)
        row_size = 4 + len(length) + 4 * width
        if len(data) != count * row_size:
            raise RuntimeError("stage returned an incorrect number or width of hidden states")
        for index in range(count):
            offset = index * row_size
            if struct.unpack_from("<I", data, offset)[0] != position + index or (
                data[offset + 4:offset + 4 + len(length)] != length
            ):
                raise RuntimeError("stage returned an invalid hidden state")

    def generate(self, prompt: list[int], max_tokens: int) -> list[int]:
        if not prompt or any(not 0 <= token < 2**32 for token in prompt):
            raise ValueError("prompt must contain UInt32 token IDs")
        if not 0 <= max_tokens <= 256 or len(prompt) + max_tokens >= 2**32:
            raise ValueError("max_tokens must be in [0, 256] and positions must fit in UInt32")
        if max_tokens == 0:
            return []
        (stop_tokens,), = self._rows(self._query(
            self.stages[0].url, f"SELECT stop FROM models WHERE model = {self.model} FORMAT JSONCompactEachRow",
        ))
        output = []
        session = uuid4().hex
        with ExitStack() as stack:
            queries = [stack.enter_context(self._session(stage, session)) for stage in self.stages]
            sqls = [StageSQL(self.model, stage.start, stage.end) for stage in self.stages]
            position, tokens = 0, prompt
            for _ in range(max_tokens):
                last = position + len(tokens) - 1
                hidden = b""
                for stage, sql, query in zip(self.stages, sqls, queries, strict=True):
                    if stage.start:
                        query("INSERT INTO pipeline_input FORMAT RowBinary", hidden)
                    query(
                        "INSERT INTO pipeline_result\n"
                        + sql.forward(position, None if stage.start else tokens)
                    )
                    query("INSERT INTO pipeline_kv SELECT layer, pos, x, v FROM pipeline_result WHERE kind = 'new_kv'")
                    if stage.end == stage.n_layer:
                        rows = self._rows(query(sql.next_token(last)))
                        if len(rows) != 1 or rows[0][0] != last:
                            raise RuntimeError("last stage did not return the next token")
                        next_token = rows[0][1]
                    else:
                        hidden = query("SELECT pos, x FROM pipeline_result WHERE kind = 'x' ORDER BY pos FORMAT RowBinary")
                        self._check_hidden(hidden, stage.hidden_size, position, len(tokens))
                    query("TRUNCATE TABLE pipeline_result")
                    if stage.start:
                        query("TRUNCATE TABLE pipeline_input")
                if next_token in stop_tokens:
                    break
                output.append(next_token)
                position, tokens = last + 1, [next_token]
        return output

    def ask(self, text: str, max_tokens: int, *, raw_prompt: bool = False) -> str:
        url = self.stages[0].url
        expression = lit(text) if raw_prompt else f"llm_chat({self.model}, {lit(text)})"
        (tokens,), = self._rows(self._query(
            url, f"SELECT llm_tokenize({self.model}, {expression}) FORMAT JSONCompactEachRow",
        ))
        generated = self.generate(tokens, max_tokens)
        (answer,), = self._rows(self._query(
            url, f"SELECT toValidUTF8(llm_detokenize({self.model}, {RecursiveSQL.prompt_sql(generated)})) FORMAT JSONCompactEachRow",
        ))
        return answer
