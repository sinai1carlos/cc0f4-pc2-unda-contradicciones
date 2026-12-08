"""Herramientas de la PC3 y su capa de contratos.

Tres operaciones de solo lectura o cálculo, todas ejecutadas por el controlador:

- buscar_articulos: recuperador C del examen parcial (E5 + FAISS, BM25, RRF, Cross-Encoder).
- leer_articulo: texto, vigencia y remisiones de un artículo (operación auxiliar nueva).
- computar_vencimiento: herramienta de plazos del examen parcial, sin cambios.

Cada llamada devuelve una observación con status ok o error. Las observaciones son
datos: el controlador nunca las interpreta como instrucciones.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import hashlib
import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import pc3_config as cfg
import config as parcial_config  # del examen parcial
import corpus as parcial_corpus
import herramienta_plazos
import recuperacion

TOOL_NAMES = ("buscar_articulos", "leer_articulo", "computar_vencimiento")


class BuscarArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consulta: str = Field(min_length=3, max_length=300)
    top_k: int = Field(default=3, ge=1, le=5)


class LeerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    articulo: str = Field(min_length=1, max_length=30)


class PlazoArgs(BaseModel):
    """El modelo solo decide la naturaleza; fecha, cantidad y unidad vienen de la entrada validada."""
    model_config = ConfigDict(extra="forbid")
    naturaleza: Literal["general", "caducidad"] = "general"


ARG_MODELS = {"buscar_articulos": BuscarArgs, "leer_articulo": LeerArgs, "computar_vencimiento": PlazoArgs}

_ARTICLE_RE = re.compile(r"^(?:cc_art_|art(?:[íi]culo)?\.?\s*)?(\d{1,4})(?:\s*[-_ ]\s*([A-Za-z]))?$", re.I)


def normalize_article_id(value: str) -> str | None:
    """'183', 'cc_art_183', 'art. 183', '1976-A' y '1976_A' -> 'cc_art_183' o 'cc_art_1976_A'."""
    match = _ARTICLE_RE.match(value.strip())
    if not match:
        return None
    number, letter = match.groups()
    return f"cc_art_{int(number)}" + (f"_{letter.upper()}" if letter else "")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class CorpusVersions:
    """Corpus real con versiones de escenario declaradas en data/versiones_corpus.json."""

    def __init__(self):
        articles = json.loads(parcial_config.CORPUS_PATH.read_text(encoding="utf-8"))
        self.base = {a["id"]: a for a in articles}
        self.versions = json.loads(cfg.VERSIONS_PATH.read_text(encoding="utf-8"))
        self.corpus_sha256 = parcial_corpus.sha256_file(parcial_config.CORPUS_PATH)

    def view(self, version: str) -> dict[str, dict[str, Any]]:
        if version not in self.versions:
            raise ValueError(f"versión desconocida: {version}")
        view = {k: v for k, v in self.base.items()}
        for change in self.versions[version]["cambios"]:
            if change.get("presente") is False:
                view.pop(change["id"], None)
            else:
                record = copy.deepcopy(view[change["id"]])
                record.update({k: v for k, v in change.items() if k != "id"})
                if record.get("vigente"):
                    record["nota_vigencia"] = None
                view[change["id"]] = record
        return view


class Retriever:
    """Recuperador C del parcial, construido una sola vez (el índice tarda unos minutos en CPU)."""

    def __init__(self):
        self.passages = parcial_corpus.load_passages()
        start = time.perf_counter()
        self.dense = recuperacion.DenseRetriever(self.passages, real=cfg.RUN_REAL_RETRIEVAL)
        self.bm25 = recuperacion.BM25(self.passages)
        self.reranker = recuperacion.Reranker(real=cfg.RUN_REAL_RERANKER)
        self.build_s = round(time.perf_counter() - start, 1)

    def search(self, query: str, top_k: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
        ranking, timing = recuperacion.run_condition(cfg.RAG_CONDITION, query, self.dense, self.bm25, self.reranker)
        return ranking[:top_k], timing

    def describe(self) -> dict[str, Any]:
        return {"condicion": cfg.RAG_CONDITION, "denso": self.dense.implementation,
                "reranker": self.reranker.implementation, "passages": len(self.passages), "construccion_s": self.build_s}


def _error(kind: str, code: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {"kind": kind, "code": code, "message": message[:240], "retryable": retryable}


class ToolBox:
    """Allowlist de herramientas con contratos y timeout por herramienta.

    `version` fija qué versión del corpus ven leer_articulo y buscar_articulos.
    `fault` es un parámetro del escenario (falla inyectada), no lo ve el modelo.
    """

    def __init__(self, retriever: Retriever, corpus: CorpusVersions):
        self.retriever = retriever
        self.corpus = corpus
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def execute(self, name: str, raw_args: Any, *, version: str, plazo: dict[str, Any] | None,
                fault: str = "ninguna", max_chars: int = cfg.LIMITS.max_observation_chars) -> dict[str, Any]:
        started = time.perf_counter()
        obs: dict[str, Any] = {"tool": name, "arguments": raw_args, "status": "error", "data": None,
                               "error": None, "ids": [], "attempts": 0}

        def done() -> dict[str, Any]:
            obs["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            return obs

        if name not in TOOL_NAMES:
            obs["error"] = _error("protocol", "herramienta_no_permitida", f"{name} no está en la allowlist")
            return done()
        if not isinstance(raw_args, dict):
            obs["error"] = _error("validation", "argumentos_invalidos", "arguments debe ser un objeto")
            return done()
        try:
            args = ARG_MODELS[name].model_validate(raw_args)
        except ValidationError as exc:
            detail = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'raiz'}: {e['msg']}" for e in exc.errors())
            obs["error"] = _error("validation", "argumentos_invalidos", detail)
            return done()

        impl = {"buscar_articulos": self._buscar, "leer_articulo": self._leer,
                "computar_vencimiento": self._plazo}[name]
        future = self._pool.submit(impl, args, version, plazo, fault, max_chars)
        try:
            status, data, error, ids, attempts = future.result(timeout=cfg.TOOL_TIMEOUT_S[name])
        except concurrent.futures.TimeoutError:
            # Timeout cooperativo: la llamada no se cancela, pero su resultado se descarta.
            obs["error"] = _error("timeout", "tiempo_agotado", f"{name} superó {cfg.TOOL_TIMEOUT_S[name]} s", True)
            return done()
        except Exception as exc:  # defecto no previsto de la implementación
            obs["error"] = _error("execution", "error_interno", type(exc).__name__)
            return done()
        obs.update(status=status, data=data, error=error, ids=ids, attempts=attempts)
        return done()

    # Implementaciones -----------------------------------------------------------------

    def _buscar(self, args: BuscarArgs, version, plazo, fault, max_chars):
        view = self.corpus.view(version)
        ranking, timing = self.retriever.search(args.consulta, top_k=args.top_k + 5)
        results = []
        for item in ranking:
            record = view.get(item["passage_id"])
            if record is None or not record["vigente"]:
                continue  # el índice es de la versión actual; se filtra por la versión activa
            results.append({"id": item["passage_id"], "articulo": record["articulo"],
                            "score": round(float(item["score"]), 4),
                            "extracto": record["texto"][:300]})
            if len(results) == args.top_k:
                break
        data = {"resultados": results, "latencia_etapas_ms": {k: round(v, 1) for k, v in timing.items()}}
        return "ok", data, None, [r["id"] for r in results], 1

    def _leer(self, args: LeerArgs, version, plazo, fault, max_chars):
        article_id = normalize_article_id(args.articulo)
        if article_id is None:
            return "error", None, _error("validation", "articulo_mal_formado", f"'{args.articulo}' no es un número de artículo"), [], 1
        view = self.corpus.view(version)
        record = view.get(article_id)
        if record is None:
            return "error", None, _error("domain", "articulo_inexistente", f"{article_id} no existe en la versión {version}"), [], 1
        data = {
            "id": article_id,
            "articulo": record["articulo"],
            "vigente": bool(record["vigente"]),
            "nota_vigencia": record.get("nota_vigencia"),
            "texto": record["texto"][:max_chars],
            "texto_truncado": len(record["texto"]) > max_chars,
            "remisiones": [normalize_article_id(r) for r in record.get("referencias") or [] if normalize_article_id(r)],
            "hash_texto": text_hash(record["texto"]),
            "version_corpus": version,
        }
        return "ok", data, None, [article_id], 1

    def _plazo(self, args: PlazoArgs, version, plazo, fault, max_chars):
        if not plazo:
            return "error", None, _error("domain", "tarea_sin_plazo", "La tarea no trae datos de plazo"), [], 0
        raw = {**plazo, "naturaleza": args.naturaleza}
        result = asyncio.run(herramienta_plazos.ejecutar(herramienta_plazos.TOOL_NAME, raw, fault=fault))
        res = result["result"]
        if res["status"] == "ok":
            data = {**res["data"], "argumentos_completos": raw}
            return "ok", data, None, list(res["data"]["fundamento"]), result["attempts"]
        return "error", None, res["error"], [], result["attempts"]


def observation_for_context(obs: dict[str, Any]) -> str:
    """Resumen de una observación para el prompt. Es dato, nunca instrucción."""
    head = f"[{obs['tool']} {json.dumps(obs['arguments'], ensure_ascii=False)}] "
    if obs["status"] != "ok":
        err = obs["error"] or {}
        return head + f"ERROR {err.get('kind')}: {err.get('code')} ({err.get('message')})"
    data = obs["data"]
    if obs["tool"] == "buscar_articulos":
        if not data["resultados"]:
            return head + "sin resultados"
        lines = [f"{r['id']}: {r['extracto'][:220]}" for r in data["resultados"]]
        return head + " | ".join(lines)
    if obs["tool"] == "leer_articulo":
        state = "VIGENTE" if data["vigente"] else f"NO VIGENTE ({data['nota_vigencia']})"
        refs = ", ".join(data["remisiones"]) or "ninguna"
        return head + f"{data['id']} [{state}] remite a: {refs}. Texto: {data['texto']}"
    return head + (f"vence {data['fecha_vencimiento']} ({data['dia_semana_vencimiento']}); "
                   f"reglas: {'; '.join(data['reglas_aplicadas'])}; fundamento: {', '.join(data['fundamento'])}")
