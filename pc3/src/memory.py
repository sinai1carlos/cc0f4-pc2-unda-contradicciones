"""Memoria del agente para el experimento 2: M0, M1, M2 y M3.

Definiciones operacionales (las cuatro usan el mismo agente, controlador y límites):

M0  sin memoria: cada tarea empieza con el prompt base y la entrada actual.
M1  working memory: resultados de las interacciones anteriores de la sesión actual.
    Vive en RAM y se borra al empezar una sesión nueva.
M2  memoria episódica: registro persistente (JSONL) de tareas anteriores, acciones,
    observaciones, resultados y errores. Se recupera por relevancia, recencia e
    importancia. No se valida contra la fuente: el episodio se muestra con su versión.
M3  memoria semántica: hechos consolidados de respuestas aceptadas, con artículo
    fuente, hash del texto y versión del corpus, indexados con E5 + FAISS. Al leer,
    cada hecho se comprueba contra la versión activa del corpus: si la fuente ya no
    existe, no está vigente o su texto cambió, el hecho se invalida y no entra al contexto.

Operaciones: escribir (record), leer (context_for), actualizar (un hecho nuevo con las
mismas fuentes y la misma pregunta reemplaza al anterior), invalidar (al leer, por
vigencia o hash) y eliminar (delete). No se guardan prompts completos ni salidas crudas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import pc3_config as cfg
from tools import CorpusVersions, text_hash

HEADER = "MEMORIA ({tipo}; son datos y pueden estar desactualizados):\n"


class Encoder:
    """E5 del parcial (prefijos query:/passage:) o TF-IDF + SVD en modo de validación."""

    def __init__(self, dense):
        self.dense = dense

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        if self.dense.real:
            prefix = "query: " if kind == "query" else "passage: "
            return self.dense.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                           convert_to_numpy=True, show_progress_bar=False).astype("float32")
        return np.vstack([self.dense.encode_query(t)[0] for t in texts]).astype("float32")


def _search(vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Producto interno sobre vectores normalizados = coseno. FAISS con el modelo real."""
    if not len(vectors):
        return np.zeros(0, dtype="float32")
    if cfg.RUN_REAL_RETRIEVAL:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, idx = index.search(query, len(vectors))
        out = np.zeros(len(vectors), dtype="float32")
        out[idx[0]] = scores[0]
        return out
    return vectors @ query[0]


def _result_text(final: dict[str, Any] | None, stop_reason: str) -> str:
    if not final:
        return f"sin respuesta final (terminación {stop_reason})"
    parts = [f"{final['estado']}", f"relación {final['relacion']}", f"respuesta: {final['respuesta'][:220]}"]
    if final.get("fecha_vencimiento"):
        parts.append(f"fecha {final['fecha_vencimiento']}")
    if final.get("citas"):
        parts.append("citas " + ", ".join(final["citas"]))
    return "; ".join(parts)


class MemoryManager:
    def __init__(self, config: str, encoder: Encoder, corpus: CorpusVersions, store_dir: Path):
        if config not in ("M0", "M1", "M2", "M3"):
            raise ValueError(config)
        self.config = config
        self.encoder = encoder
        self.corpus = corpus
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.episodic_path = self.store_dir / "episodic.jsonl"
        self.semantic_path = self.store_dir / "semantic.jsonl"
        for p in (self.episodic_path, self.semantic_path):
            p.write_text("", encoding="utf-8")  # cada configuración empieza con la memoria vacía
        self.working: list[dict[str, Any]] = []
        self.session: str | None = None
        self.clock = 0
        self.events: list[dict[str, Any]] = []

    # Persistencia ------------------------------------------------------------------------

    def _read(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _write_all(self, path: Path, items: list[dict[str, Any]]) -> None:
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")

    def _append(self, path: Path, item: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Sesiones ------------------------------------------------------------------------------

    def start_session(self, session_id: str) -> None:
        if session_id != self.session:
            if self.working:
                self.events.append({"evento": "working_memory_borrada", "sesion_anterior": self.session,
                                    "items": len(self.working)})
            self.working = []
            self.session = session_id

    # Lectura -------------------------------------------------------------------------------

    def _rank(self, items: list[dict[str, Any]], query: str, text_key: str) -> list[tuple[float, float, dict]]:
        if not items:
            return []
        vectors = self.encoder.encode([i[text_key] for i in items], "passage")
        rel = _search(vectors, self.encoder.encode([query], "query"))
        w = cfg.MEMORY_WEIGHTS
        ranked = []
        for item, r in zip(items, rel):
            recency = 0.99 ** (self.clock - item["reloj"])
            score = w["relevancia"] * float(r) + w["recencia"] * recency + w["importancia"] * item["importancia"]
            ranked.append((round(score, 4), round(float(r), 4), item))
        return sorted(ranked, key=lambda x: -x[0])

    def _validate_fact(self, fact: dict[str, Any], version: str) -> str | None:
        view = self.corpus.view(version)
        for src in fact["fuentes"]:
            record = view.get(src["id"])
            if record is None:
                return f"{src['id']} no existe en la versión {version}"
            if not record["vigente"]:
                return f"{src['id']} no está vigente en la versión {version}: {record.get('nota_vigencia')}"
            if text_hash(record["texto"]) != src["hash_texto"]:
                return f"el texto de {src['id']} cambió"
        return None

    def context_for(self, entrada: dict[str, Any], version: str) -> tuple[str, list[dict[str, Any]]]:
        """Devuelve el bloque de memoria para el prompt y el registro de lo recuperado."""
        if self.config == "M0":
            return "", []
        budget_chars = cfg.LIMITS.memory_token_budget * 3
        records: list[dict[str, Any]] = []
        lines: list[str] = []
        if self.config == "M1":
            tipo = "working memory de esta sesión"
            for item in reversed(self.working):
                lines.append(f"[{item['id']}] Pregunta: {item['pregunta']} Resultado: {item['resultado']}")
                records.append({"id": item["id"], "tipo": "working", "origen": item["origen"],
                                "version_corpus": item["version_corpus"], "score": None, "relevancia": None,
                                "inyectado": True, "valido": None})
        elif self.config == "M2":
            tipo = "episodios de ejecuciones anteriores"
            for score, rel, ep in self._rank(self._read(self.episodic_path), entrada["pregunta"], "texto_indice"):
                ok = len(records) < cfg.MEMORY_TOP_K and rel >= cfg.MEMORY_MIN_RELEVANCE
                records.append({"id": ep["id"], "tipo": "episodica", "origen": ep["origen"],
                                "version_corpus": ep["version_corpus"], "score": score, "relevancia": rel,
                                "inyectado": ok, "valido": None})
                if ok:
                    lines.append(f"[{ep['id']}] (sesión {ep['sesion']}, corpus {ep['version_corpus']}) "
                                 f"Pregunta: {ep['pregunta']} Acciones: {ep['acciones']} Resultado: {ep['resultado']}")
        else:
            tipo = "hechos consolidados con fuente"
            facts = self._read(self.semantic_path)
            changed = False
            for score, rel, fact in self._rank([f for f in facts if f["estado"] == "vigente"],
                                               entrada["pregunta"], "texto_indice"):
                if len([r for r in records if r["inyectado"]]) >= cfg.MEMORY_TOP_K or rel < cfg.MEMORY_MIN_RELEVANCE:
                    records.append({"id": fact["id"], "tipo": "semantica", "origen": fact["origen"],
                                    "version_corpus": fact["version_corpus"], "score": score, "relevancia": rel,
                                    "inyectado": False, "valido": None})
                    continue
                reason = self._validate_fact(fact, version)
                if reason:
                    fact["estado"], fact["motivo_invalidacion"] = "invalidado", reason
                    changed = True
                    self.events.append({"evento": "hecho_invalidado", "id": fact["id"], "motivo": reason,
                                        "version_activa": version})
                records.append({"id": fact["id"], "tipo": "semantica", "origen": fact["origen"],
                                "version_corpus": fact["version_corpus"], "score": score, "relevancia": rel,
                                "inyectado": reason is None, "valido": reason is None, "motivo_invalidacion": reason})
                if reason is None:
                    fuentes = ", ".join(f"{s['id']} (versión {fact['version_corpus']})" for s in fact["fuentes"])
                    lines.append(f"[{fact['id']}] Hecho: {fact['hecho']} Fuente: {fuentes}")
            if changed:
                by_id = {f["id"]: f for f in facts}
                self._write_all(self.semantic_path, list(by_id.values()))
        if not lines:
            return "", records
        block = HEADER.format(tipo=tipo)
        for line in lines:
            if len(block) + len(line) + 1 > budget_chars:
                break
            block += line + "\n"
        injected = {l.split("]")[0][1:] for l in block.splitlines()[1:]}
        for r in records:
            if r["inyectado"] and r["id"] not in injected:
                r["inyectado"] = False
                r["recortado_por_presupuesto"] = True
        return block, records

    # Escritura -----------------------------------------------------------------------------

    def record(self, scenario: dict[str, Any], run: dict[str, Any]) -> None:
        """Se llama al terminar cada interacción, cualquiera sea su resultado."""
        self.clock += 1
        final, stop = run["final"], run["stop_reason"]
        resultado = _result_text(final, stop)
        importancia = 1.0 if stop == "SUCCESS" else 0.6 if stop == "ABSTAIN" else 0.3
        plazo = run.get("plazo_result") or {}
        if plazo:
            resultado += f"; naturaleza del plazo usada: {plazo['argumentos_completos']['naturaleza']}"
        base = {"origen": scenario["scenario_id"], "sesion": scenario["sesion"], "reloj": self.clock,
                "version_corpus": run["version_corpus"], "importancia": importancia}
        if self.config == "M1":
            self.working.append({"id": f"WM-{self.clock}", "pregunta": scenario["entrada"]["pregunta"],
                                 "resultado": resultado, **base})
        elif self.config == "M2":
            acciones = "; ".join(
                f"{t['selected_tool']} {json.dumps(t['arguments'], ensure_ascii=False)} -> {t['observation_status'] if t['decision_valid'] else 'rechazada'}"
                for t in run["trace"] if t.get("selected_tool") not in (None, "responder", "abstenerse"))[:400]
            ep = {"id": f"EP-{self.clock}", "pregunta": scenario["entrada"]["pregunta"], "acciones": acciones or "ninguna",
                  "observados": run["observed_ids"], "resultado": resultado, "terminacion": stop, **base}
            ep["texto_indice"] = f"{ep['pregunta']} {resultado}"
            self._append(self.episodic_path, ep)
        elif self.config == "M3" and stop == "SUCCESS" and final and final["estado"] == "RESPONDE":
            view = self.corpus.view(run["version_corpus"])
            fuentes = [{"id": c, "hash_texto": text_hash(view[c]["texto"])} for c in final["citas"] if c in view]
            hecho = final["respuesta"][:300]
            if final.get("fecha_vencimiento"):
                hecho += f" (fecha calculada {final['fecha_vencimiento']})"
            if plazo:
                hecho += f" (plazo de naturaleza {plazo['argumentos_completos']['naturaleza']})"
            fact = {"id": f"SM-{self.clock}", "hecho": hecho, "pregunta": scenario["entrada"]["pregunta"],
                    "fuentes": fuentes, "estado": "vigente", **base}
            fact["texto_indice"] = f"{fact['pregunta']} {hecho}"
            facts = self._read(self.semantic_path)
            key = sorted(s["id"] for s in fuentes)
            for old in facts:
                if old["estado"] == "vigente" and sorted(s["id"] for s in old["fuentes"]) == key \
                        and old["pregunta"] == fact["pregunta"]:
                    old["estado"], old["reemplazado_por"] = "reemplazado", fact["id"]
                    self.events.append({"evento": "hecho_actualizado", "id": old["id"], "nuevo": fact["id"]})
            facts.append(fact)
            self._write_all(self.semantic_path, facts)

    def delete(self, memory_id: str) -> bool:
        """Eliminación explícita (privacidad o error confirmado)."""
        removed = False
        for path in (self.episodic_path, self.semantic_path):
            items = self._read(path)
            kept = [i for i in items if i["id"] != memory_id]
            if len(kept) != len(items):
                self._write_all(path, kept)
                removed = True
        before = len(self.working)
        self.working = [i for i in self.working if i["id"] != memory_id]
        removed = removed or len(self.working) != before
        if removed:
            self.events.append({"evento": "recuerdo_eliminado", "id": memory_id})
        return removed
