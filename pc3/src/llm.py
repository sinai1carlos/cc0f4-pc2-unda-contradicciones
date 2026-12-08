"""Generador de la PC3: el mismo Qwen2.5-0.5B-Instruct del parcial, greedy.

Sin modelo real (CC0F4_RUN_REAL_LLM=0) se usa OfflineLLM, una política de reglas que
solo sirve para probar el software de punta a punta. Sus salidas no son de un LLM
y no se reportan como resultados.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import pc3_config as cfg


class LocalLLM:
    def __init__(self, model_id: str = cfg.GENERATOR_MODEL_ID):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
        self.model.eval()
        self.real = True

    def _render(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        return len(self.tokenizer(self._render(messages))["input_ids"])

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> dict[str, Any]:
        inputs = self.tokenizer(self._render(messages), return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        start = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tokenizer.eos_token_id)
        generated = out[0][prompt_tokens:]
        return {"text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "prompt_tokens": prompt_tokens, "output_tokens": int(generated.shape[0]),
                "latency_ms": round((time.perf_counter() - start) * 1000, 1)}


class OfflineLLM:
    """Reglas fijas para validar el software. NO es un LLM."""

    model_id = "sin modelo (validación del software)"
    real = False

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        return sum(len(m["content"]) for m in messages) // 4

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int) -> dict[str, Any]:
        user = messages[-1]["content"]
        observed = sorted(set(re.findall(r"cc_art_\d+(?:_[A-Z])?", user.split("OBSERVACIONES", 1)[-1])))
        if "RESPUESTA FINAL" in user:  # prompt de respuesta del workflow
            text = json.dumps({"estado": "RESPONDE" if observed else "ABSTIENE", "relacion": "NO_APLICA",
                               "respuesta": "respuesta de prueba", "citas": observed[:2]}, ensure_ascii=False)
        elif "leer_articulo" in user and "ARTÍCULOS INDICADOS: ninguno" not in user and "[leer_articulo" not in user:
            arts = re.search(r"ARTÍCULOS INDICADOS: (.*)", user).group(1).split(",")[0].strip()
            text = json.dumps({"accion": "leer_articulo", "argumentos": {"articulo": arts}, "motivo": "regla"})
        elif "[buscar_articulos" not in user and "[leer_articulo" not in user:
            question = re.search(r"TAREA: (.*)", user).group(1)
            text = json.dumps({"accion": "buscar_articulos", "argumentos": {"consulta": question[:200], "top_k": 3}, "motivo": "regla"}, ensure_ascii=False)
        elif "DATOS DE PLAZO: sí" in user and "[computar_vencimiento" not in user:
            text = json.dumps({"accion": "computar_vencimiento", "argumentos": {"naturaleza": "general"}, "motivo": "regla"})
        else:
            text = json.dumps({"accion": "responder", "argumentos": {"estado": "RESPONDE", "relacion": "NO_APLICA",
                               "respuesta": "respuesta de prueba", "citas": observed[:2], "memorias_usadas": []},
                               "motivo": "regla"}, ensure_ascii=False)
        prompt_tokens = self.count_tokens(messages)
        return {"text": text, "prompt_tokens": prompt_tokens, "output_tokens": len(text) // 4, "latency_ms": 0.0}


def load_llm():
    return LocalLLM() if cfg.RUN_REAL_LLM else OfflineLLM()


def extract_json_object(text: str) -> dict[str, Any]:
    """Primer objeto JSON balanceado del texto. Lanza ValueError si no hay uno válido."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        start = text.find("{", start + 1)
    raise ValueError("la salida no contiene un objeto JSON válido")
