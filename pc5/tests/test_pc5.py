import json
from pathlib import Path

import evaluation as ev
from neurosimbolico import infer
from workflow import WorkflowPolicy

DATA = Path(__file__).resolve().parents[1] / "data"
REGLAS = json.loads((DATA / "reglas.json").read_text(encoding="utf-8"))["reglas"]


def test_exception_defeats_rule():
    r = infer(REGLAS, ["caducidad", "imposible_reclamar_ante_tribunal_peruano"], "se_suspende")
    assert r["conclusion"] == "se_suspende" and r["derrotadas"] == ["R2005"]


def test_rule_holds_when_exception_does_not_apply():
    r = infer(REGLAS, ["abogado", "bien_objeto_de_juicio_en_que_intervino", "compraventa"], "prohibido_adquirir")
    assert r["conclusion"] == "prohibido_adquirir" and r["derrotadas"] == []


def test_no_rule_no_conclusion():
    assert infer(REGLAS, ["compraventa"], "prohibido_adquirir")["conclusion"] is None


def test_perturbations_only_change_the_view(setup):
    pert = json.loads((DATA / "perturbaciones.json").read_text(encoding="utf-8"))
    setup.corpus.versions.update(pert)
    assert "cc_art_220" not in setup.corpus.view("pc5_sin_220")
    assert "cc_art_220" in setup.corpus.view("v2_actual")
    assert setup.corpus.view("pc5_1373_no_vigente")["cc_art_1373"]["vigente"] is False
    assert setup.corpus.base["cc_art_1373"]["vigente"] is True


def test_missing_article_stops_without_answer(setup):
    setup.corpus.versions.update(json.loads((DATA / "perturbaciones.json").read_text(encoding="utf-8")))
    caso = {c["task_id"]: c for c in ev.read_jsonl(DATA / "casos.jsonl")}["V1"]
    run = setup.controller.run(caso, WorkflowPolicy(setup.llm), version=caso["version_corpus"])
    assert run["stop_reason"] == "TOOL_ERROR" and run["final"] is None


def test_expected_declared_for_every_case():
    casos = {c["task_id"] for c in ev.read_jsonl(DATA / "casos.jsonl")}
    esperados = {e["task_id"] for e in ev.read_jsonl(DATA / "esperados.jsonl")}
    assert casos == esperados and len(casos) == 12
