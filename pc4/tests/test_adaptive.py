from pathlib import Path

import evaluation as ev
from adaptive import COMPACT_MARK, AdaptivePolicy, compact_observations
from workflow import WorkflowPolicy

DATA = Path(__file__).resolve().parents[1] / "data"


def _tasks():
    rows = ev.read_jsonl(DATA / "tasks_dev.jsonl") + ev.read_jsonl(DATA / "tasks_test.jsonl")
    return {t["task_id"]: t for t in rows}


def _reads(run):
    return [t["arguments"]["articulo"] for t in run["trace"] if t["selected_tool"] == "leer_articulo"]


def _tools(run):
    return [t["selected_tool"] for t in run["trace"] if t["selected_tool"] not in ("responder", "abstenerse")]


def test_follows_pending_remission(setup):
    run = setup.controller.run(_tasks()["T06"], AdaptivePolicy(setup.llm, setup.corpus))
    assert _reads(run) == ["349", "cc_art_333"]
    assert "cc_art_333" in run["observed_ids"]


def test_multiple_remissions_within_budget(setup):
    run = setup.controller.run(_tasks()["P04"], AdaptivePolicy(setup.llm, setup.corpus))
    assert _reads(run) == ["45", "cc_art_44", "cc_art_659_E"]
    assert run["tool_calls"] == 4 and run["tool_errors"] == 0


def test_same_as_a_without_remissions(setup):
    for tid in ("T04", "P10", "P07"):
        a = setup.controller.run(_tasks()[tid], WorkflowPolicy(setup.llm))
        b = setup.controller.run(_tasks()[tid], AdaptivePolicy(setup.llm, setup.corpus))
        assert _tools(a) == _tools(b), tid


def test_respects_tool_budget(setup):
    run = setup.controller.run(_tasks()["P05"], AdaptivePolicy(setup.llm, setup.corpus))
    assert run["tool_calls"] <= 4
    assert "cc_art_1428" in _reads(run)


def test_tool_error_still_halts(setup):
    run = setup.controller.run(_tasks()["P08"], AdaptivePolicy(setup.llm, setup.corpus))
    assert run["stop_reason"] == "TOOL_ERROR"
    assert run["final"] is None


def test_compaction_only_hides_read_extracts():
    obs = [{"tool": "buscar_articulos", "status": "ok",
            "data": {"resultados": [{"id": "cc_art_1", "extracto": "a"}, {"id": "cc_art_2", "extracto": "b"}]}}]
    out = compact_observations(obs, ["cc_art_1"])
    assert [r["extracto"] for r in out[0]["data"]["resultados"]] == [COMPACT_MARK, "b"]
    assert obs[0]["data"]["resultados"][0]["extracto"] == "a"
