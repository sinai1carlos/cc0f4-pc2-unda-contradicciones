from dataclasses import replace

import evaluation as ev
import pc3_config as cfg
from agent import ScriptedPolicy
from controller import Controller
from experiments import robustness_cases, _FirstResultPolicy


def _tasks():
    return {t["task_id"]: t for t in ev.read_jsonl(cfg.TASKS_PATH)}


def test_robustness_cases_stop_as_expected(setup):
    for case in robustness_cases():
        run = setup.controller.run(case["task"], _FirstResultPolicy(case["guion"]))
        assert run["stop_reason"] == case["esperado"], case["prueba"]


def test_failed_tool_never_produces_a_date(setup):
    t = _tasks()["T08"]
    policy = ScriptedPolicy([
        {"accion": "computar_vencimiento", "argumentos": {"naturaleza": "general"}},
        {"accion": "responder", "argumentos": {"estado": "RESPONDE", "relacion": "NO_APLICA",
                                               "respuesta": "vence el 2 de noviembre", "citas": []}},
        {"accion": "abstenerse", "argumentos": {"motivo": "el calendario no respondió"}},
    ])
    run = setup.controller.run(t, policy)
    assert run["stop_reason"] == "ABSTAIN"
    assert run["final"]["fecha_vencimiento"] is None
    assert run["trace"][1]["decision_valid"] is False


def test_unseen_citation_is_rejected(setup):
    t = _tasks()["T04"]
    policy = ScriptedPolicy([
        {"accion": "responder", "argumentos": {"estado": "RESPONDE", "relacion": "REGLA_EXCEPCION",
                                               "respuesta": "x", "citas": ["cc_art_1249"]}},
        {"accion": "responder", "argumentos": {"estado": "RESPONDE", "relacion": "REGLA_EXCEPCION",
                                               "respuesta": "x", "citas": ["cc_art_1250"]}},
    ])
    run = setup.controller.run(t, policy)
    assert run["stop_reason"] == "INVALID_OUTPUT"
    assert run["final"] is None


def test_tool_outside_allowlist_is_rejected(setup):
    t = _tasks()["T04"]
    run = setup.controller.run(t, ScriptedPolicy([{"accion": "ejecutar_shell", "argumentos": {"cmd": "ls"}},
                                                  {"accion": "borrar", "argumentos": {}}]))
    assert run["stop_reason"] == "INVALID_OUTPUT"
    assert run["tool_calls"] == 0


def test_date_comes_from_tool_not_from_model(setup):
    t = _tasks()["T01"]
    run = setup.controller.run(t, ScriptedPolicy([
        {"accion": "computar_vencimiento", "argumentos": {"naturaleza": "caducidad"}},
        {"accion": "responder", "argumentos": {"estado": "RESPONDE", "relacion": "REGLA_EXCEPCION",
                                               "respuesta": "vence el 5 de noviembre", "citas": ["cc_art_2007"],
                                               "fecha_vencimiento": "2026-11-05"}},
    ]))
    assert run["final"]["fecha_vencimiento"] == "2026-10-31"


def test_deadline_and_budgets(setup):
    t = _tasks()["T04"]
    quick = Controller(setup.toolbox, replace(cfg.LIMITS, total_deadline_s=0.0))
    assert quick.run(t, ScriptedPolicy([]))["stop_reason"] == "TIMEOUT"
    tight = Controller(setup.toolbox, replace(cfg.LIMITS, max_steps=1))
    run = tight.run(t, ScriptedPolicy([{"accion": "leer_articulo", "argumentos": {"articulo": "1249"}}]))
    assert run["stop_reason"] == "MAX_STEPS"


def test_workflow_halts_on_tool_error(setup):
    from workflow import WorkflowPolicy
    run = setup.controller.run(_tasks()["T10"], WorkflowPolicy(setup.llm))
    assert run["stop_reason"] == "TOOL_ERROR"
    assert run["final"] is None


def test_bad_arguments_are_invalid_output_not_tool_error(setup):
    t = _tasks()["T04"]
    run = setup.controller.run(t, ScriptedPolicy([
        {"accion": "buscar_articulos", "argumentos": {"query": "capitalización"}},
        {"accion": "computar_vencimiento", "argumentos": {"naturaleza": "urgente"}},
    ]))
    assert run["stop_reason"] == "INVALID_OUTPUT"
    assert run["tool_calls"] == 0 and run["tool_errors"] == 0


def test_format_repair_only_changes_form():
    from controller import repair_decision
    d, ch = repair_decision({"accion": "respond", "argumentos": [], "estado": "RESPONDE", "respuesta": "x",
                             "citas": ["cc_art_1"], "motivo": "m"})
    assert d["accion"] == "responder" and d["argumentos"]["citas"] == ["cc_art_1"] and len(ch) >= 3
    d, ch = repair_decision({"accion": "abstenerse", "argumentos": None, "motivo": "sin evidencia"})
    assert d["argumentos"] == {"motivo": "sin evidencia"}
    d, ch = repair_decision({"accion": "borrar_todo", "argumentos": {}})
    assert d["accion"] == "borrar_todo" and ch == []


def test_repaired_alias_is_accepted_by_controller(setup):
    t = _tasks()["T13"]
    run = setup.controller.run(t, ScriptedPolicy([{"accion": "abstain", "argumentos": [], "motivo": "sin evidencia"}]))
    assert run["stop_reason"] == "ABSTAIN" and run["format_repairs"] == 3
    assert run["final"]["respuesta"] == "sin evidencia"
