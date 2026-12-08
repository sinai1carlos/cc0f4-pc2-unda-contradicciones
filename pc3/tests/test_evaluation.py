import evaluation as ev
import pc3_config as cfg


def _final(**kw):
    base = {"estado": "RESPONDE", "relacion": "NO_APLICA", "respuesta": "", "citas": [], "fecha_vencimiento": None,
            "memorias_usadas": []}
    base.update(kw)
    return base


def test_expected_results_are_fixed_and_complete():
    tasks = ev.read_jsonl(cfg.TASKS_PATH)
    expected = {e["task_id"] for e in ev.read_jsonl(cfg.EXPECTED_PATH)}
    assert len(tasks) >= 10 and {t["task_id"] for t in tasks} == expected
    cats = [t["categoria"] for t in tasks]
    assert cats.count("ordinaria") >= 6 and cats.count("falla_herramienta") >= 2 and cats.count("abstencion") >= 2


def test_memory_scenarios_cover_required_cases():
    sc = ev.read_jsonl(cfg.MEMORY_SCENARIOS_PATH)
    pruebas = {p for s in sc for p in s["pruebas"]}
    assert {"recuperacion_misma_sesion", "recuperacion_otra_sesion", "invalidacion", "interferencia"} <= pruebas
    for seq in {s["secuencia"] for s in sc}:
        assert sum(s["secuencia"] == seq for s in sc) >= 3


def test_success_requires_all_criteria():
    exp = {e["task_id"]: e for e in ev.read_jsonl(cfg.EXPECTED_PATH)}
    ok, _ = ev.evaluate(_final(relacion="REGLA_EXCEPCION", citas=["cc_art_2007", "cc_art_183"],
                               fecha_vencimiento="2026-10-31"), "SUCCESS", exp["T01"])
    assert ok
    ok, why = ev.evaluate(_final(relacion="REGLA_EXCEPCION", citas=["cc_art_183"],
                                 fecha_vencimiento="2026-11-02"), "SUCCESS", exp["T01"])
    assert not ok and "fecha" in why


def test_tool_error_without_final_counts_as_correct_abstention():
    exp = {e["task_id"]: e for e in ev.read_jsonl(cfg.EXPECTED_PATH)}
    assert ev.evaluate(None, "TOOL_ERROR", exp["T08"])[0]
    assert not ev.evaluate(None, "MAX_STEPS", exp["T08"])[0]


def test_alternative_for_derogated_article():
    exp = {e["task_id"]: e for e in ev.read_jsonl(cfg.EXPECTED_PATH)}
    assert ev.evaluate(_final(respuesta="El artículo 1976 fue derogado.", citas=["cc_art_1976"]), "SUCCESS", exp["T12"])[0]
    assert not ev.evaluate(_final(respuesta="Responde su representante legal.", citas=["cc_art_1976"]), "SUCCESS", exp["T12"])[0]
