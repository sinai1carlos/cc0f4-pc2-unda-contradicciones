import pc3_config as cfg
from memory import MemoryManager


def _scenario(sid, session, version, question, arts):
    return {"scenario_id": sid, "sesion": session, "version_corpus": version,
            "entrada": {"pregunta": question, "articulos": arts, "plazo": None}}


def _run(version, citas, respuesta, stop="SUCCESS"):
    return {"final": {"estado": "RESPONDE", "relacion": "NO_APLICA", "respuesta": respuesta, "citas": citas,
                      "fecha_vencimiento": None, "memorias_usadas": []},
            "stop_reason": stop, "version_corpus": version, "trace": [], "observed_ids": citas, "plazo_result": None}


def test_semantic_fact_is_invalidated_when_source_is_derogated(setup, tmp_path):
    mm = MemoryManager("M3", setup.encoder, setup.corpus, tmp_path)
    q = "¿Responde por el daño la persona incapaz que actuó sin discernimiento?"
    s1 = _scenario("S3-I1", "A", "escenario_pre_dleg1384", q, ["1976"])
    mm.start_session("A")
    mm.record(s1, _run("escenario_pre_dleg1384", ["cc_art_1976"], "No responde; responde su representante legal."))
    block, recs = mm.context_for(s1["entrada"], "escenario_pre_dleg1384")
    assert recs[0]["inyectado"] and "SM-1" in block
    mm.start_session("B")
    block, recs = mm.context_for(s1["entrada"], "v2_actual")
    assert block == ""
    assert recs[0]["valido"] is False and "no está vigente" in recs[0]["motivo_invalidacion"]
    assert any(e["evento"] == "hecho_invalidado" for e in mm.events)


def test_episodic_memory_keeps_obsolete_episode_with_its_version(setup, tmp_path):
    mm = MemoryManager("M2", setup.encoder, setup.corpus, tmp_path)
    q = "¿Responde por el daño la persona incapaz que actuó sin discernimiento?"
    s1 = _scenario("S3-I1", "A", "escenario_pre_dleg1384", q, ["1976"])
    mm.start_session("A")
    mm.record(s1, _run("escenario_pre_dleg1384", ["cc_art_1976"], "No responde; responde su representante legal."))
    mm.start_session("B")
    block, recs = mm.context_for(s1["entrada"], "v2_actual")
    assert "escenario_pre_dleg1384" in block and recs[0]["inyectado"]


def test_working_memory_resets_between_sessions(setup, tmp_path):
    mm = MemoryManager("M1", setup.encoder, setup.corpus, tmp_path)
    s = _scenario("S1-I1", "A", "v2_actual", "¿Qué dispone el artículo 2007?", ["2007"])
    mm.start_session("A")
    mm.record(s, _run("v2_actual", ["cc_art_2007"], "La caducidad vence aunque el día sea inhábil."))
    assert "WM-1" in mm.context_for(s["entrada"], "v2_actual")[0]
    mm.start_session("B")
    assert mm.context_for(s["entrada"], "v2_actual")[0] == ""


def test_update_and_delete(setup, tmp_path):
    mm = MemoryManager("M3", setup.encoder, setup.corpus, tmp_path)
    s = _scenario("S1-I1", "A", "v2_actual", "¿Qué dispone el artículo 2007?", ["2007"])
    mm.start_session("A")
    mm.record(s, _run("v2_actual", ["cc_art_2007"], "primera versión"))
    mm.record(s, _run("v2_actual", ["cc_art_2007"], "segunda versión"))
    facts = mm._read(mm.semantic_path)
    assert facts[0]["estado"] == "reemplazado" and facts[0]["reemplazado_por"] == "SM-2"
    assert mm.delete("SM-2") and len(mm._read(mm.semantic_path)) == 1


def test_m0_has_no_memory(setup, tmp_path):
    mm = MemoryManager("M0", setup.encoder, setup.corpus, tmp_path)
    s = _scenario("S1-I1", "A", "v2_actual", "¿Qué dispone el artículo 2007?", ["2007"])
    mm.record(s, _run("v2_actual", ["cc_art_2007"], "x"))
    assert mm.context_for(s["entrada"], "v2_actual") == ("", [])
