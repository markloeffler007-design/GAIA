from gaia_agent.__main__ import model_warnings
from gaia_agent.core import models
from webagent import __version__, server, workflow


def test_defaults_and_doctor(monkeypatch):
    for key in ("MODEL", "PLAN_MODEL", "REVIEW_MODEL", "REASONING_MODEL",
                "ANALYZER_MODEL", "RESEARCH_MODEL", "EXTRACTION_MODEL"):
        monkeypatch.delenv(key, raising=False)
    assert models()["planner"] == workflow.model_name("PLAN_MODEL") == "qwen3:4b"
    assert len(model_warnings(models())) == 2
    assert len(model_warnings(models(), think=True)) == 1
    monkeypatch.setenv("MODEL", "qwen3:8b")
    assert len(model_warnings(models())) == 1
    monkeypatch.setenv("REVIEW_MODEL", "other:14b")
    assert models()["verifier"] == workflow.model_name("REVIEW_MODEL") == "other:14b"
    assert model_warnings(models()) == []
    assert server.RESEARCH_UA.startswith(f"GAIAWebagent/{__version__} ")
