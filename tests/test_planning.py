from gaia_agent.core import tool_choices


def test_catalog_boundaries():
    base = ["web_search", "open_source", "calculate"]
    assert tool_choices("update defense meaning unresolved") == base
    assert tool_choices("dates days mean equations") == base + [
        "date_difference", "statistics", "symbolic_math"]
    assert tool_choices("adjacent chess age date distance miles mean solve in 2014") == base + [
        "wiki_revision", "table_find", "board_fen", "chess_best_move"]
    assert tool_choices("number of Violet") == base + ["table_find"]
    assert tool_choices("number of pages") == base


def test_private_catalog(monkeypatch):
    monkeypatch.delenv("GAIA_FILE_WEB", raising=False)
    assert tool_choices("adjacent youtube in 2014", "test.pdf") == ["calculate", "pdf_find"]
    assert tool_choices("reverse chess", decoded=True) == ["calculate"]
