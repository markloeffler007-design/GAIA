import base64

import chess
import chess.svg
import pytest
from resvg_py import svg_to_bytes
from webagent.board import read_grid
from webagent import specialists as sp


def render(board, coordinates=False, orientation=chess.WHITE, size=512):
    svg = chess.svg.board(board, size=size, coordinates=coordinates, orientation=orientation)
    return base64.b64encode(svg_to_bytes(svg_string=str(svg), skip_system_fonts=True)).decode()


def test_start():
    board = chess.Board()
    detected, uncertain = read_grid(render(board))
    assert not uncertain
    assert detected.board_fen() == board.board_fen()


@pytest.mark.parametrize("flipped", [False, True])
def test_labels(flipped):
    board = chess.Board()
    detected, uncertain = read_grid(render(board, True, not flipped, 400), flipped)
    assert len(uncertain) < 8
    for square in chess.SQUARES:
        if chess.square_name(square) not in uncertain:
            assert detected.piece_at(square) == board.piece_at(square)


@pytest.mark.asyncio
async def test_mate_grid(monkeypatch):
    board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    trace = []
    monkeypatch.delenv("GAIA_BOARD_BOTTOM", raising=False)
    assert await sp.chess_move("white to move", [render(board)], "local", trace) == "Qg7#"
    assert trace[-1]["mode"] == "grid"
