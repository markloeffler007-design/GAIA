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


@pytest.mark.parametrize("piece,code", list(zip(
    ["king", "queen", "rook", "bishop", "knight", "pawn"], "kqrbnp"
)))
def test_symbol(piece, code):
    assert sp.Tile(piece=piece, color="white").symbol == code.upper()
    assert sp.Tile(piece=piece, color="black").symbol == code
    assert sp.Tile(piece=piece, color="unknown").symbol == "?"


@pytest.mark.asyncio
async def test_uncertain_squares(monkeypatch):
    from webagent import board as grid

    monkeypatch.setattr(grid, "read_grid", lambda *_: (
        chess.Board.empty(), {"h8": "black", "f6": "white", "g6": "queen"}
    ))

    async def identify(*args, images):
        return sp.Tile(piece="queen" if images == ["queen"] else "king",
                       color="black" if images == ["black"] else "white")

    monkeypatch.setattr(sp, "generate", identify)
    trace = []
    assert await sp.grid_position("image", "model", trace, "w") == "7k/8/5KQ1/8/8/8/8/8"


@pytest.mark.asyncio
async def test_auto_orientation(monkeypatch):
    monkeypatch.delenv("GAIA_BOARD_BOTTOM", raising=False)
    trace = []
    position = await sp.grid_position(render(chess.Board(), False, chess.BLACK), "local", trace, "w")
    assert trace[0]["flipped"]
    assert position == chess.Board().board_fen()
