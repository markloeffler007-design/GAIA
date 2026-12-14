"""Recognize flat, axis-aligned chess diagrams using python-chess piece artwork."""
import base64
from io import BytesIO
from functools import lru_cache

import chess
import chess.svg
import numpy as np
from PIL import Image, UnidentifiedImageError
from resvg_py import svg_to_bytes


def bounds(a):
    # Seven equally spaced internal transitions, independent of outer labels.
    edges = np.abs(np.diff(a, axis=1)).mean(axis=0)
    n = len(edges) + 1
    best = None
    for width in range(round(n * .65), n + 1):
        starts = np.arange(n - width + 1)
        ix = starts[:, None] + np.rint(np.arange(1, 8) * width / 8).astype(int) - 1
        scores = np.sort(edges[ix], axis=1)[:, :6].mean(axis=1)
        i = int(scores.argmax())
        candidate = (scores[i], width, i)
        if best is None or candidate > best:
            best = candidate
    score, width, i = best
    if score < 9:
        raise ValueError("Kein regelmäßiges Schachraster")
    return i, i + width


def shape(a):
    # Ignore coordinates in corners and normalize margins around each piece.
    a = a.copy()
    bg = np.median(np.concatenate([a[:4].ravel(), a[-4:].ravel(),
                                   a[:, :4].ravel(), a[:, -4:].ravel()]))
    a[:2] = a[-2:] = bg
    a[:, :2] = a[:, -2:] = bg
    for edge in (a[:12], a[-12:]):
        edge[:, :10] = edge[:, -10:] = bg
    mask = np.abs(a - bg) > 26
    y, x = np.where(mask)
    if len(x) < 85:
        return None
    crop = a[y.min():y.max()+1, x.min():x.max()+1]
    return np.asarray(Image.fromarray(crop).resize((40, 40)), dtype=np.float32)


@lru_cache(maxsize=1)
def templates():
    result = []
    for token in "KQRBNPkqrbnp":
        svg = chess.svg.piece(chess.Piece.from_symbol(token), size=64)
        img = Image.open(BytesIO(svg_to_bytes(svg_string=str(svg), skip_system_fonts=True))).convert("RGBA")
        for bg in (120, 185, 240):
            tile = Image.new("RGB", img.size, (bg,) * 3)
            tile.paste(img, mask=img.getchannel("A"))
            result.append((token, shape(np.asarray(tile.convert("L"), dtype=np.float32))))
    return result


def read_grid(encoded, flipped=False):
    try:
        im = Image.open(BytesIO(base64.b64decode(encoded, validate=True)))
    except (UnidentifiedImageError, ValueError) as exc:
        raise ValueError("Ungültiges Brettbild") from exc
    if min(im.size) < 160 or max(im.size) > 4096:
        raise ValueError("Ungeeignete Brettgröße")
    im.thumbnail((800, 800))
    im = im.convert("L")
    a = np.asarray(im, dtype=np.float32)
    left, right = bounds(a)
    top, bottom = bounds(a.T)
    if abs((right-left)/(bottom-top)-1) > .04:
        raise ValueError("Brett nicht quadratisch")
    region = im.crop((left, top, right, bottom))
    detailed = region.resize((768, 768))
    grid = region.resize((512, 512))
    board = chess.Board.empty()
    uncertain = {}
    outlines = {}
    for row in range(8):
        for col in range(8):
            square = chess.square(col, 7-row)
            if flipped:
                square = 63-square
            tile = grid.crop((64*col, 64*row, 64*col+64, 64*row+64))
            feature = shape(np.asarray(tile, dtype=np.float32))
            if feature is None:
                continue
            errors = {}
            for token, ref in templates():
                error = float(np.abs(feature-ref).mean())
                errors[token] = min(error, errors.get(token, 256))
            first, second = sorted(errors, key=errors.get)[:2]
            if errors[first] > 28 or errors[second]-errors[first] < 4:
                piece = silhouette(detailed.crop((96*col, 96*row, 96*col+96, 96*row+96)))
                if piece is not None:
                    outlines[square] = piece
                buf = BytesIO()
                tile.resize((256, 256)).save(buf, "PNG")
                uncertain[chess.square_name(square)] = base64.b64encode(buf.getvalue()).decode()
            else:
                board.set_piece_at(square, chess.Piece.from_symbol(first))
    if not board.piece_map() and len(outlines) >= 2:
        for square, piece in outlines.items():
            board.set_piece_at(square, piece)
            del uncertain[chess.square_name(square)]
    return board, uncertain


def silhouette(tile):
    """Classify flat, outlined pieces from height and horizontal spans."""
    a = np.asarray(tile, dtype=float)
    mask = abs(a - np.median(a[:6])) > 32
    mask[:30, :20] = False
    mask[-30:, 75:] = False
    mask[:2] = mask[-2:] = False
    mask[:, :2] = mask[:, -2:] = False
    y, x = np.where(mask)
    if len(x) < 240:
        return None
    h, w = np.ptp(y)+1, np.ptp(x)+1
    if not (60 <= h <= 84 and 45 <= w <= 81):
        return None
    mid = a[42:70, 38:58].mean()
    if 110 < mid < 175:
        return None
    crest = np.where(mask[y.min()+5:y.min()+14])[1]
    if not len(crest):
        return None
    crown = np.ptp(crest)+1
    if h <= 68 and w <= 55 and crown < 33:
        symbol = "p"
    elif 67 <= h <= 74 and 49 <= w <= 60 and crown >= 39:
        symbol = "r"
    elif h >= 74 and w >= 69 and crown <= 30:
        symbol = "k"
    elif h >= 74 and w >= 69 and crown >= 36:
        symbol = "q"
    elif h >= 74 and w <= 58 and crown <= 25:
        symbol = "b"
    elif h >= 74 and 59 <= w <= 68 and crown <= 40:
        symbol = "n"
    else:
        return None
    return chess.Piece.from_symbol(symbol.upper() if mid > 175 else symbol)
