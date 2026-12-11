"""Numerical Python expressions, interpreted over JSON-like numbers only."""
import ast
import math
import operator

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
          ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCS = {"sum": sum, "min": min, "max": max, "round": round, "abs": abs,
         "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor, "len": len}


def calculate(expression: str):
    if not isinstance(expression, str) or len(expression) > 4000:
        raise ValueError("Ausdruck zu lang oder kein Text")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("python expects one numeric expression, e.g. round((18 + 7) / 4). "
                         "Inline the known values. Omit assignments and print().") from exc
    if sum(1 for _ in ast.walk(tree)) > 500:
        raise ValueError("Zu viele Operationen")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.Name):
            raise ValueError(f"Unknown value {node.id!r}. Look it up if needed, then substitute its numeric value.")
        elif isinstance(node, (ast.List, ast.Tuple)):
            return [scalar(element) for element in node.elts]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            n = scalar(node.operand)
            value = -n if isinstance(node.op, ast.USub) else n
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            a, b = scalar(node.left), scalar(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 100:
                raise ValueError("Exponent außerhalb des Limits")
            value = BINARY[type(node.op)](a, b)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in FUNCS and not node.keywords):
            value = FUNCS[node.func.id](*(visit(a) for a in node.args))
        else:
            raise ValueError("Nur numerische Python-Operationen und freigegebene Funktionen")
        if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
            raise ValueError("Ergebnis außerhalb des Zahlenbereichs")
        return value

    def scalar(node):
        result = visit(node)
        if isinstance(result, list):
            raise ValueError("Hier ist eine einzelne Zahl erforderlich")
        return result

    return {"expression": expression, "value": scalar(tree.body)}
