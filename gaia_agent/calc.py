"""Numerical Python expressions, interpreted over JSON-like numbers only."""
import ast
import math
import operator
import re

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
          ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCS = {"sum": sum, "min": min, "max": max, "round": round, "abs": abs,
         "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor, "len": len}
MAX_EXPRESSION_LENGTH = 4000
MAX_EXPRESSION_NODES = 500
OPERATOR_WORDS = {"mal": "*", "times": "*", "plus": "+", "minus": "-",
                  "geteilt durch": "/", "divided by": "/"}
WORD_OPERATOR = re.compile(r"\b(?:geteilt\s+durch|divided\s+by|mal|times|plus|minus)\b", re.I)
OPERATOR_SYMBOLS = str.maketrans("×÷−:", "*/-/")


def simple_expression_tree(expression):
    if not isinstance(expression, str) or len(expression) > MAX_EXPRESSION_LENGTH:
        return None
    expression = expression.strip()
    if not re.fullmatch(r"[0-9()+*/ \t-]+", expression):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError):
        return None
    return tree if sum(1 for _ in ast.walk(tree)) <= MAX_EXPRESSION_NODES else None


def normalize_simple_expression(text):
    """Translate operator words in a self-contained expression with numeric operands."""
    expression = WORD_OPERATOR.sub(lambda m: OPERATOR_WORDS[" ".join(m[0].lower().split())], text)
    expression = expression.strip().translate(OPERATOR_SYMBOLS)
    return expression if simple_expression_tree(expression) is not None else None


def same_simple_expression(expected, candidate):
    # Whitespace and redundant parentheses can differ without changing the operations.
    left = simple_expression_tree(expected)
    right = simple_expression_tree(candidate)
    return left is not None and right is not None and ast.dump(left) == ast.dump(right)


def calculate(expression: str):
    if not isinstance(expression, str) or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Ausdruck zu lang oder kein Text")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("python expects one numeric expression, e.g. round((18 + 7) / 4). "
                         "Inline the known values. Omit assignments and print().") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_EXPRESSION_NODES:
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
