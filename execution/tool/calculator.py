"""ast 기반 계산기. eval 을 쓰지 않고 허용한 노드만 계산한다."""
import ast
import math
import operator

MAX_EXPONENT = 1000  # 이보다 큰 지수·factorial 인자는 거부

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FUNCTIONS = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan",
                 "asin", "acos", "atan", "floor", "ceil", "fabs", "factorial")
}
_FUNCTIONS.update(abs=abs, round=round, min=min, max=max)


def _eval(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        args = [_eval(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > MAX_EXPONENT:
            raise ValueError("factorial argument too large")
        return _FUNCTIONS[node.func.id](*args)
    raise ValueError(f"not allowed: {ast.dump(node)[:60]}")


def calculate(expression):
    tree = ast.parse(expression.strip(), mode="eval")
    return _eval(tree.body)
