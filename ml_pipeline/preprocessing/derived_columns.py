import ast
import operator

from sklearn.base import BaseEstimator, TransformerMixin

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _formula_columns(node, columns):
    """Collect the column names of a formula and reject unsupported syntax."""
    if isinstance(node, ast.Name):
        columns.add(node.id)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(
                f"Formula constants must be numbers, got {node.value!r}."
            )
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _BINARY_OPS:
            raise ValueError(
                "Formulas support only +, -, * and / operators."
            )
        _formula_columns(node.left, columns)
        _formula_columns(node.right, columns)
    elif isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY_OPS:
            raise ValueError("Formulas support only unary + and -.")
        _formula_columns(node.operand, columns)
    else:
        raise ValueError(
            f"Unsupported formula element: {type(node).__name__}. "
            "Use column names, numbers and + - * / only."
        )


def _parse_formula(formula):
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula '{formula}': {exc.msg}.") from exc
    columns = set()
    _formula_columns(tree.body, columns)
    return tree.body, columns


def _evaluate(node, X):
    if isinstance(node, ast.Name):
        return X[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _BINARY_OPS[type(node.op)](
            _evaluate(node.left, X), _evaluate(node.right, X)
        )
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand, X))
    raise ValueError(f"Unsupported formula element: {type(node).__name__}.")


class DerivedColumns(BaseEstimator, TransformerMixin):
    """Add derived columns inside the pipeline from simple math formulas.

    Each rule is a dict with a target "column" and a "formula", for example
    {"column": "lat_lon_sum", "formula": "latitude + longitude"}.
    Formulas use column names, numbers and the operators + - * / only.

    The transformer learns nothing from the data. It runs inside each
    cross-validation fold and is stored inside the saved model. Input
    columns must be feature columns; formulas must not use the target.
    """

    def __init__(self, rules=None):
        self.rules = rules

    def fit(self, X, y=None):
        rules = self.rules or []
        parsed = []
        for rule in rules:
            if "column" not in rule or "formula" not in rule:
                raise ValueError(
                    "Each derived_columns rule needs 'column' and 'formula'."
                )
            column = rule["column"]
            formula = rule["formula"]
            if not isinstance(formula, str) or not formula.strip():
                raise ValueError(
                    f"Derived column '{column}' needs a non-empty formula."
                )
            node, used = _parse_formula(formula)
            missing = sorted(c for c in used if c not in X.columns)
            if missing:
                raise ValueError(
                    f"Derived column '{column}' uses column(s) not in the "
                    f"data: {', '.join(missing)}."
                )
            parsed.append((column, node))
        self._parsed_ = parsed
        return self

    def transform(self, X):
        X = X.copy()
        for column, node in self._parsed_:
            X[column] = _evaluate(node, X)
        return X
