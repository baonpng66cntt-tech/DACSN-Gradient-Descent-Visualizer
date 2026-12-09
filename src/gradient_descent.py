"""Lõi thuật toán: đọc hàm do người dùng nhập, chạy GD thường và GD + Momentum.

Cần: pip install sympy numpy
"""
import math
import re
from dataclasses import dataclass

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application, convert_xor)

X = sp.Symbol('x', real=True)

# Hàm mẫu: (nhãn hiển thị, biểu thức nhập, x min, x max)
SAMPLES = [
    ('x² + 5·sin(x)', 'x^2 + 5sin(x)', -6.0, 6.0),
    ('x⁴ − 3x² + x', 'x^4 - 3x^2 + x', -2.5, 2.5),
    ('x² + 10·cos(x)', 'x^2 + 10cos(x)', -6.0, 6.0),
    ('0.1x⁴ − 1.5x² + 2·sin(2x)', '0.1x^4 - 1.5x^2 + 2sin(2x)', -5.0, 5.0),
    ('x²', 'x^2', -6.0, 6.0),
    ('−0.2x² + 3·sin(x)  (tự lật dấu)', '-0.2x^2 + 3sin(x)', -8.0, 8.0),
]


class FunctionError(ValueError):
    """Lỗi khi đọc biểu thức hàm số (thông báo đã viết sẵn bằng tiếng Việt)."""


# ---------------------------------------------------------------- Đọc biểu thức
_NAMES = {
    'x': X, 'pi': sp.pi, 'e': sp.E,
    'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
    'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
    'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
    'exp': sp.exp, 'log': sp.log, 'ln': sp.log, 'sqrt': sp.sqrt,
    'abs': sp.Abs,
}
_BY_LENGTH = sorted(_NAMES, key=len, reverse=True)
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_GLOBALS = {}
exec('from sympy import *', _GLOBALS)

_UNICODE = {
    '−': '-', '–': '-', '—': '-', '·': '*', '×': '*', '⋅': '*', '÷': '/',
    '²': '^2', '³': '^3', '⁴': '^4', 'π': 'pi', '√': 'sqrt', ',': '.',
}
_ALLOWED_CHARS = re.compile(r'^[0-9A-Za-z_+\-*/^().\s]+$')


def _split_identifier(name):
    """'sinx' -> 'sin x', 'xsin' -> 'x sin'. Trả None nếu không tách được."""
    parts, i = [], 0
    while i < len(name):
        for w in _BY_LENGTH:
            if name.startswith(w, i):
                parts.append(w)
                i += len(w)
                break
        else:
            return None
    return ' '.join(parts)


def _normalize(text):
    for k, v in _UNICODE.items():
        text = text.replace(k, v)
    if '|' in text:
        if text.count('|') % 2:
            raise FunctionError('Dấu | phải đi theo cặp, ví dụ |x| hoặc abs(x).')
        out, opened = [], False
        for ch in text:
            if ch == '|':
                out.append(')' if opened else 'abs(')
                opened = not opened
            else:
                out.append(ch)
        text = ''.join(out)
    if not _ALLOWED_CHARS.match(text):
        raise FunctionError('Có ký tự không hợp lệ. Chỉ dùng số, x, + − * / ^ ( ) và các hàm sin, cos, exp...')

    def fix(m):
        word = m.group(0)
        if word in _NAMES:
            return word
        split = _split_identifier(word)
        if split is None:
            raise FunctionError(f'Không hiểu "{word}". Biến duy nhất là x; hàm hỗ trợ: '
                                'sin, cos, tan, exp, ln, sqrt, abs.')
        return split

    return re.sub(r'[A-Za-z_][A-Za-z_0-9]*', fix, text)


def _vectorize(fn):
    def g(x):
        arr = np.asarray(x, dtype=float)
        with np.errstate(all='ignore'):
            out = np.asarray(fn(arr), dtype=float) + np.zeros_like(arr)
        return float(out) if out.ndim == 0 else out
    return g


def _pretty(e):
    s = sp.sstr(e).replace('**', '^').replace('*', '·')
    s = re.sub(r'\^2(?!\d)', '²', s)
    s = re.sub(r'\^3(?!\d)', '³', s)
    s = re.sub(r'\^4(?!\d)', '⁴', s)
    s = re.sub(r'\bpi\b', 'π', s)
    return s.replace('Abs(', 'abs(').replace('log(', 'ln(')


def _goes_to_minus_inf(f):
    """True nếu f(x) -> -inf khi x -> +inf và x -> -inf (hàm 'úp').

    Kiểm tra bằng số (thử x rất xa), không dùng SymPy nên gần như tức thì.
    """
    try:
        with np.errstate(all='ignore'):
            a, b, c, d = (float(f(np.float64(v))) for v in (1e4, -1e4, 1e8, -1e8))
    except Exception:
        return False
    return (not any(math.isnan(v) for v in (a, b, c, d))
            and a < -1 and b < -1 and c <= a - 1 and d <= b - 1)


@dataclass
class Func:
    expr: object
    pretty: str          # f(x) sau khi (có thể) lật dấu, dạng dễ đọc
    dpretty: str         # f'(x)
    flipped: bool        # True nếu đã đổi f -> -f
    f: object            # f(x), nhận số hoặc mảng numpy
    df: object           # f'(x)


def parse_function(text):
    """Đọc chuỗi người dùng nhập thành Func. Ném FunctionError nếu sai."""
    text = (text or '').strip()
    if not text:
        raise FunctionError('Hãy nhập hàm số theo x.')
    cleaned = _normalize(text)
    try:
        expr = parse_expr(cleaned, local_dict=dict(_NAMES), global_dict=dict(_GLOBALS),
                          transformations=_TRANSFORMS)
    except Exception:
        raise FunctionError('Biểu thức chưa hợp lệ, kiểm tra lại dấu ngoặc và toán tử.')
    if not isinstance(expr, sp.Expr):
        raise FunctionError('Biểu thức chưa hợp lệ.')
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I):
        raise FunctionError('Hàm chứa giá trị vô hạn hoặc số phức.')
    if X not in expr.free_symbols:
        raise FunctionError('Hàm phải chứa biến x.')
    if expr.free_symbols - {X}:
        raise FunctionError('Chỉ được dùng một biến là x.')

    try:
        f = _vectorize(sp.lambdify(X, expr, 'numpy'))
        flipped = _goes_to_minus_inf(f)
        if flipped:
            expr = -expr
            f = _vectorize(sp.lambdify(X, expr, 'numpy'))
        d = sp.diff(expr, X)
        df = _vectorize(sp.lambdify(X, d, 'numpy'))
    except Exception:
        raise FunctionError('Không tính được đạo hàm của hàm này.')
    return Func(expr, _pretty(expr), _pretty(d), flipped, f, df)


# ---------------------------------------------------------------- Thuật toán
@dataclass
class Run:
    name: str
    xs: list
    it: int
    status: str          # 'converged' | 'max_iter' | 'diverged'


def _descend(func, name, eta, beta, x0, max_iter, xmin, xmax, tol):
    """v <- beta*v + eta*grad(x); x <- x - v.  beta = 0 chính là GD thường.

    Dừng khi |grad| < tol và |v| < tol (chấm thật sự đứng yên).
    Nếu x ra khỏi [xmin, xmax] hoặc không còn là số: dừng, trạng thái 'diverged'.
    """
    xs = [float(x0)]
    v = 0.0
    status = 'max_iter'
    for _ in range(max_iter):
        g = func.df(xs[-1])
        if not math.isfinite(g):
            status = 'diverged'
            break
        v = beta * v + eta * g
        x_new = xs[-1] - v
        if not math.isfinite(x_new):
            status = 'diverged'
            break
        if x_new < xmin or x_new > xmax:
            xs.append(min(max(x_new, xmin), xmax))     # dừng tại biên miền
            status = 'diverged'
            break
        xs.append(x_new)
        g_new = func.df(x_new)
        if abs(g_new) < tol and abs(v) < tol:
            status = 'converged'
            break
    return Run(name, xs, len(xs) - 1, status)


def myGD1(func, eta, x0, max_iter=200, xmin=-6.0, xmax=6.0, tol=1e-3):
    """Gradient Descent thường."""
    return _descend(func, 'GD thường', eta, 0.0, x0, max_iter, xmin, xmax, tol)


def myGD_momentum(func, eta, beta, x0, max_iter=200, xmin=-6.0, xmax=6.0, tol=1e-3):
    """Gradient Descent + Momentum (heavy ball)."""
    return _descend(func, 'Momentum', eta, beta, x0, max_iter, xmin, xmax, tol)
