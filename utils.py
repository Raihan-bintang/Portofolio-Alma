
from __future__ import annotations

from fractions import Fraction as F

import numpy as np



def to_F(x) -> F:
    if isinstance(x, F):
        return x
    return F(str(float(x))).limit_denominator(100000)


def fmat(M):
    return [[to_F(v) for v in row] for row in M]


def fvec(v):
    return [to_F(a) for a in v]


def zeros(m, n):
    return [[F(0)] * n for _ in range(m)]


def eye(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def transpose(M):
    return [list(r) for r in zip(*M)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def matvec(A, x):
    return [sum(a * b for a, b in zip(row, x)) for row in A]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def fl(x) -> str:
    """Pecahan -> string LaTeX."""
    x = to_F(x)
    if x.denominator == 1:
        return str(x.numerator)
    s = "-" if x < 0 else ""
    return rf"{s}\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def fs(x) -> str:
    """Pecahan -> string biasa ('3/2')."""
    x = to_F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def fnum(x, d=4) -> str:
   
    if isinstance(x, (complex, np.complexfloating)):
        re, im = float(np.real(x)), float(np.imag(x))
        if abs(im) < 1e-10:
            return fnum(re, d)
        if abs(re) < 1e-10:
            return f"{fnum(im, d)}i"
        sign = "+" if im >= 0 else "-"
        return f"{fnum(re, d)} {sign} {fnum(abs(im), d)}i"
    v = float(x)
    if abs(v) < 0.5 * 10 ** (-d):
        return "0"
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return s


def mat_latex(M, aug=None) -> str:
    """Matriks pecahan -> LaTeX. aug = jumlah kolom koefisien (garis tegak sebelum kolom b)."""
    cols = len(M[0])
    spec = "c" * cols if aug is None else "c" * aug + "|" + "c" * (cols - aug)
    body = r" \\ ".join(" & ".join(fl(v) for v in row) for row in M)
    return rf"{{\def\arraystretch{{1.6}}\left[\begin{{array}}{{{spec}}} {body} \end{{array}}\right]}}"


def vec_latex(v) -> str:
    body = r" \\ ".join(fl(a) for a in v)
    return rf"{{\def\arraystretch{{1.5}}\begin{{bmatrix}} {body} \end{{bmatrix}}}}"


def vec_latex_d(v, d=4) -> str:
    """Vektor -> LaTeX dengan angka desimal (untuk pecahan yang terlalu rapat)."""
    body = r" \\ ".join(fnum(a, d) for a in v)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def np_latex(M, d=3) -> str:
    M = np.atleast_2d(np.asarray(M))
    body = r" \\ ".join(" & ".join(fnum(v, d) for v in row) for row in M)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def np_vec_latex(v, d=3) -> str:
    return np_latex(np.asarray(v).reshape(-1, 1), d)


def coef_tex(f: F) -> str:
    f = to_F(f)
    if f == 1:
        return ""
    if f.denominator == 1:
        return str(f.numerator)
    return rf"\tfrac{{{f.numerator}}}{{{f.denominator}}}"




def gauss_jordan(M, ncoef=None):
    """Reduksi baris ke bentuk eselon baris tereduksi (RREF).

    M      : matriks (boleh augmented)
    ncoef  : jumlah kolom koefisien (kolom lain dianggap sisi kanan)
    return : (R, pivot_cols, steps)  steps = [(keterangan_latex, matriks)]
    """
    M = fmat(M)
    m, ntot = len(M), len(M[0])
    n = ncoef if ncoef is not None else ntot
    steps = [("Matriks awal", [r[:] for r in M])]
    r = 0
    pivots = []
    for c in range(n):
        if r >= m:
            break
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            steps.append((rf"R_{{{r+1}}} \leftrightarrow R_{{{p+1}}}", [x[:] for x in M]))
        pv = M[r][c]
        if pv != 1:
            M[r] = [v / pv for v in M[r]]
            steps.append((rf"R_{{{r+1}}} \leftarrow {fl(1/pv)}\,R_{{{r+1}}}", [x[:] for x in M]))
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
                sign = "-" if f > 0 else "+"
                af = abs(f)
                steps.append(
                    (rf"R_{{{i+1}}} \leftarrow R_{{{i+1}}} {sign} {coef_tex(af)}\,R_{{{r+1}}}", [x[:] for x in M])
                )
        pivots.append(c)
        r += 1
    return M, pivots, steps


def rank_of(A):
    _, piv, _ = gauss_jordan(A)
    return len(piv)


def nullspace(A):
    """Basis ruang null (Fraction) dari A."""
    A = fmat(A)
    n = len(A[0])
    R, piv, _ = gauss_jordan(A)
    free = [j for j in range(n) if j not in piv]
    basis = []
    for j in free:
        v = [F(0)] * n
        v[j] = F(1)
        for k, pc in enumerate(piv):
            v[pc] = -R[k][j]
        basis.append(v)
    return basis, piv, R


def analyze_system(A, b):
    """Analisis lengkap SPL Ax = b."""
    A = fmat(A)
    b = fvec(b)
    m, n = len(A), len(A[0])
    aug = [A[i] + [b[i]] for i in range(m)]
    R, piv, steps = gauss_jordan(aug, ncoef=n)
    rankA = len(piv)
    inconsistent = any(R[i][n] != 0 for i in range(rankA, m))
    rank_aug = rankA + (1 if inconsistent else 0)
    xp = None
    if not inconsistent:
        xp = [F(0)] * n
        for k, pc in enumerate(piv):
            xp[pc] = R[k][n]
    null_basis, _, _ = nullspace(A)
    return dict(
        A=A, b=b, m=m, n=n, R=R, pivots=piv, steps=steps, rankA=rankA,
        rank_aug=rank_aug, consistent=not inconsistent, xp=xp,
        null_basis=null_basis, nullity=n - rankA,
        unique=(not inconsistent) and rankA == n,
    )





def column_space_basis(A):
    A = fmat(A)
    _, piv, _ = gauss_jordan(A)
    return [[A[i][j] for i in range(len(A))] for j in piv], piv


def row_space_basis(A):
    A = fmat(A)
    R, piv, _ = gauss_jordan(A)
    return [R[k][:] for k in range(len(piv))]


def dependency_relations(A):
    """Relasi k1*c1 + ... + kn*cn = 0 (basis ruang null)."""
    basis, _, _ = nullspace(A)
    return basis




def gram_schmidt(vecs):
    """Gram-Schmidt tanpa normalisasi (eksak). Return (ortogonal, log)."""
    vecs = [fvec(v) for v in vecs]
    out, log = [], []
    for idx, u in enumerate(vecs, start=1):
        v = u[:]
        coefs = []
        for j, w in enumerate(out, start=1):
            c = dot(u, w) / dot(w, w)
            coefs.append((j, c))
            v = [a - c * b for a, b in zip(v, w)]
        out.append(v)
        log.append(dict(idx=idx, u=u, coefs=coefs, v=v))
    return out, log


def project_onto(u, ortho_basis):
    u = fvec(u)
    p = [F(0)] * len(u)
    for w in ortho_basis:
        c = dot(u, w) / dot(w, w)
        p = [a + c * b for a, b in zip(p, w)]
    return p





def min_norm_solution(A, b):
   
    A = fmat(A)
    b = fvec(b)
    m = len(A)
    if rank_of(A) == m:
        AAt = matmul(A, transpose(A))
        aug = [AAt[i] + [b[i]] for i in range(m)]
        R, piv, steps = gauss_jordan(aug, ncoef=m)
        y = [R[i][m] for i in range(m)]
        x = matvec(transpose(A), y)
        return dict(x=x, y=y, AAt=AAt, exact=True, steps=steps)
    xn = np.linalg.pinv(np.array(A, dtype=float)) @ np.array(b, dtype=float)
    return dict(x=[to_F(v) for v in xn], y=None, AAt=None, exact=False, steps=[])





def least_squares(A, b):
    A = fmat(A)
    b = fvec(b)
    n = len(A[0])
    At = transpose(A)
    AtA = matmul(At, A)
    Atb = matvec(At, b)
    aug = [AtA[i] + [Atb[i]] for i in range(n)]
    R, piv, steps = gauss_jordan(aug, ncoef=n)
    unique = len(piv) == n
    if unique:
        x = [R[i][n] for i in range(n)]
    else:
        xn = np.linalg.pinv(np.array(A, dtype=float)) @ np.array(b, dtype=float)
        x = [to_F(v) for v in xn]
    Ax = matvec(A, x)
    e = [bi - ai for bi, ai in zip(b, Ax)]
    Ate = matvec(At, e)
    return dict(AtA=AtA, Atb=Atb, steps=steps, x=x, Ax=Ax, e=e, Ate=Ate,
                unique=unique, norm=float(np.sqrt(float(dot(e, e)))), norm2=dot(e, e))



def lu_doolittle(A):
   
    A = fmat(A)
    m, n = len(A), len(A[0])
    U = [r[:] for r in A]
    L = eye(m)
    ops = []
    zero_pivots = []
    for k in range(min(m, n)):
        if U[k][k] == 0:
            zero_pivots.append(k)
            below = [i for i in range(k + 1, m) if U[i][k] != 0]
            if below:
                return dict(ok=False, fail_at=k, L=L, U=U, ops=ops, zero_pivots=zero_pivots)
            continue
        for i in range(k + 1, m):
            if U[i][k] != 0:
                l = U[i][k] / U[k][k]
                L[i][k] = l
                U[i] = [a - l * b for a, b in zip(U[i], U[k])]
                ops.append((i, k, l))
    return dict(ok=True, L=L, U=U, ops=ops, zero_pivots=zero_pivots, fail_at=None)




def charpoly(A):
   
    A = fmat(A)
    n = len(A)
    I = eye(n)
    M = zeros(n, n)
    coeffs = [F(1)]
    c = F(1)
    for k in range(1, n + 1):
        AM = matmul(A, M)
        M = [[AM[i][j] + (c if i == j else 0) for j in range(n)] for i in range(n)]
        AMk = matmul(A, M)
        c = -sum(AMk[i][i] for i in range(n)) / k
        coeffs.append(c)
    return coeffs


def poly_eval(coeffs, x):
    r = F(0)
    for c in coeffs:
        r = r * x + c
    return r


def poly_latex(coeffs, var=r"\lambda") -> str:
    n = len(coeffs) - 1
    parts = []
    for i, c in enumerate(coeffs):
        p = n - i
        if c == 0:
            continue
        mag = abs(c)
        if p == 0:
            term = fl(mag)
        else:
            cf = "" if mag == 1 else (fl(mag) if mag.denominator == 1 else rf"\tfrac{{{mag.numerator}}}{{{mag.denominator}}}")
            vv = var if p == 1 else rf"{var}^{{{p}}}"
            term = f"{cf}{vv}"
        sign = "-" if c < 0 else "+"
        parts.append((sign, term))
    s = ""
    for i, (sign, term) in enumerate(parts):
        if i == 0:
            s += ("-" if sign == "-" else "") + term
        else:
            s += f" {sign} {term}"
    return s


def eigen_numeric(A):
    A = np.array(A, dtype=float)
    w, V = np.linalg.eig(A)
    order = np.lexsort((np.imag(w), np.real(w)))
    w, V = w[order], V[:, order]
    Vn = V.copy().astype(complex)
    for j in range(Vn.shape[1]):
        k = int(np.argmax(np.abs(Vn[:, j])))
        Vn[:, j] = Vn[:, j] / Vn[k, j]
    if np.allclose(np.imag(Vn), 0, atol=1e-10):
        Vn = np.real(Vn)
    return w, Vn


def rational_roots(coeffs, roots):
  
    out = []
    for r in roots:
        if abs(np.imag(r)) > 1e-9:
            continue
        fr = F(float(np.real(r))).limit_denominator(100)
        if poly_eval(coeffs, fr) == 0:
            out.append(fr)
    return out





def sparse_storage(m, n, nnz):
    return dict(
        dense=m * n,
        coo=3 * nnz,
        csr=2 * nnz + (m + 1),
        csc=2 * nnz + (n + 1),
    )