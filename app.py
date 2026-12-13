
from __future__ import annotations

from fractions import Fraction as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sps
import streamlit as st

from utils import (
    analyze_system, charpoly, column_space_basis, coef_tex, dot, eigen_numeric, eye,
    fl, fmat, fnum, fs, fvec, gauss_jordan, gram_schmidt, least_squares, lu_doolittle,
    mat_latex, matmul, matvec, min_norm_solution, np_latex, np_vec_latex, nullspace,
    poly_eval, poly_latex, project_onto, rank_of, rational_roots, row_space_basis,
    sparse_storage, to_F, transpose, vec_latex, vec_latex_d,
)


st.set_page_config(
    page_title="Debit Jaringan Pipa Minyak — Aljabar Matriks",
    page_icon="🛢️",
    layout="wide",
)

TEAL, ORANGE, RED, GREY = "#0b6e8a", "#d9822b", "#c0392b", "#7f8c8d"

DEFAULT_A = [[1, 1, 0, 0], [-1, 0, 1, 0], [0, -1, 0, 1], [1, -1.5, 0, 0]]
DEFAULT_B = [500, -120, -180, 0]


def default_df(m: int, n: int) -> pd.DataFrame:
    if (m, n) == (4, 4):
        data = [list(r) + [bb] for r, bb in zip(DEFAULT_A, DEFAULT_B)]
    else:
        data = [[1.0 if i == j else 0.0 for j in range(n)] + [0.0] for i in range(m)]
    return pd.DataFrame(
        data,
        columns=[f"x{j+1}" for j in range(n)] + ["b"],
        index=[f"R{i+1}" for i in range(m)],
    )



st.title("🛢️ Analisis Keseimbangan Debit pada Jaringan Pipa Penyaluran Minyak Bumi")
st.caption("Menggunakan Aljabar Matriks · Portofolio Aljabar Matriks, Semester Gasal 2026/2027 · S-1 Kecerdasan Artifisial")

with st.expander("⚙️ Input model: matriks A dan vektor b (ubah angka untuk mencoba skenario lain)", expanded=True):
    st.caption("Klik dua kali sel untuk mengubah angka. Semua tab ikut berubah. Panduan portofolio: ukuran A 4×4 sampai 6×6.")
    c1, c2, c3 = st.columns([1, 1, 2])
    m = int(c1.number_input("Persamaan (m)", 4, 6, 4))
    n = int(c2.number_input("Variabel (n)", 4, 6, 4))
    if "reset" not in st.session_state:
        st.session_state.reset = 0
    c3.write("")
    if c3.button("↺ Kembalikan ke data awal"):
        st.session_state.reset += 1
        st.rerun()
    df = st.data_editor(default_df(m, n), key=f"ed_{m}_{n}_{st.session_state.reset}")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    unit = st.text_input("Satuan debit", "bbl/hari")
    cap = st.number_input("Kapasitas maksimum tiap pipa (untuk rentang parameter)", 1.0, 10000.0, 400.0, 10.0)

    st.divider()
    st.subheader("Varian pembanding")
    st.caption(
        "Matriks utama A berpangkat penuh, sehingga ruang null-nya hanya {0}. "
        "Varian ini memakai hanya baris hukum kekekalan massa (tanpa baris rasio) agar konsep "
        "ruang null, relasi kolom, dan norma minimum bisa diamati."
    )
    default_rows = [f"R{i}" for i in range(1, m)]
    rows_sel = st.multiselect("Baris yang dipakai", [f"R{i+1}" for i in range(m)], default_rows)

    st.divider()
    st.subheader("Tugas 4: data tidak konsisten")
    sensor_txt = st.text_input(
        "Baris sensor tambahan (koefisien, pisahkan koma)",
        ",".join(["0"] * (n - 2) + ["1", "1"]) if n >= 2 else "1",
        help="Contoh: 0,0,1,1 = sensor yang mengukur debit keluar terminal (x3 + x4).",
    )
    d_row = st.selectbox("Data (persamaan) yang diubah", [f"R{i+1}" for i in range(m + 1)], index=m)
    d_val = st.number_input("Perubahan data (Δ)", -1000.0, 1000.0, 10.0, 1.0)

    st.divider()
    st.subheader("Identitas (opsional)")
    ident = st.text_area("Nama / NIM / Kelas", "", placeholder="1. Nama (NIM)\n2. Nama (NIM)\nKelas ...", height=90)

df = df.fillna(0)
A_in = df[[f"x{j+1}" for j in range(n)]].to_numpy(float).tolist()
b_in = df["b"].to_numpy(float).tolist()
A = fmat(A_in)
b = fvec(b_in)

sel_idx = [int(r[1:]) - 1 for r in rows_sel]
A_k = [A_in[i] for i in sel_idx]
b_k = [b_in[i] for i in sel_idx]
has_variant = len(sel_idx) > 0 and sel_idx != list(range(m))

main = analyze_system(A_in, b_in)
vari = analyze_system(A_k, b_k) if has_variant else None



def xnames(k):
    return [rf"x_{{{j+1}}}" for j in range(k)]


def sys_latex(A_, b_):
    k = len(A_[0])
    xv = r"\begin{bmatrix}" + r" \\ ".join(xnames(k)) + r"\end{bmatrix}"
    return rf"{mat_latex(fmat(A_))}{xv}={vec_latex(fvec(b_))}"


def show_steps(steps, aug=None, title="Lihat setiap operasi baris elementer (OBE)"):
    with st.expander(title):
        for i, (op, M) in enumerate(steps):
            if i == 0:
                st.markdown(f"**{op}**")
                st.latex(mat_latex(M, aug))
            else:
                st.latex(rf"{op}\;\Longrightarrow\; {mat_latex(M, aug)}")


def df_vec(vec, names=None, d=4):
    k = len(vec)
    names = names or [f"x{j+1}" for j in range(k)]
    return pd.DataFrame({"variabel": names, "nilai": [fnum(v, d) for v in vec]}).set_index("variabel").T


def vec_to_float(v):
    return np.array([float(a) for a in v])


def exact_inverse(A_):
    n_ = len(A_)
    aug = [list(fmat(A_)[i]) + eye(n_)[i] for i in range(n_)]
    R, piv, steps = gauss_jordan(aug, ncoef=n_)
    if len(piv) < n_:
        return None, steps
    return [r[n_:] for r in R], steps


def interval_for_param(p, v, upper):
    """Rentang t sehingga 0 <= p_i + t v_i <= upper untuk semua i (satu parameter)."""
    lo, hi = -np.inf, np.inf
    rows = []
    for i, (pi, vi) in enumerate(zip(p, v)):
        pi, vi = float(pi), float(vi)
        if vi == 0:
            ok = 0 <= pi <= upper
            rows.append((f"x{i+1}", f"{fnum(pi)} (tetap)", "selalu terpenuhi" if ok else "tidak terpenuhi"))
            if not ok:
                lo, hi = np.inf, -np.inf
            continue
        t0, t1 = (0 - pi) / vi, (upper - pi) / vi
        a, b_ = min(t0, t1), max(t0, t1)
        lo, hi = max(lo, a), min(hi, b_)
        rows.append((f"x{i+1}", f"{fnum(pi)} {'+' if vi>0 else '-'} {fnum(abs(vi))}·t", f"{fnum(a)} ≤ t ≤ {fnum(b_)}"))
    return lo, hi, rows


def draw_network(x, src, offB, offC, unit_):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(-1.8, 7.8)
    ax.set_ylim(-1.8, 3.8)
    ax.axis("off")
    pos = {"S": (0, 1), "B": (3, 2.4), "C": (3, -0.4), "T": (6, 1)}
    known = x is not None
    mx = max([abs(float(v)) for v in x] + [1]) if known else 1

    def arrow(p, q, lw, color, label, off=(0, 0), shrink=20):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, shrinkA=shrink, shrinkB=shrink))
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, ha="center", va="center",
                fontsize=9, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color))

    def lw_of(i):
        return 1.5 + 7 * abs(float(x[i])) / mx if known else 3

    labs = [f"x₁ = {fnum(x[0])}" if known else "x₁", f"x₂ = {fnum(x[1])}" if known else "x₂",
            f"x₃ = {fnum(x[2])}" if known else "x₃", f"x₄ = {fnum(x[3])}" if known else "x₄"]
    arrow(pos["S"], pos["B"], lw_of(0) if known else 3, TEAL, labs[0], (-0.15, 0.25))
    arrow(pos["S"], pos["C"], lw_of(1) if known else 3, TEAL, labs[1], (-0.15, -0.25))
    arrow(pos["B"], pos["T"], lw_of(2) if known else 3, TEAL, labs[2], (0.15, 0.25))
    arrow(pos["C"], pos["T"], lw_of(3) if known else 3, TEAL, labs[3], (0.15, -0.25))
    arrow((-1.6, 1), pos["S"], 3, GREY, f"masuk {fnum(src)}", (0, 0.3), shrink=12)
    arrow(pos["B"], (3, 3.6), 3, ORANGE, f"ambil {fnum(offB)}", (0.75, 0), shrink=14)
    arrow(pos["C"], (3, -1.6), 3, ORANGE, f"ambil {fnum(offC)}", (0.75, 0), shrink=14)
    if known:
        out = float(x[2]) + float(x[3])
        arrow(pos["T"], (7.6, 1), 3, GREY, f"keluar {fnum(out)}", (0, 0.3), shrink=12)
    for k, (px, py) in pos.items():
        ax.scatter([px], [py], s=1100, color="white", edgecolor=TEAL, linewidth=2, zorder=3)
        ax.text(px, py, k, ha="center", va="center", fontsize=13, fontweight="bold", color=TEAL, zorder=4)
    ax.text(0, 1.9, "sumber", ha="center", fontsize=8, color=GREY)
    ax.text(6, 1.9, "terminal", ha="center", fontsize=8, color=GREY)
    ax.set_title(f"Diagram jaringan pipa (satuan: {unit_})", fontsize=10, loc="left")
    return fig


def small_fig(w=7, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


if ident.strip():
    st.caption(ident.replace("\n", "  \n"))

tabs = st.tabs([
    "🛢️ Studi kasus", "🧮 Solusi SPL", "1 · Dependensi linier", "2 · Konsistensi & ruang null",
    "3 · Ortogonalitas", "4 · Kuadrat terkecil", "5 · Eigen", "6 · Transformasi linier", "7 · LU, SVD, sparse",
])



with tabs[0]:
    st.header("Studi kasus")
    is_default_shape = (m, n) == (4, 4)
    st.markdown(
        f"""."""
    )
    st.info(
        "Interpretasi baris pada matriks A mengikuti model default berikut. Jika kelompok Anda memakai "
        "topologi lain, ubah teks penjelasan sesuai gambar jaringan Anda.",
        icon="ℹ️",
    )
    rows_desc = pd.DataFrame(
        {
            "Baris": ["R1", "R2", "R3", "R4"],
            "Persamaan": ["x₁ + x₂ = 500", "−x₁ + x₃ = −120", "−x₂ + x₄ = −180", "x₁ − 1,5 x₂ = 0"],
            "Makna fisik": [
                "Simpul S: debit masuk 500 terbagi ke pipa x₁ dan x₂",
                "Simpul B: x₁ masuk, x₃ keluar, 120 diambil (x₁ − x₃ = 120)",
                "Simpul C: x₂ masuk, x₄ keluar, 180 diambil (x₂ − x₄ = 180)",
                "Aturan katup pembagi: x₁ : x₂ = 3 : 2",
            ],
        }
    ).set_index("Baris")
    st.table(rows_desc)

    st.markdown("**Model matriks** $A\\mathbf{x}=\\mathbf{b}$ (angka mengikuti tabel di sisi kiri):")
    st.latex(sys_latex(A_in, b_in))

    if is_default_shape:
        xs = main["xp"] if main["unique"] else None
        fig = draw_network(xs, b_in[0], -b_in[1], -b_in[2], unit)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Diagram mengikuti topologi default (baris 1–3 = neraca simpul, baris 4 = aturan rasio). Tebal pipa sebanding dengan debit.")
        if xs is not None:
            tot_in = b_in[0]
            tot_out = -b_in[1] - b_in[2] + float(xs[2]) + float(xs[3])
            c1, c2, c3 = st.columns(3)
            c1.metric("Debit masuk", f"{fnum(tot_in)} {unit}")
            c2.metric("Diambil di B + C + keluar di T", f"{fnum(tot_out)} {unit}")
            c3.metric("Selisih (neraca)", fnum(tot_in - tot_out))
            st.caption(
                "Neraca total tertutup otomatis: R1 + R2 + R3 menghasilkan x₃ + x₄ = 500 − 120 − 180 = 200, "
                "yaitu persamaan simpul T. Jadi simpul T tidak perlu ditulis sebagai baris tersendiri."
            )

    st.subheader("Dasar teori ringkas")
    st.markdown(
        """
- **SPL dan bentuk matriks**: $A\\mathbf{x}=\\mathbf{b}$; solusi dicari dengan eliminasi Gauss–Jordan.
- **Teorema konsistensi**: SPL konsisten ⇔ $\\mathbf{b}\\in \\mathrm{Col}(A)$ ⇔ $\\operatorname{rank}A=\\operatorname{rank}[A\\,|\\,\\mathbf{b}]$.
- **Rank–nullity**: $\\operatorname{rank}(A)+\\operatorname{nullity}(A)=n$.
- **Ortogonalitas**: $\\mathrm{Null}(A)=\\mathrm{Row}(A)^{\\perp}$; **kuadrat terkecil** dari persamaan normal $A^TA\\hat{\\mathbf{x}}=A^T\\mathbf{b}$.
- **Eigen, transformasi linier, dekomposisi (LU, SVD)** dan **sparse matrix** dibahas di tab 5–7.
"""
    )
    st.markdown("**Daftar pustaka (IEEE)**")
    st.markdown(
        "[1] A. Atena, W. Tekalign, and T. Muche, “Steady state gas flow in pipeline networks: Existence and "
        "uniqueness of solution,” *J. Appl. Math. Phys.*, vol. 8, no. 6, pp. 1155–1167, 2020, "
        "doi: 10.4236/jamp.2020.86087.  \n"
        "[2] H. Anton and C. Rorres, *Elementary Linear Algebra*, 11th ed. Wiley, 2014.  \n"
        "[3] Materi kuliah Aljabar Matriks pertemuan 9–14, S-1 Kecerdasan Artifisial, Semester Gasal 2026/2027."
    )
    st.caption("Catatan: [1] membahas jaringan pipa gas; konsep graf berarah, matriks insidensi, dan neraca simpul yang dipakai identik untuk fluida tak termampatkan seperti minyak pada kondisi tunak.")


# --------------------------------------------------------------------------
# Tab 1: Solusi SPL
# --------------------------------------------------------------------------
with tabs[1]:
    st.header("Solusi SPL dengan eliminasi Gauss–Jordan")
    st.latex(sys_latex(A_in, b_in))
    st.markdown(
        "**Langkah.** Bentuk matriks augmented $[A\\,|\\,\\mathbf{b}]$, lakukan operasi baris elementer (OBE) "
        "hingga **eselon baris tereduksi (RREF)**: setiap kolom pivot hanya berisi satu angka 1 (1 utama)."
    )
    show_steps(main["steps"], aug=n)
    R = main["R"]
    st.markdown("**Hasil RREF** $[R\\,|\\,\\mathbf{d}]$:")
    st.latex(mat_latex(R, aug=n))
    c1, c2, c3 = st.columns(3)
    c1.metric("rank(A)", main["rankA"])
    c2.metric("rank([A | b])", main["rank_aug"])
    c3.metric("banyak variabel n", n)

    if not main["consistent"]:
        st.error("rank(A) < rank([A|b]) → SPL **tidak konsisten**: tidak ada debit yang memenuhi semua persamaan sekaligus.")
    elif main["unique"]:
        st.success("rank(A) = rank([A|b]) = n → SPL **konsisten dengan solusi tunggal**.")
        xs = main["xp"]
        st.latex(r"\mathbf{x}=" + vec_latex(xs))
        st.dataframe(df_vec(xs).rename(index={"nilai": f"debit ({unit})"}))
        resid = [a - bb for a, bb in zip(matvec(main["A"], xs), main["b"])]
        st.markdown(
            f"**Verifikasi eksak:** $A\\mathbf{{x}}-\\mathbf{{b}}={vec_latex(resid)}$ "
            f"{'✅ nol' if all(r == 0 for r in resid) else '⚠️ tidak nol'}"
        )
        if m == n:
            xn = np.linalg.solve(np.array(A_in, float), np.array(b_in, float))
            ok = np.allclose(xn, vec_to_float(xs))
            st.caption(f"Pemeriksaan NumPy `np.linalg.solve`: {'cocok ✅' if ok else 'tidak cocok ⚠️'} → {np.round(xn, 6).tolist()}")
        fig, ax = small_fig(6, 2.8)
        ax.bar([f"x{j+1}" for j in range(n)], vec_to_float(xs), color=TEAL)
        for j, v in enumerate(xs):
            ax.text(j, float(v), fnum(v), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(unit)
        ax.set_title("Debit tiap pipa")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning(f"rank(A) = {main['rankA']} < n = {n} → SPL **konsisten dengan tak hingga solusi** ({main['nullity']} parameter bebas).")
        st.latex(r"\mathbf{x}=" + vec_latex(main["xp"]) + "".join(rf"+t_{{{k+1}}}{vec_latex(v)}" for k, v in enumerate(main["null_basis"])))

    st.markdown(
        "**Makna:** setiap baris RREF memberi nilai satu debit. Karena $A$ berpangkat penuh dan det $A\\neq0$, "
        "pembagian debit di jaringan ini **ditentukan sepenuhnya** oleh pasokan, pengambilan, dan aturan rasio katup."
    )


def render_task1(A_, label, mn):
    st.subheader(label)
    A_ = fmat(A_)
    m_, n_ = len(A_), len(A_[0])
    cols = [[A_[i][j] for i in range(m_)] for j in range(n_)]
    st.markdown("**Langkah 1 — vektor kolom** (tiap kolom = pengaruh satu pipa pada neraca simpul):")
    st.latex(r"\quad ".join(rf"\mathbf{{c}}_{{{j+1}}}={vec_latex(c)}" for j, c in enumerate(cols)))
    st.markdown(
        "**Langkah 2 — persamaan vektor.** Himpunan kolom bebas linier bila "
        "$k_1\\mathbf{c}_1+\\dots+k_n\\mathbf{c}_n=\\mathbf{0}$ hanya punya solusi $k_1=\\dots=k_n=0$. "
        "Ini sama dengan SPL homogen $A\\mathbf{k}=\\mathbf{0}$."
    )
    if n_ > m_:
        st.info(f"Teorema: himpunan r vektor di ℝⁿ dengan r > n pasti bergantung linier. Di sini ada {n_} vektor di $\\mathbb{{R}}^{{{m_}}}$ ({n_} > {m_}), jadi kolom-kolom **pasti bergantung linier**.")
    aug0 = [list(A_[i]) + [F(0)] for i in range(m_)]
    Rh, piv, steps = gauss_jordan(aug0, ncoef=n_)
    show_steps(steps, aug=n_, title="Lihat OBE untuk [A | 0]")
    st.latex(rf"\text{{RREF}}\;[A\,|\,\mathbf{{0}}]={mat_latex(Rh, aug=n_)}")
    rk = len(piv)
    free = [j for j in range(n_) if j not in piv]
    st.markdown(
        f"**Langkah 3 — kesimpulan.** Kolom pivot: {', '.join(f'c{j+1}' for j in piv)}; "
        f"variabel bebas: {', '.join(f'k{j+1}' for j in free) if free else 'tidak ada'}."
    )
    if not free:
        st.success("Hanya solusi trivial k = 0 → kolom-kolom A **bebas linier**. Tidak ada relasi antar kolom.")
    else:
        basis, _, _ = nullspace(A_)
        st.warning("Ada solusi tak trivial → kolom-kolom A **bergantung linier**.")
        for v in basis:
            terms = " ".join(
                (("+" if a > 0 else "-") if i else ("-" if a < 0 else "")) + (coef_tex(abs(a)) if abs(a) != 1 else "") + rf"\mathbf{{c}}_{{{i+1}}}"
                for i, a in enumerate(v) if a != 0
            )
            terms = terms.replace("+", " + ").replace("-", " - ").strip()
            st.latex(rf"\text{{Relasi: }}\;{terms}=\mathbf{{0}}")
            j = max(i for i, a in enumerate(v) if a != 0)
            others = [(i, -a / v[j]) for i, a in enumerate(v) if a != 0 and i != j]
            comb = " ".join(
                ("+" if c > 0 else "-") + " " + (coef_tex(abs(c)) if abs(c) != 1 else "") + rf"\mathbf{{c}}_{{{i+1}}}" for i, c in others
            ).lstrip("+ ").strip()
            st.latex(rf"\mathbf{{c}}_{{{j+1}}}={comb}")
    cb, cpiv = column_space_basis(A_)
    st.markdown("**Rank dan basis ruang kolom.** Basis ruang kolom = kolom A yang berpadanan dengan kolom pivot RREF:")
    st.latex(r"\mathcal{B}_{\mathrm{Col}(A)}=\left\{" + ",\\;".join(vec_latex(c) for c in cb) + r"\right\}")
    c1, c2, c3 = st.columns(3)
    c1.metric("rank(A)", rk)
    c2.metric("dim Col(A)", rk)
    c3.metric("nullity(A)", n_ - rk)
    st.caption("rank = jumlah 1 utama = dimensi ruang kolom = dimensi ruang baris.")
    st.markdown(f"**Makna fisik:** {mn}")


with tabs[2]:
    st.header("Tugas 1 · Dependensi linier, rank, basis, dimensi")
    render_task1(
        A_in, "Matriks utama A",
        "kolom bebas linier berarti tidak ada kombinasi debit tak-nol yang membuat semua neraca simpul bernilai nol; "
        "tidak ada 'sirkulasi tersembunyi' di jaringan. Setiap pipa mempunyai peran unik.",
    )
    if has_variant:
        render_task1(
            A_k, f"Varian pembanding (baris {', '.join(rows_sel)} saja, tanpa aturan rasio)",
            "relasi antar kolom menunjukkan kombinasi debit yang tidak mengubah neraca simpul, yaitu aliran sirkulasi "
            "yang dapat dipindah-pindahkan antar-jalur (S→B→T dan S→C→T). Karena itu hukum kekekalan saja belum "
            "menentukan debit; dibutuhkan satu persamaan tambahan (aturan rasio katup).",
        )



def render_task2(A_, b_, label, mn, key, x_ref=None):
    st.subheader(label)
    s = analyze_system(A_, b_)
    st.markdown(
        "**Syarat konsistensi (teorema konsistensi):** $A\\mathbf{x}=\\mathbf{b}$ konsisten ⇔ "
        "$\\mathbf{b}\\in\\mathrm{Col}(A)$ ⇔ $\\operatorname{rank}(A)=\\operatorname{rank}([A\\,|\\,\\mathbf{b}])$."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("rank(A)", s["rankA"])
    c2.metric("rank([A|b])", s["rank_aug"])
    c3.metric("n", s["n"])
    c4.metric("nullity", s["nullity"])
    if not s["consistent"]:
        st.error("rank(A) ≠ rank([A|b]) → tidak konsisten.")
        return
    if s["unique"]:
        st.success("Konsisten. rank(A) = n → solusi tunggal, ruang null hanya {0}.")
    else:
        st.success(f"Konsisten. rank(A) = {s['rankA']} < n = {s['n']} → tak hingga solusi dengan {s['nullity']} parameter bebas.")
    nb = s["null_basis"]
    st.markdown("**Basis ruang null** (solusi $A\\mathbf{x}=\\mathbf{0}$ dari RREF):")
    if not nb:
        st.latex(r"\mathrm{Null}(A)=\{\mathbf{0}\},\quad \text{nullity}=0")
    else:
        st.latex(r"\mathrm{Null}(A)=\operatorname{span}\left\{" + ",\\;".join(vec_latex(v) for v in nb) + r"\right\}")
    st.markdown("**Solusi umum:** $\\mathbf{x}=\\mathbf{x}_p+t_1\\mathbf{v}_1+\\dots$ (variabel bebas = parameter)")
    st.latex(r"\mathbf{x}=" + vec_latex(s["xp"]) + "".join(rf"+t_{{{k+1}}}{vec_latex(v)}" for k, v in enumerate(nb)))
    if len(nb) == 1:
        lo, hi, rows = interval_for_param(s["xp"], nb[0], cap)
        st.markdown(f"**Rentang parameter yang masuk akal** ($0\\le x_i\\le {fnum(cap)}$ {unit}, aliran satu arah dan tidak melebihi kapasitas pipa):")
        st.table(pd.DataFrame(rows, columns=["variabel", "x_i(t)", "syarat pada t"]).set_index("variabel"))
        if lo <= hi:
            st.latex(rf"{fnum(lo)}\le t\le {fnum(hi)}")
            tt = st.slider("Geser parameter t", float(lo), float(hi), float(lo) + (float(hi) - float(lo)) / 2, key=f"t_{key}")
            xt = [float(p) + tt * float(v) for p, v in zip(s["xp"], nb[0])]
            st.dataframe(df_vec(xt, d=3).rename(index={"nilai": f"debit ({unit})"}))
            res = np.array(A_, float) @ np.array(xt) - np.array(b_, float)
            st.caption(f"Cek neraca: ‖Ax − b‖ = {np.linalg.norm(res):.2e} (nol → semua persamaan terpenuhi untuk setiap t).")
            fig, ax = small_fig(7, 3.2)
            span = max(float(hi) - float(lo), 1.0)
            ts = np.linspace(float(lo) - 0.25 * span, float(hi) + 0.25 * span, 200)
            for i in range(s["n"]):
                ax.plot(ts, float(s["xp"][i]) + ts * float(nb[0][i]), label=f"x{i+1}")
            ax.axvspan(float(lo), float(hi), color=TEAL, alpha=0.1, label="rentang layak")
            ax.axhline(0, color=GREY, lw=0.8)
            ax.axvline(tt, color=ORANGE, ls="--", lw=1)
            if x_ref is not None:
                j_free = [j for j in range(s["n"]) if nb[0][j] != 0][-1]
                t_ref = (float(x_ref[j_free]) - float(s["xp"][j_free])) / float(nb[0][j_free])
                ax.scatter([t_ref], [float(x_ref[j_free])], color=RED, zorder=5, label="solusi matriks utama (A penuh)")
            ax.set_xlabel("parameter t")
            ax.set_ylabel(unit)
            ax.legend(fontsize=7, ncol=3)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.error("Tidak ada nilai t yang menghasilkan debit non-negatif dalam kapasitas pipa.")
    elif len(nb) > 1:
        st.markdown("Rentang parameter: semua $(t_1,t_2,\\dots)$ yang membuat setiap $x_i$ memenuhi $0\\le x_i\\le$ kapasitas (daerah poligon pada ruang parameter).")
    st.markdown(f"**Tafsiran fisik:** {mn}")


with tabs[3]:
    st.header("Tugas 2 · Konsistensi, ruang null, solusi umum")
    render_task2(
        A_in, b_in, "Matriks utama A",
        "ruang null = {0} berarti tidak ada 'debit sirkulasi' yang bisa ditambahkan tanpa melanggar persamaan; "
        "solusi tunggal, tidak ada parameter yang perlu dibatasi.", "main",
    )
    if has_variant:
        xref = main["xp"] if main["unique"] and main["n"] == (vari["n"] if vari else 0) else None
        render_task2(
            A_k, b_k, f"Varian pembanding (baris {', '.join(rows_sel)})",
            "vektor basis ruang null adalah **pola aliran sirkulasi**: menambah debit sebesar t pada satu jalur (S→B→T) "
            "dan mengurangi sebesar t pada jalur lain (S→C→T) tidak mengubah neraca di S, B, maupun C. "
            "Parameter t adalah besar pengalihan debit antar-jalur, dan hanya bernilai wajar di dalam rentang layak. "
            "Titik merah menunjukkan nilai t yang dipilih oleh aturan rasio katup (baris 4).", "var", x_ref=xref,
        )


# --------------------------------------------------------------------------
# Tab 4: Tugas 3
# --------------------------------------------------------------------------
def render_task3(A_, b_, label, mn, key):
    st.subheader(label)
    s = analyze_system(A_, b_)
    Af = fmat(A_)
    rows_ = Af
    st.markdown("**Vektor tegak lurus terhadap setiap baris A.** $\\mathbf{x}\\perp\\mathbf{r}_i$ untuk semua baris ⇔ $\\mathbf{r}_i\\cdot\\mathbf{x}=0$ ⇔ $A\\mathbf{x}=\\mathbf{0}$. Jadi:")
    st.latex(r"\mathrm{Null}(A)=\mathrm{Row}(A)^{\perp}")
    nb = s["null_basis"]
    if not nb:
        st.info("Ruang null hanya {0}: baris-baris A merentang seluruh ℝⁿ, sehingga satu-satunya vektor yang tegak lurus ke semua baris adalah vektor nol.")
    else:
        data = {f"v{k+1}": [fs(dot(r, v)) for r in rows_] for k, v in enumerate(nb)}
        st.latex(r"\text{Vektor tegak lurus: }" + ",\\;".join(rf"\mathbf{{v}}_{{{k+1}}}={vec_latex(v)}" for k, v in enumerate(nb)))
        st.markdown("Pemeriksaan hasil kali dalam setiap baris dengan basis ruang null (harus 0):")
        st.table(pd.DataFrame(data, index=[f"r{i+1}·v" for i in range(len(rows_))]))
    if not s["consistent"]:
        st.error("SPL tidak konsisten; solusi norma minimum tidak didefinisikan (lihat Tugas 4).")
        return
    mnres = min_norm_solution(A_, b_)
    xm = mnres["x"]
    st.markdown("**Solusi norma minimum.** Dari semua solusi, yang norm-nya terkecil adalah yang **berada di ruang baris** (tegak lurus ruang null):")
    if mnres["exact"]:
        st.latex(r"\mathbf{x}_{\min}=A^{T}(AA^{T})^{-1}\mathbf{b}\quad(\text{rank } A=m)")
        st.latex(rf"AA^T={mat_latex(mnres['AAt'])},\quad (AA^T)\mathbf{{y}}=\mathbf{{b}}\Rightarrow \mathbf{{y}}={vec_latex(mnres['y'])}")
    else:
        st.caption("A tidak berpangkat baris penuh → dihitung dengan pseudoinvers (numerik).")
    st.latex(rf"\mathbf{{x}}_{{\min}}={vec_latex(xm)},\qquad \|\mathbf{{x}}_{{\min}}\|=\sqrt{{{fl(dot(xm, xm))}}}\approx {fnum(np.sqrt(float(dot(xm, xm))))}")
    if nb:
        chk = [fs(dot(xm, v)) for v in nb]
        st.caption(f"Tegak lurus ruang null: x_min · v = {', '.join(chk)} ✅" if all(c == "0" for c in chk) else f"x_min · v = {chk}")
    # Gram-Schmidt pada basis ruang baris
    rb = row_space_basis(Af)
    ortho, log = gram_schmidt(rb)
    with st.expander("Gram–Schmidt pada basis ruang baris dan proyeksi ortogonal"):
        st.markdown("Basis ruang baris (baris tak-nol RREF) diortogonalkan: $\\mathbf{w}_k=\\mathbf{u}_k-\\sum_{j<k}\\frac{\\langle\\mathbf{u}_k,\\mathbf{w}_j\\rangle}{\\langle\\mathbf{w}_j,\\mathbf{w}_j\\rangle}\\mathbf{w}_j$")
        for L in log:
            cs = "".join(rf"-{fl(c)}\,\mathbf{{w}}_{{{j}}}" for j, c in L["coefs"] if c != 0)
            st.latex(rf"\mathbf{{w}}_{{{L['idx']}}}=\mathbf{{u}}_{{{L['idx']}}}{cs}={vec_latex(L['v'])}")
        pr = project_onto(s["xp"], ortho)
        st.markdown("Proyeksi ortogonal sembarang solusi $\\mathbf{x}_p$ ke ruang baris memberi $\\mathbf{x}_{\\min}$:")
        st.latex(rf"\operatorname{{proj}}_{{\mathrm{{Row}}(A)}}\mathbf{{x}}_p={vec_latex(pr)}")
        st.caption("Sama dengan x_min ✅" if all(a == b2 for a, b2 in zip(pr, xm)) else "Tidak sama persis dengan x_min (periksa pembulatan)")
        r2 = [a - b2 for a, b2 in zip(s["xp"], pr)]
        st.latex(rf"\|\mathbf{{x}}_p\|^2={fl(dot(s['xp'], s['xp']))}=\|\mathbf{{x}}_{{\min}}\|^2+\|\mathbf{{x}}_p-\mathbf{{x}}_{{\min}}\|^2={fl(dot(pr, pr))}+{fl(dot(r2, r2))}")
        st.caption("Teorema Pythagoras karena komponen proyeksi dan komponen sisanya saling tegak lurus.")
    st.markdown(f"**Makna:** {mn}")


with tabs[4]:
    st.header("Tugas 3 · Ortogonalitas dan solusi norma minimum")
    render_task3(
        A_in, b_in, "Matriks utama A",
        "karena solusi tunggal, solusi norma minimum sama dengan solusi SPL itu sendiri; tidak ada pilihan lain.", "main",
    )
    if has_variant:
        render_task3(
            A_k, b_k, f"Varian pembanding (baris {', '.join(rows_sel)})",
            "dari semua distribusi debit yang memenuhi neraca simpul, solusi norma minimum adalah distribusi yang "
            "'paling merata' (jumlah kuadrat debit x₁²+x₂²+x₃²+x₄² terkecil). Ia bukan solusi yang dipilih aturan "
            "rasio katup, melainkan acuan pembanding yang tegak lurus terhadap arah sirkulasi (ruang null).", "var",
        )
        if vari and vari["consistent"] and vari["nullity"] == 1 and main["unique"]:
            xm_v = min_norm_solution(A_k, b_k)["x"]
            comp = pd.DataFrame(
                {"x_utama (A penuh)": [fnum(v) for v in main["xp"]], "x_norma_minimum (varian)": [fnum(v) for v in xm_v]},
                index=[f"x{j+1}" for j in range(main["n"])],
            ) if len(xm_v) == main["n"] else None
            if comp is not None:
                st.markdown("**Perbandingan:**")
                st.table(comp)


# --------------------------------------------------------------------------
# Tab 5: Tugas 4
# --------------------------------------------------------------------------
with tabs[5]:
    st.header("Tugas 4 · Data tidak konsisten, kuadrat terkecil, residual")
    st.markdown(
        f"Untuk matriks utama, $\\operatorname{{rank}}(A)={main['rankA']}=m$ sehingga $\\mathrm{{Col}}(A)=\\mathbb{{R}}^{{{m}}}$ "
        "dan setiap $\\mathbf{b}$ pasti konsisten: mengubah satu data **tidak** bisa membuat SPL inkonsisten. "
        "Agar kuadrat terkecil bermakna, ditambahkan **satu baris sensor** (pengukuran redundan), misalnya sensor debit keluar terminal "
        "(x₃ + x₄), sehingga sistemnya $(m+1)\\times n$ dan berlebih (overdetermined)."
    )
    try:
        srow = [float(v) for v in sensor_txt.split(",")]
        assert len(srow) == n
    except Exception:
        st.error(f"Baris sensor harus berisi {n} angka dipisahkan koma (mis. {','.join(['0'] * (n-2) + ['1','1'])}).")
        st.stop()
    if not main["unique"]:
        st.warning("Matriks utama tidak bersolusi tunggal, jadi data 'benar' untuk sensor tidak terdefinisi. Pakai matriks dengan solusi tunggal.")
    else:
        x_true = main["xp"]
        reading = dot(fvec(srow), x_true)
        A5 = A_in + [srow]
        b5_ok = b_in + [float(reading)]
        idx = int(d_row[1:]) - 1
        b5_bad = b5_ok[:]
        b5_bad[idx] += d_val
        st.latex(rf"\text{{Sensor: }}{mat_latex([fvec(srow)])}\mathbf{{x}}={fs(reading)}\;(\text{{data benar}})")
        ok_s = analyze_system(A5, b5_ok)
        bad_s = analyze_system(A5, b5_bad)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("rank(A₅)", bad_s["rankA"])
        c2.metric("rank([A₅|b]) data benar", ok_s["rank_aug"])
        c3.metric(f"rank([A₅|b']) setelah {d_row} += {fnum(d_val)}", bad_s["rank_aug"])
        c4.metric("Konsisten?", "ya" if bad_s["consistent"] else "tidak")
        if bad_s["consistent"]:
            st.info(f"Perubahan pada {d_row} tidak membuat sistem inkonsisten (baris itu tidak ikut dalam kebergantungan baris dengan sensor) atau Δ = 0. Coba ubah ke R1, R2, R3, atau sensor.")
        else:
            st.error("rank([A₅|b']) = rank(A₅) + 1 → b' ∉ Col(A₅): sistem **tidak konsisten**. Dicari solusi kuadrat terkecil.")
        st.latex(rf"A_5={mat_latex(fmat(A5))},\qquad \mathbf{{b}}'={vec_latex(fvec(b5_bad))}")

        ls = least_squares(A5, b5_bad)
        st.markdown("**Persamaan normal** $A^TA\\hat{\\mathbf{x}}=A^T\\mathbf{b}$ (kolom A bebas linier ⇒ solusi kuadrat terkecil tunggal $\\hat{\\mathbf{x}}=(A^TA)^{-1}A^T\\mathbf{b}$):")
        st.latex(rf"A^TA={mat_latex(ls['AtA'])},\qquad A^T\mathbf{{b}}={vec_latex(ls['Atb'])}")
        show_steps(ls["steps"], aug=n, title="Lihat OBE untuk menyelesaikan persamaan normal")
        st.latex(rf"\hat{{\mathbf{{x}}}}={vec_latex_d(ls['x'])}")
        st.latex(rf"A_5\hat{{\mathbf{{x}}}}={vec_latex_d(ls['Ax'])},\qquad \mathbf{{e}}=\mathbf{{b}}'-A_5\hat{{\mathbf{{x}}}}={vec_latex_d(ls['e'])}")
        st.latex(rf"A_5^T\mathbf{{e}}={vec_latex(ls['Ate'])}\;\;(\text{{residual}}\perp\mathrm{{Col}}(A_5)),\qquad \|\mathbf{{e}}\|={fnum(ls['norm'])}")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = small_fig(5, 3)
            ev = vec_to_float(ls["e"])
            ax.bar([f"R{i+1}" for i in range(len(ev))], ev, color=[RED if abs(v) > 1e-12 else GREY for v in ev])
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Residual per persamaan")
            ax.set_ylabel(unit)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            fig, ax = small_fig(5, 3)
            w = 0.38
            xi = np.arange(n)
            ax.bar(xi - w / 2, vec_to_float(x_true), w, color=GREY, label="solusi benar")
            ax.bar(xi + w / 2, vec_to_float(ls["x"]), w, color=TEAL, label="kuadrat terkecil")
            ax.set_xticks(xi)
            ax.set_xticklabels([f"x{j+1}" for j in range(n)])
            ax.legend(fontsize=8)
            ax.set_title("Dampak data salah pada debit")
            st.pyplot(fig)
            plt.close(fig)
        dx = [a - bb for a, bb in zip(ls["x"], x_true)]
        st.markdown(
            f"**Makna:** satu pengukuran yang salah sebesar {fnum(d_val)} tidak ditolak mentah-mentah, tetapi "
            f"'dibagi rata' ke seluruh persamaan sehingga jumlah kuadrat galat minimum "
            f"($\\|\\mathbf{{e}}\\|^2={fl(ls['norm2'])}$). Geometri: $A_5\\hat{{\\mathbf{{x}}}}$ adalah proyeksi ortogonal $\\mathbf{{b}}'$ pada $\\mathrm{{Col}}(A_5)$. "
            f"Selisih terhadap debit benar: $\\hat{{\\mathbf{{x}}}}-\\mathbf{{x}}={vec_latex(dx)}$."
        )


# --------------------------------------------------------------------------
# Tab 6: Tugas 5
# --------------------------------------------------------------------------
with tabs[6]:
    st.header("Tugas 5 · Nilai eigen, vektor eigen, diagonalisasi")
    if m != n:
        st.warning("Nilai eigen hanya untuk matriks persegi (m = n).")
    else:
        st.markdown("**Definisi:** $A\\mathbf{v}=\\lambda\\mathbf{v},\\ \\mathbf{v}\\neq\\mathbf{0}$ ⇔ $(\\lambda I-A)\\mathbf{v}=\\mathbf{0}$ punya solusi tak trivial ⇔ $\\det(\\lambda I-A)=0$.")
        cp = charpoly(A_in)
        st.markdown("**Polinom karakteristik** (dihitung eksak dengan metode Faddeev–LeVerrier; periksa: konstanta $=(-1)^n\\det A$, koefisien $\\lambda^{n-1}$ $=-\\operatorname{tr}A$):")
        st.latex(rf"p(\lambda)=\det(\lambda I-A)={poly_latex(cp)}")
        tr = sum(A[i][i] for i in range(n))
        det_np = np.linalg.det(np.array(A_in, float))
        st.caption(f"tr(A) = {fs(tr)} → koefisien λ^(n−1) = {fs(cp[1])} ✅ · det(A) = {fnum(det_np)} → konstanta = {fs(cp[-1])} ✅")
        w, V = eigen_numeric(A_in)
        rr = rational_roots(cp, w)
        for r_ in rr:
            q = [cp[0]]
            for c in cp[1:-1]:
                q.append(c + q[-1] * r_)
            st.latex(rf"p({fl(r_)})=0\;\Rightarrow\;p(\lambda)=(\lambda{'-' if r_>0 else '+'}{fl(abs(r_))})\left({poly_latex(q)}\right)")
            Ash = [[A[i][j] - (r_ if i == j else 0) for j in range(n)] for i in range(n)]
            nbv, _, _ = nullspace(Ash)
            Rsh, _, stp = gauss_jordan([row + [F(0)] for row in Ash], ncoef=n)
            st.markdown(f"**Contoh hitung manual untuk λ = {fs(r_)}**: selesaikan $(A-\\lambda I)\\mathbf{{v}}=\\mathbf{{0}}$ dengan OBE")
            show_steps(stp, aug=n, title=f"Lihat OBE untuk (A − {fs(r_)}I | 0)")
            st.latex(rf"\mathbf{{v}}=t\,{vec_latex(nbv[0]) if nbv else ''}")
        st.markdown("**Seluruh nilai eigen dan vektor eigen** (akar polinom tak rasional dicari numerik):")
        tbl = pd.DataFrame(
            {
                "λ": [fnum(x_, 5) for x_ in w],
                "jenis": ["real" if abs(np.imag(x_)) < 1e-10 else "kompleks" for x_ in w],
                "vektor eigen (komponen terbesar dinormalkan = 1)": [
                    "(" + ", ".join(fnum(V[i, j], 4) for i in range(n)) + ")" for j in range(n)
                ],
            }
        )
        st.table(tbl)
        st.markdown("**Diagonalisasi** $A=PDP^{-1}$ (kolom $P$ = vektor eigen, $D$ = diag nilai eigen):")
        P = V.astype(complex)
        D = np.diag(w)
        rankP = np.linalg.matrix_rank(P)
        recon = P @ D @ np.linalg.inv(P) if rankP == n else None
        st.latex(rf"D=\operatorname{{diag}}\left({', '.join(fnum(x_, 3) for x_ in w)}\right)")
        if rankP == n:
            err = np.max(np.abs(recon - np.array(A_in, float)))
            real_only = np.allclose(np.imag(w), 0, atol=1e-10)
            st.success(
                f"Terdapat {n} vektor eigen bebas linier → A **dapat didiagonalisasi** "
                f"{'di ℝ' if real_only else 'di ℂ (tidak di ℝ karena ada nilai eigen kompleks)'}. Galat ‖PDP⁻¹ − A‖∞ = {err:.1e}."
            )
        else:
            st.error(f"Hanya {rankP} vektor eigen bebas linier (< {n}) → A tidak dapat didiagonalisasi.")
        st.caption(f"Pemeriksaan sifat: jumlah λ = {fnum(np.sum(w).real)} = tr(A); hasil kali λ = {fnum(np.prod(w).real)} = det(A).")
        st.markdown(
            "**Makna:** nilai eigen tidak mempunyai tafsir fisik langsung pada hukum kekekalan massa. Kegunaannya di sini: "
            "(i) $\\det A=\\prod\\lambda_i\\neq0$ memastikan $A$ invertibel (solusi tunggal); "
            "(ii) $A^k=PD^kP^{-1}$ memudahkan perhitungan pangkat bila $A$ dipakai dalam proses iteratif; "
            "(iii) modulus $|\\lambda|$ menunjukkan faktor penguatan/peredaman tiap arah vektor eigen pada iterasi $\\mathbf{x}_{k+1}=A\\mathbf{x}_k$."
        )
        col_plot, _col_gap = st.columns([1, 1])
        fig, ax = small_fig(4.5, 4)
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(th), np.sin(th), color=GREY, lw=0.8, ls="--", label="|λ| = 1")
        ax.scatter(np.real(w), np.imag(w), color=TEAL, zorder=3)
        for x_ in w:
            ax.annotate(fnum(x_, 2), (np.real(x_), np.imag(x_)), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Re")
        ax.set_ylabel("Im")
        ax.set_title("Nilai eigen di bidang kompleks")
        ax.legend(fontsize=7)
        col_plot.pyplot(fig)
        plt.close(fig)


# --------------------------------------------------------------------------
# Tab 7: Tugas 6
# --------------------------------------------------------------------------
def render_task6(A_, label, mn, key):
    st.subheader(label)
    Af = fmat(A_)
    m_, n_ = len(Af), len(Af[0])
    st.markdown(f"Pemetaan $T:\\mathbb{{R}}^{{{n_}}}\\to\\mathbb{{R}}^{{{m_}}},\\ T(\\mathbf{{x}})=A\\mathbf{{x}}$. Matriks standar $[T]$ = $A$ (kolom ke-j = $T(\\mathbf{{e}}_j)$).")
    cb, _ = column_space_basis(Af)
    nb, _, _ = nullspace(Af)
    rk = len(cb)
    st.markdown("**Kernel** $\\ker T=\\mathrm{Null}(A)$ dan **Range** $R(T)=\\mathrm{Col}(A)$:")
    st.latex(r"\ker T=" + (r"\{\mathbf{0}\}" if not nb else r"\operatorname{span}\left\{" + ",\\;".join(vec_latex(v) for v in nb) + r"\right\}"))
    if rk == m_:
        st.latex(rf"R(T)=\mathbb{{R}}^{{{m_}}}\quad(\text{{basis: kolom pivot, }}\dim={rk})")
    else:
        st.latex(r"R(T)=\operatorname{span}\left\{" + ",\\;".join(vec_latex(c) for c in cb) + r"\right\}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("rank", rk)
    c2.metric("nullity", n_ - rk)
    c3.metric("rank + nullity", rk + n_ - rk)
    c4.metric("dim domain n", n_)
    st.success(f"Teorema dimensi: rank + nullity = {rk} + {n_ - rk} = {n_} = n ✅")
    inj = n_ - rk == 0
    sur = rk == m_
    st.markdown(
        f"- **Satu-satu (injektif):** {'ya' if inj else 'tidak'} (nullity = {n_ - rk})\n"
        f"- **Pada (surjektif):** {'ya' if sur else 'tidak'} (rank = {rk}, m = {m_})\n"
        f"- **Isomorfisme (bijektif):** {'ya, T⁻¹ ada' if inj and sur else 'tidak'}"
    )
    if inj and sur:
        inv, _ = exact_inverse(Af)
        st.latex(rf"T^{{-1}}(\mathbf{{y}})=A^{{-1}}\mathbf{{y}},\quad A^{{-1}}={mat_latex(inv)}")
    st.markdown("**Ilustrasi:** bujur sangkar satuan pada bidang $(x_i,x_j)$ dipetakan menjadi jajar genjang pada bidang $(y_k,y_l)$.")
    cc1, cc2, cc3, cc4 = st.columns(4)
    xi_ = cc1.selectbox("input i", list(range(1, n_ + 1)), 0, key=f"xi_{key}")
    xj_ = cc2.selectbox("input j", list(range(1, n_ + 1)), 1, key=f"xj_{key}")
    yk_ = cc3.selectbox("output k", list(range(1, m_ + 1)), 0, key=f"yk_{key}")
    yl_ = cc4.selectbox("output l", list(range(1, m_ + 1)), min(1, m_ - 1), key=f"yl_{key}")
    Af_np = np.array(A_, float)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    img = []
    for p in sq:
        x_ = np.zeros(n_)
        x_[xi_ - 1] += p[0]
        x_[xj_ - 1] += p[1]
        y_ = Af_np @ x_
        img.append([y_[yk_ - 1], y_[yl_ - 1]])
    img = np.array(img)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.3))
    axs[0].plot(sq[:, 0], sq[:, 1], color=GREY, ls="--")
    axs[0].fill(sq[:, 0], sq[:, 1], color=GREY, alpha=0.15)
    axs[0].set_title(f"Domain: (x{xi_}, x{xj_})")
    axs[1].plot(img[:, 0], img[:, 1], color=ORANGE)
    axs[1].fill(img[:, 0], img[:, 1], color=ORANGE, alpha=0.2)
    axs[1].set_title(f"Bayangan: (y{yk_}, y{yl_})")
    for a in axs:
        a.axhline(0, color="black", lw=0.5)
        a.axvline(0, color="black", lw=0.5)
        a.set_aspect("equal")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(f"**Makna:** {mn}")


with tabs[7]:
    st.header("Tugas 6 · Transformasi linier x ↦ Ax")
    render_task6(
        A_in, "Matriks utama A",
        "$T$ memetakan vektor debit pipa $\\mathbf{x}$ menjadi vektor 'neraca' $A\\mathbf{x}$ (pasokan, pengambilan, dan selisih rasio). "
        "Karena $T$ bijektif, setiap kondisi operasi $\\mathbf{b}$ punya tepat satu distribusi debit $\\mathbf{x}$ (yaitu $A^{-1}\\mathbf{b}$).", "main",
    )
    if has_variant:
        render_task6(
            A_k, f"Varian pembanding (baris {', '.join(rows_sel)})",
            "kernel adalah pola aliran sirkulasi yang 'tidak terlihat' oleh neraca simpul (dipetakan ke nol); "
            "range adalah semua kombinasi pasokan/pengambilan yang dapat dilayani jaringan.", "var",
        )


# --------------------------------------------------------------------------
# Tab 8: Tugas 7
# --------------------------------------------------------------------------
def show_lu(A_, title, key):
    Af = fmat(A_)
    res = lu_doolittle(Af)
    m_, n_ = len(Af), len(Af[0])
    if res["ok"]:
        L, U = res["L"], res["U"]
        for (i, k, l) in res["ops"]:
            st.markdown(f"- $\\ell_{{{i+1}{k+1}}}={fl(l)}$ → $R_{{{i+1}}}\\leftarrow R_{{{i+1}}}{'-' if l>0 else '+'}{coef_tex(abs(l))}R_{{{k+1}}}$")
        st.latex(rf"L={mat_latex(L)},\qquad U={mat_latex(U)}")
        diagU = [U[i][i] for i in range(min(m_, n_))]
        st.latex(rf"\text{{Pivot (diagonal U): }}{', '.join(fs(d) for d in diagU)}")
        ok_prod = matmul(L, U) == Af
        st.caption(f"Verifikasi eksak LU = A: {'✅' if ok_prod else '⚠️'}" + (f" · det A = ∏ pivot = {fs(np.prod([float(d) for d in diagU]))}" if m_ == n_ else ""))
        if res["zero_pivots"]:
            st.warning(f"Pivot nol pada posisi {', '.join(f'u({z+1},{z+1})' for z in res['zero_pivots'])} (kolom tanpa pivot → kolom bergantung linier, rank < n).")
        else:
            st.success("Tidak ada pivot nol pada urutan baris ini.")
    else:
        k = res["fail_at"]
        st.error(f"**Pivot nol:** u({k+1},{k+1}) = 0 padahal masih ada entri tak-nol di bawahnya → LU tanpa pertukaran baris **gagal**. Perlu matriks permutasi P (PA = LU).")
        st.latex(rf"\text{{Keadaan saat gagal: }}U={mat_latex(res['U'])}")
    return res


def render_task7(A_, b_, label, key, sq_ok=True):
    st.subheader(label)
    Af_np = np.array(A_, float)
    m_, n_ = Af_np.shape
    st.markdown("#### a) Dekomposisi LU")
    st.markdown("**Urutan baris asli** (eliminasi tanpa pertukaran baris):")
    show_lu(A_, "asli", key + "a")
    if m_ >= 3:
        order = st.selectbox(
            "Demonstrasi pivot nol — urutan baris",
            ["R3, R1, R2, R4...", "R2, R1, R3, R4...", "urutan asli"],
            key=f"ord_{key}",
            help="Menukar urutan persamaan tidak mengubah solusi, tetapi dapat memunculkan pivot nol.",
        )
        perm = list(range(m_))
        if order.startswith("R3") and m_ >= 3:
            perm = [2, 0, 1] + list(range(3, m_))
        elif order.startswith("R2"):
            perm = [1, 0] + list(range(2, m_))
        Ap = [A_[i] for i in perm]
        st.markdown(f"**Urutan baris {', '.join('R'+str(i+1) for i in perm)}:**")
        res_p = show_lu(Ap, "perm", key + "p")
        if not res_p["ok"] or res_p["zero_pivots"]:
            P_, L_, U_ = sla.lu(np.array(Ap, float))
            st.markdown("**Solusi:** pertukaran baris (partial pivoting), $PA=LU$ (dihitung dengan SciPy sebagai pembanding):")
            st.latex(rf"P^TA={np_latex(P_.T @ np.array(Ap, float), 3)}=LU,\quad L={np_latex(L_, 3)},\ U={np_latex(U_, 3)}")
    st.markdown("#### b) Nilai singular, SVD, pseudoinvers")
    U_, S_, Vt = np.linalg.svd(Af_np)
    r_tol = np.sum(S_ > 1e-10)
    st.latex(rf"\sigma_i={', '.join(fnum(s_, 4) for s_ in S_)}")
    c1, c2, c3 = st.columns(3)
    c1.metric("rank (σ > 0)", int(r_tol))
    c2.metric("σ_maks", fnum(S_[0], 4))
    c3.metric("κ = σ_maks/σ_min", fnum(S_[0] / S_[-1], 3) if S_[-1] > 1e-10 else "∞ (singular)")
    ev = np.sort(np.linalg.eigvalsh(Af_np.T @ Af_np))[::-1][: len(S_)]
    st.caption(f"σᵢ² = nilai eigen AᵀA: {np.allclose(S_**2, ev[: len(S_)], atol=1e-8)} ✅ (σ² = {', '.join(fnum(v, 3) for v in S_**2)})")
    Sig = np.zeros((m_, n_))
    np.fill_diagonal(Sig, S_)
    st.latex(r"A=U\Sigma V^T")
    st.latex(rf"U={np_latex(U_, 3)}")
    st.latex(rf"\Sigma={np_latex(Sig, 3)}")
    st.latex(rf"V^T={np_latex(Vt, 3)}")
    st.caption(f"Verifikasi ‖UΣVᵀ − A‖ = {np.linalg.norm(U_ @ Sig @ Vt - Af_np):.1e}")
    Splus = np.zeros((n_, m_))
    for i, s_ in enumerate(S_):
        if s_ > 1e-10:
            Splus[i, i] = 1 / s_
    Aplus = Vt.T @ Splus @ U_.T
    st.latex(rf"A^{{+}}=V\Sigma^{{+}}U^T={np_latex(Aplus, 4)}")
    cond_ok = np.allclose(Af_np @ Aplus @ Af_np, Af_np)
    st.caption(f"Sifat Penrose AA⁺A = A: {'✅' if cond_ok else '⚠️'}" + (" · A⁺ = A⁻¹ karena A persegi dan invertibel" if m_ == n_ and r_tol == n_ else ""))
    xs_ = Aplus @ np.array(b_, float)
    st.latex(rf"\mathbf{{x}}=A^+\mathbf{{b}}={np_vec_latex(xs_, 4)}")
    st.caption("Solusi A⁺b adalah solusi norma minimum (sama dengan Tugas 3)." if n_ > r_tol or m_ != n_ else "Karena A invertibel, A⁺b = A⁻¹b = solusi tunggal.")
    st.markdown("#### c) Sparsitas")
    nnz = int(np.count_nonzero(Af_np))
    dens = nnz / (m_ * n_)
    c1, c2, c3 = st.columns(3)
    c1.metric("entri tak-nol (nnz)", nnz)
    c2.metric("kepadatan", f"{dens:.0%}")
    c3.metric("sparsitas", f"{1-dens:.0%}")
    stor = sparse_storage(m_, n_, nnz)
    S_csr = sps.csr_matrix(Af_np)
    st.table(
        pd.DataFrame(
            {
                "format": ["Dense (m·n)", "COO (3·nnz)", "CSR (2·nnz + m + 1)", "CSC (2·nnz + n + 1)"],
                "jumlah bilangan tersimpan": [stor["dense"], stor["coo"], stor["csr"], stor["csc"]],
            }
        ).set_index("format")
    )
    st.caption(f"CSR SciPy: data={S_csr.data.tolist()}, indices={S_csr.indices.tolist()}, indptr={S_csr.indptr.tolist()}")
    return nnz


with tabs[8]:
    st.header("Tugas 7 · LU, pivot nol, SVD, pseudoinvers, sparsitas")
    render_task7(A_in, b_in, "Matriks utama A", "main")
    if has_variant:
        render_task7(A_k, b_k, f"Varian pembanding (baris {', '.join(rows_sel)})", "var")
    st.subheader("Pembahasan ukuran penyimpanan sparse")
    st.markdown(
        "Pada ukuran 4×4 format sparse **tidak menghemat memori** (CSR menyimpan lebih banyak bilangan daripada format penuh) "
        "karena ada overhead indeks. Hematnya baru terasa pada jaringan besar: tiap simpul hanya terhubung ke beberapa pipa, "
        "sehingga jumlah entri tak-nol tumbuh **linear** (≈ c·N), sedangkan matriks penuh tumbuh **kuadratik** (N²). "
        "Inilah alasan solver jaringan pipa/AI berskala besar memakai sparse matrix [1]."
    )
    cN = st.slider("Entri tak-nol per baris (c)", 2, 6, 2, key="c_nnz")
    Ns = np.unique(np.logspace(np.log10(4), 3, 40).astype(int))
    fig, ax = small_fig(7, 3.2)
    ax.loglog(Ns, Ns**2, color=RED, label="Dense N²")
    ax.loglog(Ns, 2 * cN * Ns + Ns + 1, color=TEAL, label=f"CSR (c={cN})")
    ax.loglog(Ns, 3 * cN * Ns, color=ORANGE, label=f"COO (c={cN})")
    ax.set_xlabel("ukuran matriks N (N×N)")
    ax.set_ylabel("bilangan tersimpan")
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    cross = next((N for N in range(2, 10000) if 2 * cN * N + N + 1 < N * N), None)
    st.caption(f"Dengan c = {cN}, CSR mulai lebih hemat daripada dense pada N ≥ {cross}. Untuk N = 1000: dense = 1.000.000 bilangan, CSR ≈ {2*cN*1000+1001:,}.".replace(",", "."))

st.divider()
st.caption("Semua langkah manual dihitung dengan pecahan eksak (Python `fractions`); NumPy/SciPy dipakai sebagai pemeriksa dan untuk bagian numerik (SVD, nilai eigen kompleks).")