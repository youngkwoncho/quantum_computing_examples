"""Temperature-field phase diagram of vortex lines pinned by columnar defects.

Companion to bose_glass_columnar.py (same lattice boson model, same ED). That script
scans the pinning depth V/t at fixed temperature; here V/t is turned into a temperature.

In the Nelson-Vinokur mapping the superconductor's temperature T plays the role of hbar
for the 2D bosons. Raising T does two things (qualitative model, not a fit to a material):
    hopping between columns (a thermally activated kink):  t(T) = t_inf * exp(-T0 / T)
    effective pinning depth (thermal smearing of the line): V(T) = U0 * exp(-(T / T_dp)^2)
With T0 = T_dp (both scale as sqrt(line tension * U0)) and U0 = t_inf, in tau = T / T_dp:
    V / t = exp(1/tau - tau^2)
so tau = 0.4 is deep pinning (V/t = 10) and tau = 1.6 is a nearly free vortex liquid (V/t = 0.14).

Computed (classical exact diagonalization, disorder averaged):
  1. 4x4 torus, 4 columns, N_v = 1..7 (B/B_phi = 0.25..1.75): superfluid stiffness
     rho_s = 1 / tilt modulus, and the charge gap (vortex compressibility), on a T grid.
  2. Finite-size check at B/B_phi = 0.5 (4x4, 6x4, 8x4) and B = B_phi (4x4, 6x4):
     in the vortex liquid rho_s does not depend on size; in the Bose glass it falls with
     size (localization). Where the curves split estimates the Bose-glass temperature T_BG.
Saves bose_glass_temperature.png next to this script.
"""
import time
from math import comb
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

T_HOP, BG, TH = 1.0, 0.25, 0.3
TAU = np.round(np.linspace(0.4, 1.6, 25), 3)            # T / T_dp
VT = np.exp(1 / TAU - TAU ** 2)                          # V / t at each temperature


def lattice(Lx, Ly):
    idx = lambda x, y: x + Lx * y
    bonds = []
    for y in range(Ly):
        for x in range(Lx):
            bonds.append((idx((x + 1) % Lx, y), idx(x, y), 1))
            bonds.append((idx(x, (y + 1) % Ly), idx(x, y), 0))
    return bonds


def sector(Ns, N):
    from itertools import combinations
    return np.array(sorted(sum(1 << i for i in c) for c in combinations(range(Ns), N)), dtype=np.int64)


def K_sector(Ns, N, bonds, Lx, theta):
    states = sector(Ns, N)
    phi = theta / Lx
    rows, cols, vals = [], [], []
    ar = np.arange(len(states))
    for i, j, dx in bonds:
        for a, b, ph in ((i, j, phi * dx), (j, i, -phi * dx)):
            m = ((states >> b) & 1).astype(bool) & ~((states >> a) & 1).astype(bool)
            s2 = states[m] ^ ((1 << a) | (1 << b))
            rows.append(np.searchsorted(states, s2)); cols.append(ar[m])
            vals.append(np.full(m.sum(), -T_HOP * np.exp(1j * ph)))
    D = len(states)
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))
    occ = ((states[:, None] >> np.arange(Ns)) & 1).astype(float)
    return K, occ


def ground(K, occ, eps):
    H = K + sp.diags(occ @ eps)
    if H.shape[0] <= 200:
        return eigh(H.toarray(), eigvals_only=True)[0]
    return eigsh(H, k=1, which="SA", tol=1e-9)[0][0]


def eps_of(Ns, Nd, V, seed):
    rng = np.random.default_rng(seed)
    defects = rng.choice(Ns, Nd, replace=False)
    eps = rng.uniform(-BG, BG, Ns)
    eps[defects] -= V * rng.uniform(0.8, 1.2, Nd)
    return eps


def stiffness(Lx, Ly, N, V_list, real):
    """Disorder-averaged rho_s = 2 dE / theta^2 * Lx / Ly; also returns the clean-pin V=0 value."""
    Ns, Nd = Lx * Ly, Lx * Ly // 4
    b = lattice(Lx, Ly)
    K0, K1 = K_sector(Ns, N, b, Lx, 0.0), K_sector(Ns, N, b, Lx, TH)
    out = np.zeros((len(V_list), real))
    for a, V in enumerate(V_list):
        for r in range(real):
            e = eps_of(Ns, Nd, V, 100 + r)
            out[a, r] = 2 * (ground(*K1, e) - ground(*K0, e)) / TH ** 2 * Lx / Ly
    return out.mean(1), out.std(1) / np.sqrt(real)


# ---------------- 1. T-B phase diagram on the 4x4 torus ----------------
t0 = time.time()
LX, LY, NS, ND, REAL = 4, 4, 16, 4, 30
b44 = lattice(LX, LY)
K0 = {N: K_sector(NS, N, b44, LX, 0.0) for N in range(1, 9)}
K1 = {N: K_sector(NS, N, b44, LX, TH) for N in range(1, 8)}
Vs = np.concatenate([[0.0], VT])                         # index 0: no pinning, the reference
E0 = np.zeros((len(Vs), REAL, 9)); ET = np.zeros((len(Vs), REAL, 9))
for a, V in enumerate(Vs):
    for r in range(REAL):
        e = eps_of(NS, ND, V, 100 + r)
        for N in range(1, 9):
            E0[a, r, N] = ground(*K0[N], e)
            if N <= 7:
                ET[a, r, N] = ground(*K1[N], e)
rho = (2 * (ET[:, :, 1:8] - E0[:, :, 1:8]) / TH ** 2).mean(1)          # (V, N=1..7)
frac = rho[1:] / rho[0]                                                 # (T, N)
gap = (E0[:, :, 2:9] + E0[:, :, 0:7] - 2 * E0[:, :, 1:8]).mean(1)[1:]   # (T, N)
BB = np.arange(1, 8) / ND
print(f"[4x4 T-B diagram] {len(TAU)} temperatures x {REAL} disorders x 8 sectors in {time.time() - t0:.0f}s")
for N in (2, 4, 6):
    i_lo, i_hi = 0, len(TAU) - 1
    print(f"  B/B_phi = {N / ND:.2f}: rho_s/rho_s(free) = {frac[i_lo, N - 1]:.3f} at T/T_dp = {TAU[i_lo]}"
          f", {frac[i_hi, N - 1]:.2f} at {TAU[i_hi]};  gap {gap[i_lo, N - 1]:.2f} -> {gap[i_hi, N - 1]:.2f}")

# ---------------- 2. finite-size check ----------------
t1 = time.time()
FS = {}
for (lx, ly, n, real) in ((4, 4, 2, 30), (6, 4, 3, 30), (8, 4, 4, 30), (4, 4, 4, 30), (6, 4, 6, 8)):
    ts = time.time()
    FS[(lx, ly, n)] = stiffness(lx, ly, n, VT, real)
    print(f"  {lx}x{ly}, N_v = {n} (B/B_phi = {n / (lx * ly // 4):.1f}, dim {comb(lx * ly, n):,}, "
          f"{real} disorders): {time.time() - ts:.0f}s")
print(f"[finite size] {time.time() - t1:.0f}s")


def t_split(curves):
    """Highest T at which the smaller system's rho_s exceeds the largest one's by > 3 combined sigma
    and by more than 10%: below it the stiffness falls with size (Bose glass)."""
    (ms, ss), (mb, sb) = curves[0], curves[-1]
    sep = (ms - mb > 3 * np.hypot(ss, sb)) & (ms - mb > 0.1 * ms)
    return TAU[np.where(sep)[0].max()] if sep.any() else None


T_BG = {0.5: t_split([FS[(4, 4, 2)], FS[(6, 4, 3)], FS[(8, 4, 4)]]),
        1.0: t_split([FS[(4, 4, 4)], FS[(6, 4, 6)]])}
for k, v in T_BG.items():
    print(f"  B/B_phi = {k}: rho_s falls with system size below T/T_dp = {v}")

# checks: the mapping is monotone; stiffness rises with T; Mott gap at B = B_phi grows on cooling;
# at the lowest T the largest system is stiffer-less than the smallest (localization)
ok = (np.all(np.diff(VT) < 0) and frac[0, 1] < frac[-1, 1] and gap[0, 3] > 2 * gap[-1, 3]
      and all(v is not None for v in T_BG.values()))
print("PASS" if ok else "FAIL", "(monotone mapping, rho_s rises with T, Mott gap opens on cooling, size dependence at low T)")

# ======================= figure =======================
import sys; sys.path.insert(0, str(Path(__file__).parent))
from _style import *
from matplotlib.patches import Rectangle

fig = plt.figure(figsize=(17, 11))
gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3, top=0.91)
suptitle(fig, "Bose glass vs temperature and field: columnar pins, 4×4…8×4 exact diagonalization")

# (a) structure: low T pinned lines vs high T wandering lines
ax = fig.add_subplot(gs[0, 0]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.6, 6.4)
rng = np.random.default_rng(1)
z = np.linspace(0, 5, 80)
for x0, lab, hot in ((2.5, "low T  (T < T_BG)\nlines sit in columns:\nBose glass", False),
                     (7.5, "high T  (T > T_BG)\nlines wander between columns:\nvortex liquid", True)):
    for dx in (-1.4, 0, 1.4):
        ax.add_patch(Rectangle((x0 + dx - 0.12, 0), 0.24, 5, fc="#c9c8c3", ec="none"))
    for k, dx in enumerate((-1.4, 0, 1.4)):
        w = np.cumsum(rng.normal(0, 0.09 if hot else 0.012, z.size)); w -= w[0]
        if hot:
            w += 0.7 * np.sin(z * (1.1 + 0.4 * k) + k)
        ax.plot(x0 + dx + w, z, color=ORANGE if hot else VIOLET, lw=2.2)
    ax.text(x0, -0.55, lab, ha="center", va="top", fontsize=9, color=INK)
ax.annotate("", xy=(0.25, 5.2), xytext=(0.25, 0.2), arrowprops=dict(arrowstyle="-|>", color=INK))
ax.text(0.45, 5.35, "B ∥ z  ≡ imaginary time", fontsize=9, color=MUTED, va="bottom")
ax.set_title("Structure: what temperature does to the lines")

# (b) mapping T -> V/t
ax = fig.add_subplot(gs[0, 1])
tf = np.linspace(0.35, 1.7, 200)
ax.semilogy(tf, np.exp(1 / tf - tf ** 2), color=INK, lw=2, label="V/t = exp(T_dp/T − T²/T_dp²)")
ax.semilogy(tf, np.exp(-tf ** 2), color=VIOLET, lw=1.6, ls="--", label="pinning V(T)/U₀")
ax.semilogy(tf, np.exp(-1 / tf), color=ORANGE, lw=1.6, ls=":", label="hopping t(T)/t∞")
ax.plot(TAU, VT, "o", color=INK, ms=4, label="temperatures computed")
ax.set_xlabel("temperature T / T_dp"); ax.set_ylabel("dimensionless")
ax.set_ylim(5e-2, 30); ax.legend(loc="upper right", fontsize=8.5)
ax.set_title("Model: temperature → pinning depth V/t")

# (c) T-B phase diagram
ax = fig.add_subplot(gs[0, 2])
ax.grid(False)
im = ax.pcolormesh(BB, TAU, frac, cmap="Blues", vmin=0, vmax=1, shading="nearest")
cs = ax.contour(BB, TAU, frac, levels=[0.2], colors=[ORANGE], linewidths=2)
ax.axvline(1.0, color=MAGENTA, ls="--", lw=1.4)
for k, v in T_BG.items():
    ax.plot(k, v, "D", color=YELLOW, mec=INK, ms=9, zorder=5)
ax.plot([], [], color=ORANGE, lw=2, label="ρ_s = 0.2 ρ_s(free)  (4×4 crossover)")
ax.plot([], [], "D", color=YELLOW, mec=INK, label="T_BG from finite-size split")
ax.plot([], [], "--", color=MAGENTA, label="matching field B = B_φ")
ax.text(0.3, 1.05, "vortex liquid", color="white", fontsize=11, fontweight="bold")
ax.text(0.3, 0.53, "Bose glass", color=INK, fontsize=11, fontweight="bold")
ax.set_xlabel("B / B_φ  (vortices per column)"); ax.set_ylabel("temperature T / T_dp")
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, frameon=True)
fig.colorbar(im, ax=ax, label="stiffness ρ_s / ρ_s(no pins)  ∝ 1/c₄₄")
ax.set_title("Phase diagram in (B, T)")

# (d) stiffness vs T at three fields
ax = fig.add_subplot(gs[1, 0])
for N, col in ((2, VIOLET), (4, AQUA), (6, MAGENTA)):
    ax.plot(TAU, frac[:, N - 1], "o-", color=col, ms=4, lw=1.8, label=f"B/B_φ = {N / ND:g}")
ax.set_xlabel("temperature T / T_dp"); ax.set_ylabel("ρ_s / ρ_s(no pins)")
ax.legend(loc="lower right"); ax.set_title("Tilt stiffness switches on with temperature (4×4)")

# (e) charge gap vs T
ax = fig.add_subplot(gs[1, 1])
for N, col in ((2, VIOLET), (4, AQUA), (6, MAGENTA)):
    ax.plot(TAU, gap[:, N - 1], "o-", color=col, ms=4, lw=1.8, label=f"B/B_φ = {N / ND:g}")
ax.set_xlabel("temperature T / T_dp"); ax.set_ylabel("charge gap E(N+1)+E(N−1)−2E(N)  (t)")
ax.set_yscale("log"); ax.legend(loc="upper right")
ax.set_title("Mott gap only at B = B_φ, opening on cooling")

# (f) finite size
ax = fig.add_subplot(gs[1, 2])
for key, col, mk, lab in (((4, 4, 2), VIOLET, "o", "4×4, B/B_φ=0.5"), ((6, 4, 3), VIOLET, "s", "6×4, B/B_φ=0.5"),
                          ((8, 4, 4), VIOLET, "^", "8×4, B/B_φ=0.5"),
                          ((4, 4, 4), AQUA, "o", "4×4, B/B_φ=1"), ((6, 4, 6), AQUA, "s", "6×4, B/B_φ=1")):
    m, s = FS[key]
    ls = "-" if key[0] == 4 else ("--" if key[0] == 6 else ":")
    ax.errorbar(TAU, m, yerr=s, fmt=mk + ls, color=col, ms=4, lw=1.4, capsize=0, label=lab)
for k, v in T_BG.items():
    ax.axvline(v, color=VIOLET if k == 0.5 else AQUA, lw=1, alpha=0.6)
ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
ax.set_xlabel("temperature T / T_dp"); ax.set_ylabel("superfluid stiffness ρ_s (t)")
ax.legend(loc="lower right", fontsize=8); ax.set_title("Finite size: ρ_s falls with size below T_BG")

out = Path(__file__).parent / "bose_glass_temperature.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved", out.name)
