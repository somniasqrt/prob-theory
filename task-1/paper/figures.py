from math import comb
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
OUT = Path(__file__).parent / "figures" / LANG

LABELS = {
    "en": {
        "mc_y": "Empirical ensemble accuracy",
        "g_x": r"single-classifier accuracy $p$",
        "het_m1": "Model 1 ($q=0.4$)",
        "het_m2": "Model 2 ($q=0.1$)",
        "het_ind": r"independent, $G_{11}(0.6)$",
        "het_x": r"heterogeneity $d=p_0-p_1$",
        "het_y": r"ensemble accuracy $A$",
    },
    "uk": {
        "mc_y": "Емпірична точність ансамблю",
        "g_x": r"точність одного класифікатора $p$",
        "het_m1": "Модель 1 ($q=0.4$)",
        "het_m2": "Модель 2 ($q=0.1$)",
        "het_ind": r"незалежна модель, $G_{11}(0.6)$",
        "het_x": r"неоднорідність $d=p_0-p_1$",
        "het_y": r"точність ансамблю $A$",
    },
}
L = LABELS[LANG]
SEED = 67
N_CLF = 11
P = 0.6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.6,
    "figure.dpi": 150,
})


def G(n, p):
    p = np.asarray(p, dtype=float)
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def ensemble_accuracy(rng, n_objects, p=P, n_clf=N_CLF):
    y_true = rng.integers(0, 2, n_objects)
    correct = rng.random((n_objects, n_clf)) < p
    preds = np.where(correct, y_true[:, None], 1 - y_true[:, None])
    majority = (preds.sum(axis=1) > n_clf // 2).astype(int)
    return (majority == y_true).mean()


def fig_monte_carlo():
    rng = np.random.default_rng(SEED)
    sizes = [100, 1000, 10000]
    data = [[ensemble_accuracy(rng, n) for _ in range(300)] for n in sizes]
    for n, d in zip(sizes, data):
        print(f"N={n}: mean={np.mean(d):.4f} sd={np.std(d, ddof=1):.4f}")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.boxplot(data, tick_labels=[f"$N={n}$" for n in sizes], widths=0.45,
               medianprops={"color": "C0"}, flierprops={"markersize": 3})
    ax.axhline(G(N_CLF, P), color="C3", ls="--", lw=1.2, label=rf"$G_{{11}}(0.6)\approx{G(N_CLF, P):.4f}$")
    ax.set_ylabel(L["mc_y"])
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "monte_carlo.pdf")


def fig_G():
    p = np.linspace(0, 1, 500)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for n in [1, 3, 11, 51]:
        ax.plot(p, G(n, p), lw=1.4, label=rf"$n={n}$")
    ax.axvline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel(L["g_x"])
    ax.set_ylabel(r"$G_n(p)$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "G_n.pdf")


def fig_heterogeneity():
    pbar = 0.6
    d = np.linspace(0, 0.5, 400)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for q, label in [(0.4, L["het_m1"]), (0.1, L["het_m2"])]:
        p0, p1 = pbar + q * d, pbar - (1 - q) * d
        ax.plot(d, (1 - q) * G(N_CLF, p0) + q * G(N_CLF, p1), lw=1.4, label=label)
    ax.axhline(G(N_CLF, pbar), color="gray", lw=1, ls="--", label=L["het_ind"])
    ax.axvline(0.25, color="C1", lw=0.8, ls=":")
    ax.set_xlabel(L["het_x"])
    ax.set_ylabel(L["het_y"])
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "heterogeneity.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_monte_carlo()
    fig_G()
    fig_heterogeneity()
