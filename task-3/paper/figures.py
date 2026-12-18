import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
OUT = Path(__file__).parent / "figures" / LANG

LABELS = {
    "en": {
        "dens_x": r"weekly study time $y$, hours",
        "dens_y": "density",
        "dens_T": r"all users, $f_T$",
        "dens_S": r"survey respondents, $f_S$",
        "mse_x": r"sample size $n$",
        "mse_naive": "naive (exact)",
        "mse_iw": "IW (exact)",
        "mse_sn": r"SN, $V_{\mathrm{SN}}/n$ (asymptotic)",
        "mse_mc": "Monte Carlo",
        "err_x": r"error $\hat\mu-\mu_T$",
        "err_y": "density",
    },
    "uk": {
        "dens_x": r"години навчання за тиждень $y$",
        "dens_y": "щільність",
        "dens_T": r"усі користувачі, $f_T$",
        "dens_S": r"учасники опитування, $f_S$",
        "mse_x": r"обсяг вибірки $n$",
        "mse_naive": "наївна (точно)",
        "mse_iw": "IW (точно)",
        "mse_sn": r"SN, $V_{\mathrm{SN}}/n$ (асимптотично)",
        "mse_mc": "Монте-Карло",
        "err_x": r"похибка $\hat\mu-\mu_T$",
        "err_y": "щільність",
    },
}
L = LABELS[LANG]

P = np.array([0.50, 0.35, 0.15])
R = np.array([0.05, 0.25, 0.70])
LAM = np.array([1 / 2, 1 / 3, 1 / 4])
SEED = 67
NS = [20, 100, 500]
M = 100_000
BATCH = 2000

MU_K = 1 / LAM
SIGMA2_K = 1 / LAM**2
MU_T = np.sum(P * MU_K)
MU_S = np.sum(R * MU_K)
V_NAIVE = np.sum(R * (SIGMA2_K + MU_K**2)) - MU_S**2
V_IW = np.sum(P**2 / R * (SIGMA2_K + MU_K**2)) - MU_T**2
V_SN = np.sum(P**2 / R * (SIGMA2_K + (MU_K - MU_T) ** 2))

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


def sample(shape, rng):
    X = rng.choice(3, size=shape, p=R)
    Y = rng.exponential(1 / LAM[X])
    return X, Y


def estimates(X, Y):
    w = (P / R)[X]
    return {
        "naive": Y.mean(axis=-1),
        "IW": (w * Y).mean(axis=-1),
        "SN": (w * Y).sum(axis=-1) / w.sum(axis=-1),
    }


def monte_carlo():
    rng = np.random.default_rng(SEED)
    res = {}
    for n in NS:
        parts = {k: [] for k in ("naive", "IW", "SN")}
        for _ in range(M // BATCH):
            for k, v in estimates(*sample((BATCH, n), rng)).items():
                parts[k].append(v)
        res[n] = {k: np.concatenate(v) for k, v in parts.items()}
    return res


def fig_densities():
    y = np.linspace(0, 16, 400)
    dens = lambda w: np.sum(w[:, None] * LAM[:, None] * np.exp(-LAM[:, None] * y), axis=0)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(y, dens(P), lw=1.5, label=L["dens_T"])
    ax.plot(y, dens(R), lw=1.5, label=L["dens_S"])
    ax.axvline(MU_T, color="C0", ls="--", lw=0.9)
    ax.axvline(MU_S, color="C1", ls="--", lw=0.9)
    ax.set_xlabel(L["dens_x"])
    ax.set_ylabel(L["dens_y"])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "densities.pdf")


def fig_mse(res):
    n = np.arange(5, 601)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(n, V_NAIVE / n + (MU_S - MU_T) ** 2, lw=1.5, label=L["mse_naive"])
    ax.plot(n, V_IW / n, lw=1.5, label=L["mse_iw"])
    ax.plot(n, V_SN / n, lw=1.5, ls="--", label=L["mse_sn"])
    for k, c in zip(("naive", "IW", "SN"), ("C0", "C1", "C2")):
        mse = [np.mean((res[m][k] - MU_T) ** 2) for m in NS]
        ax.plot(NS, mse, "o", color=c, ms=5, mfc="white", mew=1.4)
    ax.plot([], [], "o", color="gray", mfc="white", mew=1.4, label=L["mse_mc"])
    nstar = V_IW - V_NAIVE
    ax.axvline(nstar, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(L["mse_x"])
    ax.set_ylabel("MSE")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "mse.pdf")


def fig_errors(res):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, n in zip(axes, NS):
        errs = {k: v - MU_T for k, v in res[n].items()}
        allv = np.concatenate(list(errs.values()))
        bins = np.linspace(np.quantile(allv, 0.001), np.quantile(allv, 0.999), 100)
        for k, e in errs.items():
            ax.hist(e, bins=bins, density=True, histtype="step", lw=1.3, label=k)
        ax.axvline(0, color="black", lw=0.9, ls="--")
        ax.set_title(rf"$n={n}$")
        ax.set_xlabel(L["err_x"])
    axes[0].set_ylabel(L["err_y"])
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "errors.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = monte_carlo()
    print("n,est,mean,var,bias,mse")
    for n in NS:
        for k, e in res[n].items():
            m = e.mean()
            print(f"{n},{k},{m:.4f},{np.mean((e - m) ** 2):.4f},{m - MU_T:+.4f},{np.mean((e - MU_T) ** 2):.4f}")
    print(f"V_naive={V_NAIVE:.4f} V_IW={V_IW:.4f} V_SN={V_SN:.4f} n*={V_IW - V_NAIVE:.4f}")
    fig_densities()
    fig_mse(res)
    fig_errors(res)
