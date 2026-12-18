import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
HERE = Path(__file__).parent
OUT = HERE / "figures" / LANG
CACHE = HERE / "results.npz"

LABELS = {
    "en": {
        "greedy": "greedy",
        "eps": r"$\varepsilon$-greedy",
        "ts": "Thompson",
        "round": r"round $t$",
        "arm": "arm",
        "post_y": "posterior mean",
        "regret": r"regret $R(t)$",
        "mean_regret": r"$\bar R_M(t)$",
        "delta": r"gap $\Delta$",
        "regret_T": r"$\bar R_M(T)$",
        "lower": r"lower bound $\Delta$",
        "n1": r"$\bar N_{1,M}(T)$",
    },
    "uk": {
        "greedy": "жадібний",
        "eps": r"$\varepsilon$-жадібний",
        "ts": "Томпсон",
        "round": r"раунд $t$",
        "arm": "ручка",
        "post_y": "апостеріорне середнє",
        "regret": r"втрати $R(t)$",
        "mean_regret": r"$\bar R_M(t)$",
        "delta": r"розрив $\Delta$",
        "regret_T": r"$\bar R_M(T)$",
        "lower": r"нижня межа $\Delta$",
        "n1": r"$\bar N_{1,M}(T)$",
    },
}
L = LABELS[LANG]

SIGMA2 = 1.0
M0 = 0.0
TAU2 = 1.0
EPS = 0.1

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


def pure_greedy(theta, T, rng):
    theta = np.asarray(theta, dtype=float)
    K = len(theta)
    arms = np.zeros(T, dtype=int)
    rewards = np.zeros(T)
    counts = np.zeros(K, dtype=int)
    means = np.zeros(K)
    for t in range(T):
        a = t if t < K else int(np.argmax(means))
        x = rng.normal(theta[a], np.sqrt(SIGMA2))
        arms[t], rewards[t] = a, x
        counts[a] += 1
        means[a] += (x - means[a]) / counts[a]
    return {"arms": arms, "rewards": rewards, "counts": counts}


def epsilon_greedy(theta, T, rng, eps=EPS):
    theta = np.asarray(theta, dtype=float)
    K = len(theta)
    arms = np.zeros(T, dtype=int)
    rewards = np.zeros(T)
    counts = np.zeros(K, dtype=int)
    means = np.zeros(K)
    for t in range(T):
        if t < K:
            a = t
        elif rng.random() < eps:
            a = int(rng.integers(K))
        else:
            a = int(np.argmax(means))
        x = rng.normal(theta[a], np.sqrt(SIGMA2))
        arms[t], rewards[t] = a, x
        counts[a] += 1
        means[a] += (x - means[a]) / counts[a]
    return {"arms": arms, "rewards": rewards, "counts": counts}


def thompson(theta, T, rng):
    theta = np.asarray(theta, dtype=float)
    K = len(theta)
    arms = np.zeros(T, dtype=int)
    rewards = np.zeros(T)
    counts = np.zeros(K, dtype=int)
    m = np.full(K, M0)
    v = np.full(K, TAU2)
    m_hist = np.zeros((T, K))
    v_hist = np.zeros((T, K))
    for t in range(T):
        if t < K:
            a = t
        else:
            a = int(np.argmax(rng.normal(m, np.sqrt(v))))
        x = rng.normal(theta[a], np.sqrt(SIGMA2))
        arms[t], rewards[t] = a, x
        counts[a] += 1
        m_new = (v[a] * x + SIGMA2 * m[a]) / (v[a] + SIGMA2)
        v_new = SIGMA2 * v[a] / (v[a] + SIGMA2)
        m[a], v[a] = m_new, v_new
        m_hist[t], v_hist[t] = m, v
    return {"arms": arms, "rewards": rewards, "counts": counts, "m_hist": m_hist, "v_hist": v_hist}


ALGS = [("greedy", pure_greedy), ("eps", epsilon_greedy), ("ts", thompson)]
DELTAS = np.array([0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60,
                   0.80, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 5.00])
HORIZONS = [250, 1000]


def compute():
    res = {}
    theta = np.array([0.0, 0.3])
    T, M = 1000, 1000
    for key, f in ALGS:
        rng = np.random.default_rng(2026)
        R_sum, D_sum, N1_sum = np.zeros(T), 0.0, 0
        for _ in range(M):
            r = f(theta, T, rng)
            R_sum += np.cumsum(theta.max() - theta[r["arms"]])
            D_sum += T * theta.max() - r["rewards"].sum()
            N1_sum += r["counts"][0]
        res[f"R43_{key}"] = R_sum / M
        res[f"D43_{key}"] = np.array(D_sum / M)
        res[f"N43_{key}"] = np.array(N1_sum / M)
    for key, f in [("ts", thompson), ("eps", epsilon_greedy)]:
        for T5 in HORIZONS:
            rng = np.random.default_rng(67)
            R_avg = np.zeros(len(DELTAS))
            N1_avg = np.zeros(len(DELTAS))
            for k, d in enumerate(DELTAS):
                th = np.array([0.0, d])
                for _ in range(1200):
                    r = f(th, T5, rng)
                    R_avg[k] += T5 * th.max() - th[r["arms"]].sum()
                    N1_avg[k] += r["counts"][0]
            res[f"R5_{key}_{T5}"] = R_avg / 1200
            res[f"N5_{key}_{T5}"] = N1_avg / 1200
            print(f"done {key} T={T5}", flush=True)
    np.savez(CACHE, **res)
    return res


def fig_single_run():
    theta = [0.0, 0.3]
    T = 300
    runs = {k: f(theta, T, np.random.default_rng(67)) for k, f in ALGS}
    rounds = np.arange(1, T + 1)
    th = np.array(theta)

    fig, axes = plt.subplots(3, 1, figsize=(6.4, 3.8), sharex=True)
    for ax, (k, _) in zip(axes, ALGS):
        ax.scatter(rounds, runs[k]["arms"] + 1, s=3)
        ax.set_yticks([1, 2])
        ax.set_ylim(0.5, 2.5)
        ax.set_ylabel(L["arm"])
        ax.set_title(L[k], fontsize=9, loc="left")
    axes[-1].set_xlabel(L["round"])
    fig.tight_layout()
    fig.savefig(OUT / "arms.pdf")

    r = runs["ts"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for a, c in zip(range(2), ["C0", "C1"]):
        m = r["m_hist"][:, a]
        s = np.sqrt(r["v_hist"][:, a])
        ax.plot(rounds, m, color=c, lw=1.2, label=rf"$m_{{{a + 1},t}}$")
        ax.fill_between(rounds, m - 2 * s, m + 2 * s, color=c, alpha=0.2)
        ax.axhline(theta[a], color=c, ls="--", lw=0.9, label=rf"$\theta_{a + 1}={theta[a]}$")
    ax.set_xlabel(L["round"])
    ax.set_ylabel(L["post_y"])
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "posterior.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for k, _ in ALGS:
        R = np.cumsum(th.max() - th[runs[k]["arms"]])
        ax.plot(rounds, R, lw=1.4, label=f"{L[k]}, $R(T)={R[-1]:.1f}$")
    ax.set_xlabel(L["round"])
    ax.set_ylabel(L["regret"])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "regret_single.pdf")
    for k, _ in ALGS:
        print(k, "single-run R(300) =", round(float(np.sum(th.max() - th[runs[k]["arms"]])), 2),
              "counts", runs[k]["counts"])


def fig_mean_regret(res):
    rounds = np.arange(1, 1001)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for k, _ in ALGS:
        ax.plot(rounds, res[f"R43_{k}"], lw=1.4, label=L[k])
    ax.set_xlabel(L["round"])
    ax.set_ylabel(L["mean_regret"])
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "regret_mean.pdf")


def fig_sweep(res):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), sharey=False)
    for ax, T5 in zip(axes, HORIZONS):
        for k in ("ts", "eps"):
            ax.plot(DELTAS, res[f"R5_{k}_{T5}"], marker="o", ms=3, lw=1.3, label=L[k])
        ax.plot(DELTAS, DELTAS, "k--", lw=0.9, label=L["lower"])
        ax.set_title(rf"$T={T5}$", fontsize=10)
        ax.set_xlabel(L["delta"])
        ax.set_ylabel(L["regret_T"])
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sweep_regret.pdf")

    pos = DELTAS > 0
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    for ax, T5 in zip(axes, HORIZONS):
        for k in ("ts", "eps"):
            ax.plot(DELTAS[pos], res[f"N5_{k}_{T5}"][pos], marker="o", ms=3, lw=1.3, label=L[k])
        ax.set_yscale("log")
        ax.set_title(rf"$T={T5}$", fontsize=10)
        ax.set_xlabel(L["delta"])
        ax.set_ylabel(L["n1"])
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sweep_n1.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(np.load(CACHE)) if CACHE.exists() else compute()
    for k, _ in ALGS:
        print(k, "R_M(1000) =", round(float(res[f"R43_{k}"][-1]), 2),
              "D_M =", round(float(res[f"D43_{k}"]), 2), "N1 =", round(float(res[f"N43_{k}"]), 1))
    print("T,Delta,R_ts,N1_ts,R_eps,N1_eps")
    for T5 in HORIZONS:
        for i, d in enumerate(DELTAS):
            print(f"{T5},{d},{res[f'R5_ts_{T5}'][i]:.2f},{res[f'N5_ts_{T5}'][i]:.1f},"
                  f"{res[f'R5_eps_{T5}'][i]:.2f},{res[f'N5_eps_{T5}'][i]:.1f}")
    fig_single_run()
    fig_mean_regret(res)
    fig_sweep(res)
