# %% [2.2]
from scipy.stats import norm
import numpy as np

norm.cdf((0.3 - (-0.2)) / np.sqrt(0.2 + 0.3))

# %% [3.1]
import numpy as np

SIGMA2 = 1.0
M0 = 0.0
TAU2 = 1.0
EPS = 0.1

def pure_greedy(theta, T, rng):
    theta = np.asarray(theta, dtype=float)
    K = len(theta)
    arms = np.zeros(T, dtype=int)
    rewards = np.zeros(T)
    counts = np.zeros(K, dtype=int)
    means = np.zeros(K)

    for t in range(T):
        if t < K:
            a = t
        else:
            a = int(np.argmax(means))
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
            samples = rng.normal(m, np.sqrt(v))
            a = int(np.argmax(samples))
        x = rng.normal(theta[a], np.sqrt(SIGMA2))
        arms[t], rewards[t] = a, x
        counts[a] += 1
        m_new = (v[a] * x + SIGMA2 * m[a]) / (v[a] + SIGMA2)
        v_new = SIGMA2 * v[a] / (v[a] + SIGMA2)
        m[a], v[a] = m_new, v_new
        m_hist[t], v_hist[t] = m, v

    return {"arms": arms, "rewards": rewards, "counts": counts,
            "m_hist": m_hist, "v_hist": v_hist}


theta = [-0.3, 0.2, 0.7]
T = 100
SEED = 67
for f in (pure_greedy, epsilon_greedy, thompson):
    res = f(theta, T, np.random.default_rng(SEED))
    print(f"{f.__name__:15s} counts - {res['counts']}  перші 10 ручок -> {res['arms'][:10]}")

res = thompson(theta, T, np.random.default_rng(SEED))
for a in range(len(theta)):
    n = res["counts"][a]
    xbar = res["rewards"][res["arms"] == a].mean()
    m_n = (n * TAU2 * xbar + SIGMA2 * M0) / (n * TAU2 + SIGMA2)
    v_n = SIGMA2 * TAU2 / (n * TAU2 + SIGMA2)
    print(f"ручка {a}: m послідовно = {res['m_hist'][-1, a]:.6f}, за формулою = {m_n:.6f};"
          f" v = {res['v_hist'][-1, a]:.6f} vs {v_n:.6f}")



# %% [3.2]
import matplotlib.pyplot as plt

theta = [0.0, 0.3]
T = 300
SEED = 67
rounds = np.arange(1, T + 1)

algs = [("Жадібний", pure_greedy), ("епсілон-жадібний", epsilon_greedy), ("Томпсон", thompson)]
runs = {name: f(theta, T, np.random.default_rng(SEED)) for name, f in algs}

fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for ax, (name, _) in zip(axes, algs):
    ax.scatter(rounds, runs[name]["arms"] + 1, s=6)
    ax.set_yticks([1, 2])
    ax.set_ylim(0.5, 2.5)
    ax.set_ylabel("ручка")
    ax.set_title(name)
axes[-1].set_xlabel("раунд t")
fig.suptitle(r"3.2(а) Обрані ручки, $\theta=(0,\ 0.3)$, $T=300$")
fig.tight_layout()
fig.savefig("fig_3_2a.png", dpi=150)
res = runs["Томпсон"]
fig, ax = plt.subplots(figsize=(10, 4.5))
for a, color in zip(range(2), ["tab:blue", "tab:orange"]):
    m = res["m_hist"][:, a]
    s = np.sqrt(res["v_hist"][:, a])
    ax.plot(rounds, m, color=color, label=rf"$m_{{{a+1},t}}$")
    ax.fill_between(rounds, m - 2 * s, m + 2 * s, color=color, alpha=0.2)
    ax.axhline(theta[a], color=color, linestyle="--", label=rf"$\theta_{a+1}={theta[a]}$")
ax.set_xlabel("раунд t")
ax.set_ylabel("апостеріорне середнє")
ax.set_title(r"3.2(б) Томпсон: $m_{a,t} \pm 2\sqrt{v_{a,t}}$")
ax.legend()
fig.tight_layout()
fig.savefig("fig_3_2b.png", dpi=150)
plt.show()

# %% [4.1]
theta_arr = np.array(theta)
best = theta_arr.max()

fig, ax = plt.subplots(figsize=(10, 4.5))
for name, _ in algs:
    gaps = best - theta_arr[runs[name]["arms"]]
    R = np.cumsum(gaps)
    ax.plot(rounds, R, label=f"{name}, R(T) = {R[-1]:.1f}")
ax.set_xlabel("раунд t")
ax.set_ylabel("R(t)")
ax.set_title(r"4.1 Накопичені втрати одного запуску, $\theta=(0,\ 0.3)$, $T=300$")
ax.legend()
fig.tight_layout()
fig.savefig("fig_4_1.png", dpi=150)
plt.show()


# %% [4.3]
theta = [0.0, 0.3]
T = 1000
M = 1000
SEED = 2026
theta_arr = np.array(theta)
best = theta_arr.max()
rounds = np.arange(1, T + 1)

R_mean = {}
for name, f in algs:
    rng = np.random.default_rng(SEED)
    R_sum = np.zeros(T)
    D_sum = 0.0
    N1_sum = 0
    for j in range(M):
        res = f(theta, T, rng)
        R_sum += np.cumsum(best - theta_arr[res["arms"]])
        D_sum += T * best - res["rewards"].sum()
        N1_sum += res["counts"][0]
    R_mean[name] = R_sum / M
    print(f"{name:12s} R_M(T) = {R_mean[name][-1]:7.2f}   D_M(T) = {D_sum / M:7.2f}   "
          f"середнє N_1(T) = {N1_sum / M:7.1f}")

fig, ax = plt.subplots(figsize=(10, 4.5))
for name, _ in algs:
    ax.plot(rounds, R_mean[name], label=name)
ax.set_xlabel("раунд t")
ax.set_ylabel(r"$\bar R_M(t)$")
ax.set_title(rf"4.3 Середні накопичені втрати, $\theta=(0,\ 0.3)$, $T={T}$, $M={M}$")
ax.legend()
fig.tight_layout()
fig.savefig("fig_4_3.png", dpi=150)
plt.show()


# %% [5.2]
# R5 N1_5 algs5 типу номер завдання щоб не плуталось з R_mean і всяким
SEED5 = 67
M5 = 1200
HORIZONS = [250, 1000]
DELTAS = np.array([0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60,
                   0.80, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 5.00])
algs5 = [("Томпсон", thompson), ("епсілон-жадібний", epsilon_greedy)]

R5 = {}
N1_5 = {}
for name, f in algs5:
    for T5 in HORIZONS:
        rng = np.random.default_rng(SEED5)
        R_avg = np.zeros(len(DELTAS))
        N1_avg = np.zeros(len(DELTAS))
        for k, d in enumerate(DELTAS):
            theta5 = np.array([0.0, d])
            for j in range(M5):
                res = f(theta5, T5, rng)
                R_avg[k] += T5 * theta5.max() - theta5[res["arms"]].sum()
                N1_avg[k] += res["counts"][0]
        R5[(name, T5)] = R_avg / M5
        N1_5[(name, T5)] = N1_avg / M5
        # тут вивів собі результат бо він рахується близько 2-3хв кожен запуск, 
        # але добре що REPL памʼятає інші блоки
        print(f"готово -> {name}, T = {T5}")


# %% [5.3]
print("T,Δ,R Томпсон,N1 Томпсон,R ε-жадібний,N1 ε-жадібний")
for T5 in HORIZONS:
    for k, d in enumerate(DELTAS):
        row = [T5, d,
               R5[("Томпсон", T5)][k].round(2), N1_5[("Томпсон", T5)][k].round(1),
               R5[("епсілон-жадібний", T5)][k].round(2), N1_5[("епсілон-жадібний", T5)][k].round(1)]
        print(",".join(str(x) for x in row))


print("Перевірка R = Δ * N1:")
for key in R5:
    print(key, np.allclose(R5[key], DELTAS * N1_5[key]))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, T5 in zip(axes, HORIZONS):
    for name, _ in algs5:
        ax.plot(DELTAS, R5[(name, T5)], marker="o", markersize=4, label=name)
    ax.plot(DELTAS, DELTAS, "k--", linewidth=1, label=r"нижня межа $\Delta$")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\bar R_M(T)$")
    ax.set_title(f"T = {T5}")
    ax.legend()
fig.suptitle(r"5.3 Оцінка $\mathbb{E}[R(T)]$ залежно від $\Delta$, $M=1200$")
fig.tight_layout()
fig.savefig("fig_5_3_regret.png", dpi=150)

pos = DELTAS > 0
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, T5 in zip(axes, HORIZONS):
    for name, _ in algs5:
        ax.plot(DELTAS[pos], N1_5[(name, T5)][pos], marker="o", markersize=4, label=name)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\bar N_{1,M}(T)$")
    ax.set_title(f"T = {T5}")
    ax.legend()
fig.suptitle(r"5.3 Середня кількість виборів гіршої ручки, $\Delta>0$")
fig.tight_layout()
fig.savefig("fig_5_3_N1.png", dpi=150)
plt.show()
