# %% [4.1]
import numpy as np
import matplotlib.pyplot as plt

P = np.array([0.50, 0.35, 0.15])
R = np.array([0.05, 0.25, 0.70])
LAM = np.array([1 / 2, 1 / 3, 1 / 4])
SEED = 67

MU_K = 1 / LAM
SIGMA2_K = 1 / LAM**2
MU_T = np.sum(P * MU_K)
MU_S = np.sum(R * MU_K)

def sample(shape, rng):
    X = rng.choice(3, size=shape, p=R)
    Y = rng.exponential(1 / LAM[X])
    return X, Y

def naive(Y):
    return Y.mean(axis=-1)

def iw(X, Y, p, r):
    w = (p / r)[X]
    return (w * Y).mean(axis=-1)

def sn(X, Y, p, r):
    w = (p / r)[X]
    return (w * Y).sum(axis=-1) / w.sum(axis=-1)

rng = np.random.default_rng(SEED)
X, Y = sample(100, rng)

print("k,емпірична частка,p_k,r_k")
for k in range(3):
    print(f"{k + 1},{np.mean(X == k):.2f},{P[k]},{R[k]}")

print(f"середнє ваг -> {np.mean((P / R)[X]):.4f}")
print(f"mu_T -> {MU_T:.4f}")
print(f"naive -> {naive(Y):.4f}")
print(f"IW -> {iw(X, Y, P, R):.4f}")
print(f"SN -> {sn(X, Y, P, R):.4f}")

# %% [4.2]
NS = [20, 100, 500]
M = 100_000
BATCH = 2000

rng = np.random.default_rng(SEED)
results = {}
for n in NS:
    est = {"naive": [], "IW": [], "SN": []}
    for _ in range(M // BATCH):
        X, Y = sample((BATCH, n), rng)
        est["naive"].append(naive(Y))
        est["IW"].append(iw(X, Y, P, R))
        est["SN"].append(sn(X, Y, P, R))
    results[n] = {name: np.concatenate(v) for name, v in est.items()}

V_NAIVE = np.sum(R * (SIGMA2_K + MU_K**2)) - MU_S**2
V_IW = np.sum(P**2 / R * (SIGMA2_K + MU_K**2)) - MU_T**2
V_SN = np.sum(P**2 / R * (SIGMA2_K + (MU_K - MU_T) ** 2))
print(f"V_naive -> {V_NAIVE:.4f}, V_IW -> {V_IW:.4f}, V_SN -> {V_SN:.4f}")

print("n,оцінка,mu_M,V_M,b_M,MSE_M,V_M+b_M^2,Var теор,MSE теор")
rows = []
for n in NS:
    for name, e in results[n].items():
        mu_M = e.mean()
        V_M = np.mean((e - mu_M) ** 2)
        b_M = mu_M - MU_T
        MSE_M = np.mean((e - MU_T) ** 2)
        if name == "naive":
            var_th = V_NAIVE / n
            mse_th = f"{var_th + (MU_S - MU_T) ** 2:.4f}"
        elif name == "IW":
            var_th = V_IW / n
            mse_th = f"{var_th:.4f}"
        else:
            var_th = V_SN / n
            mse_th = "-"
        print(f"{n},{name},{mu_M:.4f},{V_M:.4f},{b_M:.4f},{MSE_M:.4f},"
              f"{V_M + b_M**2:.4f},{var_th:.4f},{mse_th}")
        rows.append([n, name, f"{mu_M:.4f}", f"{V_M:.4f}", f"{b_M:+.4f}", f"{MSE_M:.4f}",
                     f"{V_M + b_M**2:.4f}", f"{var_th:.4f}", str(mse_th)])
# Спочатку написав ніби csv, але зрозумів що не дуже читабельно тож зробив ще таблицю
header = ["$n$", "оцінка", r"$\mu_M$", r"$\hat V_M$", r"$\hat b_M$", r"$\widehat{MSE}_M$",
          r"$\hat V_M + \hat b_M^2$", "Var теор", "MSE теор"]
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.axis("off")
table = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.6)
for (i, j), cell in table.get_celld().items():
    cell.set_edgecolor("#bbbbbb")
    if i == 0:
        cell.set_facecolor("#e8e8e8")
    elif rows[i - 1][0] == 100:
        cell.set_facecolor("#f6f6f6")
fig.savefig("table_4_2.png", dpi=200, bbox_inches="tight")


# %% [4.3]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, n in zip(axes, NS):
    errs = {name: e - MU_T for name, e in results[n].items()}
    all_errs = np.concatenate(list(errs.values()))
    bins = np.linspace(np.quantile(all_errs, 0.001), np.quantile(all_errs, 0.999), 120)
    for name, err in errs.items():
        ax.hist(err, bins=bins, density=True, histtype="step", linewidth=1.5, label=name)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel(r"$\hat\mu - \mu_T$")
    ax.set_ylabel("щільність")
    ax.set_title(f"n = {n}")
    ax.legend()
fig.tight_layout()
fig.savefig("fig_4_3.png", dpi=150)

print("n,MSE naive,MSE IW,MSE SN")
for n in NS:
    mse = [np.mean((results[n][name] - MU_T) ** 2) for name in ("naive", "IW", "SN")]
    print(f"{n},{mse[0]:.4f},{mse[1]:.4f},{mse[2]:.4f}")

plt.show()
