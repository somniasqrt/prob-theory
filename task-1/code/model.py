# %% [2]
import pandas as pd

def part_2():
    # 2.1
    data_frame = pd.read_csv("ps1_observed.csv")
    n = [f"clf_{i}" for i in range(1, 12)]
    ensemble_pred = [1 if sum(row) >= 6 else 0 for row in data_frame[n].values]
    print(f"ensemble_pred -> {ensemble_pred}")

    # 2.2
    clf_acc = [sum(data_frame[col] == data_frame["y_true"]) / 250 for col in n]
    print(f"clf_acc -> {clf_acc}")
    avg_acc = sum(clf_acc) / 11
    print(f"avg_acc -> {avg_acc}")
    max_acc = max(clf_acc) / 1
    print(f"max_acc -> {max_acc}")
    data_frame["ensemble_pred"] = ensemble_pred # тут я додаю щоб дуже легко сумувати
    ensemble_acc = sum(data_frame["ensemble_pred"] == data_frame["y_true"]) / 250
    print(f"ensemble_acc -> {ensemble_acc}")

part_2()

# %% [3]
import random as rand
import matplotlib.pyplot as plt

def part_3():
    # 3.1
    def simulate(n):
        y_true_list = [1 if rand.random() < 0.5 else 0 for _ in range(n)]
        sample_list = []
        for i in range(n):
            y = y_true_list[i]
            sample_list.append([y if rand.random() < 0.6 else (1-y) for _ in range(1,12)])
        ensemble_pred = [1 if sample_list[i].count(1) >= 6 else 0 for i in range(n)]
        output = [1 if y_true_list[i] == ensemble_pred[i] else 0 for i in range(n)]
        return sum(output) / n

    # 3.2
    n = 300
    rand.seed(67)
    data_100 = [simulate(100) for _ in range(n)]
    data_1000 = [simulate(1000) for _ in range(n)]
    data_10000 = [simulate(10000) for _ in range(n)]

    # 3.3
    # print(f"100 -> {sum(data_100) / n}")
    # print(f"1000 -> {sum(data_1000) / n}")
    # print(f"10000 -> {sum(data_10000) / n}")
    # theoretical 0.7535
    # output
    # seed = 67
    # n 100 -> 0.7542
    # n 1000 -> 0.7531333333333333
    # n 10000 -> 0.7536809999999999
    # На великій кількості бачимо що емпіричні значення сходяться з теоретичними

    # 3.4
    plt.boxplot(
        [data_100, data_1000, data_10000],
        tick_labels=["N=100", "N=1000", "N=10000"])

    plt.axhline(y=0.7535, color="red", linestyle="--", label="Теоретична ймовірність (0.7535)")
    plt.legend()
    plt.grid(True, linestyle=":")

    plt.savefig("boxplot_3.4.png", dpi=300)
    # plt.show()

part_3() 

# %% [4]
import random as rand

def part_4():
    # 4.5
    def simulate(n):
        q = 0.1
        p_0 = 0.65
        p_1 = 0.15
        d = [1 if rand.random() < q else 0 for _ in range(n)]
        y_true_list = [1 if rand.random() < 0.5 else 0 for _ in range(n)]
        sample_list = []
        for i in range(n):
            y = y_true_list[i]
            if d[i]:
                sample_list.append([y if rand.random() < p_1 else (1-y) for _ in range(1,12)])
            else:
                sample_list.append([y if rand.random() < p_0 else (1-y) for _ in range(1,12)])
        ensemble_pred = [1 if sample_list[i].count(1) >= 6 else 0 for i in range(n)]
        ensemble_output = [1 if y_true_list[i] == ensemble_pred[i] else 0 for i in range(n)]
        clf_accuracy = [1 if sample_list[i][j] == y_true_list[i] else 0 for j in range(11) for i in range(n) ]
        return (sum(ensemble_output) / n, sum(clf_accuracy) / (n * 11))

    rand.seed(67)
    rand.
    ensemble_acc, clf_acc = simulate(500)
    print(f"ensemble_acc -> {ensemble_acc}\nclf_acc -> {clf_acc}")
    # для q = 0.4 p_0 = 0.8 p_1 = 0.3
    # ensemble_acc -> 0.638
    # clf_acc -> 0.6067272727272728

    # 4.6
    # для q = 0.1 p_0 = 0.65 p_1 = 0.15
    # ensemble_acc -> 0.758
    # clf_acc -> 0.5907272727272728

part_4()


# %% [5]
import math
import numpy as np
import matplotlib.pyplot as plt

def part_5():
    # 5.1 (а)
    def G11(p):
        return sum(math.comb(11, k) * (p ** k) * ((1 - p) ** (11 - k)) for k in range(6, 12))

    p_grid = np.linspace(0, 1, 500)
    G_values = [G11(p) for p in p_grid]

    plt.figure(figsize=(8, 5))
    plt.plot(p_grid, G_values, label=r"$G_{11}(p)$", color="blue")
    plt.xlabel("p")
    plt.ylabel("G")
    plt.grid(True, linestyle=":")
    plt.legend()
    plt.savefig("plot_5.1.png", dpi=300)

    # 5.5
    d_grid = np.linspace(0, 0.5, 300)

    A_q04 = [0.6 * G11(0.6 + 0.4 * d) + 0.4 * G11(0.6 - 0.6 * d) for d in d_grid]
    A_q01 = [0.9 * G11(0.6 + 0.1 * d) + 0.1 * G11(0.6 - 0.9 * d) for d in d_grid]

    plt.figure(figsize=(8, 5))
    plt.plot(d_grid, A_q04, label="Модель 1", color="red")
    plt.plot(d_grid, A_q01, label="Модель 2", color="blue")
    plt.axhline(G11(0.6), color="green", label="G_11(0.6)")

    plt.xlabel("d")
    plt.ylabel("A(d)")
    plt.grid(True, linestyle=":")
    plt.legend()
    plt.savefig("plot_5.5.png", dpi=300)

part_5()
