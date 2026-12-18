# Probability Theory: Problem Sets as Papers

Three homework assignments from the Probability Theory course at Igor Sikorsky Kyiv Polytechnic Institute (Applied Mathematics, 2026, lecturer D. Tavrov), each rewritten as a short paper with proofs, simulations and figures.
Every paper is available in English and Ukrainian.

| | | |
|:---:|:---:|:---:|
| [![Problem Set 1](assets/task-1.png)](task-1/paper/main.pdf) | [![Problem Set 2](assets/task-2.png)](task-2/paper/main.pdf) | [![Problem Set 3](assets/task-3.png)](task-3/paper/main.pdf) |
| **When Does Majority Voting Help?** | **Which Arm Is Better?** | **Averaging a Biased Survey** |
| [EN](task-1/paper/main.pdf) · [UK](task-1/paper/main.uk.pdf) | [EN](task-2/paper/main.pdf) · [UK](task-2/paper/main.uk.pdf) | [EN](task-3/paper/main.pdf) · [UK](task-3/paper/main.uk.pdf) |

## 1. When Does Majority Voting Help?

Ensemble accuracy of $n=2m+1$ binary classifiers under independent and correlated errors.
Under independence the accuracy is a binomial tail, $G_{11}(0.6)\approx0.7535$.
With a shared latent difficulty, the sign of the effect of heterogeneity is $\operatorname{sign}(1-p_0-p_1)$, so two models with the same per-classifier accuracy can land on opposite sides of the independent ensemble.

[Paper (EN)](task-1/paper/main.pdf) · [Paper (UK)](task-1/paper/main.uk.pdf) · [Code](task-1/)

## 2. Which Arm Is Better?

Gaussian Bayesian updating and Thompson sampling on a two-armed bandit.
The posterior of a normal mean is derived in closed form, and $\Phi\bigl((m_2-m_1)/\sqrt{v_1+v_2}\bigr)$ is shown to be exactly the probability with which Thompson sampling picks arm 2.
Regret $R(T)=\sum_a\Delta(a)N_a(T)$ is not monotone in the gap $\Delta$: it peaks at a moderate gap for Thompson sampling and grows linearly for $\varepsilon$-greedy.

[Paper (EN)](task-2/paper/main.pdf) · [Paper (UK)](task-2/paper/main.uk.pdf) · [Code](task-2/)

## 3. Averaging a Biased Survey

Estimating a population mean from a non-representative sample under covariate shift.
The respondent mean is biased by one hour and more data does not help; importance weights $p_k/r_k$ remove the bias at the cost of a threefold variance.
The biased estimator has lower MSE for every $n\le28$, and the self-normalized estimator is best in every tested regime.

[Paper (EN)](task-3/paper/main.pdf) · [Paper (UK)](task-3/paper/main.uk.pdf) · [Code](task-3/)

## Building

Each `task-N/paper/` folder contains `main.tex` (English), `main.uk.tex` (Ukrainian) and `figures.py`, which regenerates all figures.

```sh
cd task-N/paper
python figures.py en
python figures.py uk
latexmk -pdf main.tex
latexmk -xelatex main.uk.tex
```

The shared preamble and the bundled Computer Modern Unicode fonts live in `common/`.
In `task-2`, the gap sweep takes about ten minutes; `figures.py` caches its results in `results.npz`.
# prob-theory
