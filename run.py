import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import correlate
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink = "#163350"
accent = "#007f80"
gold = "#d35c32"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "text.color": ink,
        "axes.labelcolor": ink,
        "figure.dpi": 150,
        "axes.titleweight": "bold",
    }
)


def save(fig, path, title):
    fig.suptitle(title, fontsize=16, fontweight="bold", x=0.08, ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def waveform(t, a, b, g):
    return 2 * a * np.exp(t) * expit(4 * (b - t)) * np.sin(g * t)


def ess(x):
    z = x - x.mean()
    c = correlate(z, z, method="fft")[len(z) - 1 :]
    if c[0] == 0:
        return 0
    end = next((i for i in range(1, len(c)) if c[i] <= 0), len(c))
    return len(x) / (1 + 2 * c[1:end].sum() / c[0])


def sample(t, y, n, seed):
    bounds = np.array([[0, 1, 1], [2, 10, 20]])

    def residual(p):
        return y - waveform(t, *p)

    fit = least_squares(residual, [1, 2, 10], bounds=bounds)
    sigma = np.sqrt(2 * fit.cost / (len(t) - 3))
    if not fit.success or sigma <= 0:
        raise ValueError("Need noisy data and a converged fit")
    L = (
        np.linalg.cholesky(np.linalg.inv(fit.jac.T @ fit.jac))
        * sigma
        * 2.38
        / np.sqrt(3)
    )
    rng = np.random.default_rng(seed)
    x = fit.x
    score = fit.cost / sigma**2
    chain = np.empty((n, 3))
    accepted = 0
    for i in range(n):
        p = x + L @ rng.normal(size=3)
        if np.all((p > bounds[0]) & (p < bounds[1])):
            r = residual(p) / sigma
            new = r @ r / 2
            if np.log(rng.random()) < score - new:
                x, score = p, new
                accepted += 1
        chain[i] = x
    return chain, sigma, accepted / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/gw_data.csv")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    t, y = np.loadtxt(args.input, delimiter=",", skiprows=1, usecols=(0, -1)).T
    if args.steps < 100 or len(t) < 5 or not np.isfinite([t, y]).all():
        parser.error("Invalid data or too few steps")
    out = Path("results")
    out.mkdir(exist_ok=True)
    chain, sigma, rate = sample(t, y, args.steps, args.seed)
    post = chain[len(chain) // 4 :]
    names = ["Alpha", "Beta", "Gamma"]
    np.savez_compressed(out / "chain.npz", chain=chain)
    table = np.column_stack(
        [np.percentile(post, [16, 50, 84], axis=0).T, [ess(x) for x in post.T]]
    )
    np.savetxt(
        out / "posterior.csv",
        table,
        delimiter=",",
        header="p16,median,p84,ESS",
        comments="",
    )
    print(sigma, rate, table)
    model = waveform(t, *table[:, 1])
    fig, (ax, b) = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, layout="constrained", height_ratios=[2, 1]
    )
    ax.scatter(t, y, s=3, color=ink, alpha=0.35)
    ax.plot(t, model, color=gold, lw=2)
    ax.set(ylabel="Amplitude", title=f"Median parameters   /   {len(y):,} measurements")
    b.scatter(t, (y - model) / sigma, s=3, color=accent, alpha=0.5)
    b.set(xlabel="Time (input units)", ylabel="Residual / σ")
    save(fig, out / "fit.png", "01    |    Recovering a tapered sinusoid")
    fig, axes = plt.subplots(
        3, 2, figsize=(10, 6), layout="constrained", width_ratios=[3, 1]
    )
    for (a, b), x, name in zip(axes, post.T, names):
        a.plot(x, lw=0.35, color=ink)
        a.set_ylabel(name)
        b.hist(x, bins=45, color=accent)
    axes[-1, 0].set_xlabel("Retained iteration")
    save(
        fig,
        out / "diagnostics.png",
        f"02    |    Chain diagnostics     •     {rate:.1%} accepted",
    )


if __name__ == "__main__":
    main()
