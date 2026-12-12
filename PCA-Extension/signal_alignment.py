import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N = 100
P = 800
K = 40
SIGMA = 0.5
PS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 105, 110, 120, 140, 160, 200, 250, 300, 400, 500, 650, 800]
SIGNALS = ['High variance', 'Mixed 50/50', 'Low variance']
COLORS = ['#2166ac', '#85888d', '#c44e38']
OUT = Path(__file__).resolve().parent / 'output'


def draw(rng, n, rho):
    X = rng.standard_normal((n, P))
    for j in range(0, K, 10):
        X[:, j:j+10] = np.sqrt(1-rho)*X[:, j:j+10] + np.sqrt(rho)*rng.standard_normal((n, 1))
    return X


def coefficients(rho):
    B = np.zeros((P, 3))
    B[:K, 0] = 0.5 / np.sqrt(10*(1+9*rho))
    B[:K, 2] = np.tile([1]*5 + [-1]*5, 4)*0.5 / np.sqrt(10*(1-rho))
    B[:, 1] = (B[:, 0] + B[:, 2]) / np.sqrt(2)
    return B


def covmul(A, rho):
    C = A.copy()
    for j in range(0, min(K, len(A)), 10):
        C[j:j+10] = (1-rho)*A[j:j+10] + rho*A[j:j+10].sum(axis=0)
    return C


def run(rho, trials, empirical=False, test_size=10000):
    B = coefficients(rho)
    assert np.allclose((B*covmul(B, rho)).sum(axis=0), 1)
    rng = np.random.default_rng(20261208)
    rows = []
    for seed in range(trials):
        X = draw(rng if empirical else np.random.default_rng(seed), N, rho)
        y = X @ B
        if empirical:
            T = draw(rng, test_size, rho)
            yt = T @ B
            e = rng.normal(0, SIGMA, (N, 10))
            et = rng.normal(0, SIGMA, (test_size, 10))
        for p in PS:
            U, s, Vt = np.linalg.svd(X[:, :p], full_matrices=False)
            methods = [('minnorm', min(N, p))]
            if p >= K:
                methods.append(('fixed40', K))
            for method, k in methods:
                A = (Vt[:k].T/s[:k]) @ U[:, :k].T
                coef = A @ y
                delta = B.copy()
                delta[:p] -= coef
                bias = (delta*covmul(delta, rho)).sum(axis=0)
                noise_var = SIGMA**2 + max(0, (K-p)/K)
                if p < K:
                    bias = np.full(3, (K-p)/K)
                effective = N*(A*covmul(A, rho)).sum()
                var = noise_var*effective/N
                mse = bias + var + SIGMA**2
                condition = s[0]/s[k-1]
                if empirical:
                    pred = T[:, :p] @ np.column_stack((coef, A @ e))
                    err = yt - pred[:, :3]
                    noise = et - pred[:, 3:]
                    observed = ((err[:, :, None] + noise[:, None, :])**2).mean(axis=(0, 2))
                for j, signal in enumerate(SIGNALS):
                    row = [seed, p, method, k, signal, mse[j], bias[j], var, effective, condition]
                    if empirical:
                        row.append(observed[j])
                    rows.append(row)
        if (seed+1) % 10 == 0 or seed+1 == trials:
            print(f'rho={rho}, empirical={empirical}: {seed+1}/{trials}', flush=True)
    columns = ['seed', 'p', 'method', 'k', 'signal', 'mse', 'conditional_bias2', 'label_variance', 'effective_params', 'condition']
    if empirical:
        columns.append('empirical_mse')
    return pd.DataFrame(rows, columns=columns)


def plot_alignment():
    rng = np.random.default_rng(42)
    rho = 0.95
    X = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 250)
    high = (X[:, 0]+X[:, 1])/np.sqrt(2*(1+rho))
    low = (X[:, 0]-X[:, 1])/np.sqrt(2*(1-rho))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True, layout='constrained')
    for ax, signal, direction, title in zip(axes, [high, low], [[1, 1], [1, -1]], ['High-variance signal', 'Low-variance signal']):
        points = ax.scatter(X[:, 0], X[:, 1], c=signal, cmap='coolwarm', vmin=-2.5, vmax=2.5, s=13, alpha=0.75)
        ax.axline((0, 0), slope=1, color='gray', linestyle='--', linewidth=0.8)
        ax.axline((0, 0), slope=-1, color='gray', linestyle=':', linewidth=0.8)
        ax.annotate('', xy=direction, xytext=(0, 0), arrowprops={'arrowstyle': '->', 'lw': 2})
        ax.set(xlabel='$x_1$', title=title, xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect='equal')
    axes[0].set_ylabel('$x_2$')
    fig.colorbar(points, ax=axes, label='Normalized signal')
    fig.savefig(OUT / '00_signal_alignment.png', dpi=250)
    plt.close(fig)


def plot_results(data, empirical=None):
    for method, filename, title in [('minnorm', '01_double_descent', 'Signal alignment changes the second descent'), ('fixed40', '02_fixed_components', 'With 40 fitted PCs, excess features can hurt')]:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for signal, color in zip(SIGNALS, COLORS):
            d = data[(data.method == method) & (data.signal == signal)].groupby('p').mse.agg(['mean', 'sem'])
            x = d.index.to_numpy() - (K if method == 'fixed40' else 0)
            ax.plot(x, d['mean'], 'o-', color=color, markersize=3, label=signal)
            ax.fill_between(x, d['mean']-1.96*d['sem'], d['mean']+1.96*d['sem'], color=color, alpha=0.12)
            if empirical is not None:
                e = empirical[(empirical.method == method) & (empirical.signal == signal)].groupby('p').empirical_mse.mean()
                ax.plot(x, e, '--', color=color, linewidth=1.2)
        if empirical is not None:
            ax.plot([], [], 'k--', label='Empirical test MSE')
        ax.axhline(1.25, color='gray', linestyle=':', label='Predict zero')
        ax.axhline(0.25, color='gray', linestyle='--', label='Noise floor')
        if method == 'minnorm':
            ax.axvline(N, color='gray', linestyle='--', linewidth=1)
            ax.set_yscale('log')
        ax.set(xlabel='Raw features, p' if method == 'minnorm' else 'Excess features, p - 40', ylabel='Expected test MSE', title=title)
        ax.grid(alpha=0.15)
        ax.legend(ncol=2, fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / (filename + ('_comparison' if empirical is not None else '') + '.png'), dpi=250)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for signal, color in zip(SIGNALS, COLORS):
        d = data[(data.method == 'fixed40') & (data.signal == signal)].groupby('p').mean(numeric_only=True)
        ax.plot(d.index-K, d.conditional_bias2, color=color, label=signal + ' squared conditional bias')
    ax.plot(d.index-K, d.label_variance, 'k--', label='Label-noise variance (all)')
    ax.set(xlabel='Excess features, p - 40', ylabel='Error contribution', title='Bias and variance at fixed 40 PCs')
    ax.grid(alpha=0.15)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / '03_bias_variance.png', dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=120)
    parser.add_argument('--robustness', action='store_true')
    parser.add_argument('--empirical', action='store_true')
    parser.add_argument('--test-size', type=int, default=10000)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = run(0.95, args.trials)
    data.to_csv(OUT / 'results.csv', index=False)
    empirical = None
    if args.empirical:
        empirical = run(0.95, args.trials, True, args.test_size)
        empirical.to_csv(OUT / 'empirical.csv', index=False)
        a = data.groupby(['method', 'p', 'signal']).mse.mean().rename('original')
        b = empirical.groupby(['method', 'p', 'signal']).empirical_mse.mean().rename('empirical')
        comparison = pd.concat([a, b], axis=1)
        comparison['percent_diff'] = 100*(comparison.empirical/comparison.original-1)
        comparison.to_csv(OUT / 'comparison.csv')
    if args.robustness:
        for rho in [0.5, 0.8]:
            run(rho, min(80, args.trials)).to_csv(OUT / f'results_rho_{rho}.csv', index=False)
    plot_alignment()
    plot_results(data)
    if empirical is not None:
        plot_results(data, empirical)


if __name__ == '__main__':
    main()
