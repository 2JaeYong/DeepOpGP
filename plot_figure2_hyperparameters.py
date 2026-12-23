"""Render the direct Standard GP hyperparameter-refitting demonstration."""

import argparse
import sys
from pathlib import Path

import gpytorch
import matplotlib.pyplot as plt
import torch
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

sys.path.insert(0, str(Path.cwd()))

from model import RBFGP


def fit_parameters(grid, observations, steps=10_000):
    """Fit one exact Standard GP by marginal-likelihood maximization."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    grid = grid.to(device=device, dtype=torch.float64)
    observations = observations.to(device=device, dtype=torch.float64)
    likelihood = GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-3)
    ).to(device).double()
    model = RBFGP(grid, observations, likelihood).to(device).double()
    with torch.no_grad():
        likelihood.noise = 1e-2
        model.covar_module.base_kernel.lengthscale = 0.1
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    objective = ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -objective(model(grid), observations)
        loss.backward()
        optimizer.step()
    return {
        'mean': model.mean_module.constant.detach().cpu().double(),
        'outputscale': model.covar_module.outputscale.detach().cpu().double(),
        'lengthscale': model.covar_module.base_kernel.lengthscale.detach().cpu().double().reshape(()),
        'noise': likelihood.noise.detach().cpu().double().reshape(()),
    }


def rbf_posterior(grid_observed, grid_full, observations, parameters):
    """Evaluate the analytical posterior using fixed RBF GP parameters."""
    mean = parameters['mean']
    outputscale = parameters['outputscale']
    lengthscale = parameters['lengthscale']
    noise = parameters['noise']
    distance = grid_observed[:, None] - grid_observed[None, :]
    kernel_observed = outputscale * torch.exp(
        -0.5 * distance.square() / lengthscale.square()
    )
    kernel_observed = kernel_observed + noise * torch.eye(
        len(grid_observed), dtype=torch.float64
    )
    cross_kernel = outputscale * torch.exp(
        -0.5
        * (grid_observed[:, None] - grid_full[None, :]).square()
        / lengthscale.square()
    )
    cholesky = torch.linalg.cholesky(
        kernel_observed + 1e-8 * torch.eye(len(grid_observed), dtype=torch.float64)
    )
    alpha = torch.cholesky_solve(
        (observations.double() - mean)[:, None], cholesky
    ).squeeze(1)
    prediction = mean + cross_kernel.T @ alpha
    variance = outputscale - (
        cross_kernel * torch.cholesky_solve(cross_kernel, cholesky)
    ).sum(dim=0)
    return prediction, variance.clamp_min(0).sqrt()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/data_sincos_figure2_standard_gp.pt')
    parser.add_argument(
        '--output', default='paper_figures/figure2_hyperparameters.png'
    )
    parser.add_argument('--cache', default='results/sincos_figure2/figure2_panels.bin')
    parser.add_argument('--noise-level', type=float, default=0.05)
    args = parser.parse_args()

    torch.manual_seed(0)
    data = torch.load(args.data, map_location='cpu', weights_only=False)
    grid_full = data['grid_y_full'].reshape(-1).double()
    observed_indices = data['idx_resol_out']
    grid_observed = grid_full[observed_indices]
    exact = data['train_y'].double()
    observations = exact[:, observed_indices].float() + torch.randn(
        len(exact), len(observed_indices)
    ) * args.noise_level

    # The first and last training functions correspond to omega=0.8 and 1.6.
    target_index, source_index = 0, len(exact) - 1
    source_parameters = fit_parameters(grid_observed, observations[source_index])
    target_parameters = fit_parameters(grid_observed, observations[target_index])
    panels = []
    for title, parameters in [
        (r'(a) $\omega=0.8$; transferred from $\omega=1.6$', source_parameters),
        (r'(b) $\omega=0.8$; NLL refit', target_parameters),
    ]:
        mean, std = rbf_posterior(
            grid_observed, grid_full, observations[target_index], parameters
        )
        panels.append(
            {
                'title': title,
                'exact': exact[target_index],
                'observations': observations[target_index].double(),
                'mean': mean,
                'std': std,
                'lengthscale': float(parameters['lengthscale']),
                'outputscale': float(parameters['outputscale']),
                'noise': float(parameters['noise']),
            }
        )

    lower = min(
        min(
            panel['exact'].min(),
            panel['observations'].min(),
            (panel['mean'] - 2 * panel['std']).min(),
        )
        for panel in panels
    )
    upper = max(
        max(
            panel['exact'].max(),
            panel['observations'].max(),
            (panel['mean'] + 2 * panel['std']).max(),
        )
        for panel in panels
    )
    margin = max(0.08 * float(upper - lower), 0.08)
    fig, axes = plt.subplots(
        1, 2, figsize=(6.75, 3.10), sharey=True, constrained_layout=True
    )
    for axis, panel in zip(axes, panels):
        axis.set_title(
            panel['title']
            + '\n'
            + r'($\ell={:.2f},\ \sigma_f^2={:.2f}$)'.format(
                panel['lengthscale'], panel['outputscale']
            ),
            fontsize=10,
        )
        axis.plot(
            grid_full,
            panel['exact'],
            color='black',
            linestyle='--',
            linewidth=1.25,
            label='Exact',
        )
        axis.scatter(
            grid_observed,
            panel['observations'],
            color='black',
            s=25,
            zorder=5,
            label='Observations',
        )
        axis.plot(
            grid_full,
            panel['mean'],
            color='#D62728',
            linewidth=1.5,
            label='Standard GP predictive mean',
        )
        axis.fill_between(
            grid_full,
            panel['mean'] - 2 * panel['std'],
            panel['mean'] + 2 * panel['std'],
            color='#D62728',
            alpha=0.15,
            label='Standard GP 95% CI',
        )
        # Extra headroom keeps the in-panel legend off the uncertainty envelope.
        axis.set_ylim(float(lower) - margin, float(upper) + 4.0 * margin)
        axis.margins(x=0)
        axis.set_xlabel(r'$x$', fontsize=10)
        axis.tick_params(labelsize=8)
        axis.grid(True, linestyle=':', alpha=0.6)
    axes[0].set_ylabel(r'$u(x)$', fontsize=10)
    axes[0].legend(loc='upper left', fontsize=7.3, framealpha=0.9)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, bbox_inches='tight')
    cache_path = Path(args.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'grid_full': grid_full,
            'grid_observed': grid_observed,
            'panels': panels,
        },
        cache_path,
    )
    print(f'Saved {output}')
    print(f'Saved {cache_path}')
    for panel in panels:
        print(
            f"{panel['title']}: ell={panel['lengthscale']:.4f}, "
            f"sigma_f^2={panel['outputscale']:.4f}, noise={panel['noise']:.4f}"
        )


if __name__ == '__main__':
    main()
