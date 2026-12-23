"""Evaluate one repeated DeepOpGP/DeepONet experiment on its high-resolution test grid.

The Function GP construction matches the paper-figure pipelines.  In particular,
the physical problems use a per-sample spectral-mixture GP fit by NLL, while the
sincos experiment uses the finalized multi-start RBF fit.  The propagated Data GP
covariance is decoded to physical units before it is propagated.
"""

import argparse
import random
import sys
from pathlib import Path

import gpytorch
import numpy as np
import torch
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import BatchRBFGP, BatchSMGP, MultitaskGP, WNO1d, WNO2d
from utils import UnitGaussianNormalizer, rel_L2_error


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_data_gp(data_path, checkpoint_path, device):
    """Recreate the Data GP and its seeded preprocessing exactly as training does."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    data_gp_args = torch.load(
        Path(checkpoint_path).with_name('args.bin'), map_location='cpu', weights_only=False
    )
    seed_everything(data_gp_args.seed)
    data = torch.load(data_path, map_location='cpu', weights_only=False)

    grid_full = data['grid_y_full'].float()
    sensor_indices = data['idx_resol_out']
    dimension = grid_full.shape[-1]
    train_input = data['train_x'].float()
    test_input = data['test_x'].float()
    train_target_full = data['train_y'].float()
    test_target_full = data['test_y'].float()
    train_target_low = train_target_full[:, sensor_indices]
    test_target_low = test_target_full[:, sensor_indices]

    # The training scripts draw train and then test artificial observation noise.
    train_target_low = train_target_low + torch.randn_like(train_target_low) * data_gp_args.noise_level
    test_target_low = test_target_low + torch.randn_like(test_target_low) * data_gp_args.noise_level
    input_normalizer = UnitGaussianNormalizer(train_input)
    output_normalizer = UnitGaussianNormalizer(train_target_low)
    train_input_normalized = input_normalizer.encode(train_input)
    test_input_normalized = input_normalizer.encode(test_input)
    train_target_normalized = output_normalizer.encode(train_target_low)

    if dimension == 1:
        feature_model = WNO1d(16, 4, torch.zeros(1, 1, train_input.shape[-1])).to(device)
    elif dimension == 2:
        sensor_axis = int(sensor_indices.shape[0] ** 0.5)
        feature_model = WNO2d(64, 4, torch.zeros(1, 1, sensor_axis, sensor_axis)).to(device)
    else:
        raise ValueError(f'Unsupported output dimension: {dimension}')

    likelihood = MultitaskGaussianLikelihood(num_tasks=train_target_low.shape[-1]).to(device)
    model = MultitaskGP(
        train_input_normalized.to(device), train_target_normalized.to(device), likelihood, feature_model
    ).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    likelihood.eval()

    return {
        'args': data_gp_args,
        'model': model,
        'grid_full': grid_full,
        'grid_low': grid_full[sensor_indices].float(),
        'train_input': train_input_normalized,
        'test_input': test_input_normalized,
        'test_target_full': test_target_full,
        'output_normalizer': output_normalizer,
    }


def posterior_covariances(model, inputs):
    """Extract one latent Data GP covariance block for each test input."""
    covariance_blocks = []
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
        for input_sample in inputs.split(1):
            covariance_blocks.append(model(input_sample.to(device)).covariance_matrix.detach().cpu())
    return torch.stack(covariance_blocks)


def fit_rbf_parameters(
    data,
    grid,
    device,
    epochs=10000,
    starts=(0.05, 0.10, 0.20, 0.40),
    noise_floor=1e-3,
):
    """Multi-start empirical-Bayes RBF fitting used by the finalized sincos result."""
    num_samples, num_sensors = data.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device).double()
    train_y = data.to(device).double()
    best_loss = torch.full((num_samples,), torch.inf, device=device, dtype=torch.double)
    best = None
    for start in starts:
        likelihood = GaussianLikelihood(
            batch_shape=torch.Size([num_samples]),
            noise_constraint=gpytorch.constraints.GreaterThan(noise_floor),
        ).to(device).double()
        model = BatchRBFGP(
            train_x,
            train_y,
            likelihood,
            batch_shape=torch.Size([num_samples]),
            lengthscale_prior=gpytorch.priors.GammaPrior(2.0, 15.0),
            ard_num_dims=grid.shape[-1],
        ).to(device).double()
        with torch.no_grad():
            model.covar_module.base_kernel.lengthscale = start
            likelihood.noise = 1e-2
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-1)
        model.train()
        likelihood.train()
        mll = ExactMarginalLogLikelihood(likelihood, model)
        for _ in tqdm(range(epochs), desc=f'RBF start={start:.2f}', leave=False):
            optimizer.zero_grad()
            loss = -mll(model(train_x), train_y)
            loss.mean().backward()
            optimizer.step()
        model.eval()
        likelihood.eval()
        with torch.no_grad():
            loss = -mll(model(train_x), train_y)
            update = loss < best_loss
            current = {
                'mean': model.mean_module.constant.detach().clone(),
                'outputscale': model.covar_module.outputscale.detach().clone(),
                'lengthscale': model.covar_module.base_kernel.lengthscale.detach().reshape(num_samples, -1).clone(),
                'noise': likelihood.noise.detach().clone(),
            }
            if best is None:
                best = current
            else:
                for key in best:
                    best[key][update] = current[key][update]
            best_loss[update] = loss[update]
    return {key: value.cpu().float() for key, value in best.items()}


def configure_rbf(grid, posterior_mean, parameters, device, noise_floor=1e-3):
    num_samples, num_sensors = posterior_mean.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device)
    likelihood = GaussianLikelihood(
        batch_shape=torch.Size([num_samples]),
        noise_constraint=gpytorch.constraints.GreaterThan(noise_floor),
    ).to(device)
    model = BatchRBFGP(
        train_x,
        posterior_mean.to(device),
        likelihood,
        batch_shape=torch.Size([num_samples]),
        ard_num_dims=grid.shape[-1],
    ).to(device)
    with torch.no_grad():
        model.mean_module.constant.copy_(parameters['mean'].to(device))
        model.covar_module.raw_outputscale.copy_(
            model.covar_module.raw_outputscale_constraint.inverse_transform(parameters['outputscale'].reshape(-1).to(device))
        )
        model.covar_module.base_kernel.raw_lengthscale.copy_(
            model.covar_module.base_kernel.raw_lengthscale_constraint.inverse_transform(
                parameters['lengthscale'].reshape(num_samples, 1, -1).to(device)
            )
        )
        model.likelihood.raw_noise.copy_(
            model.likelihood.noise_covar.raw_noise_constraint.inverse_transform(parameters['noise'].to(device))
        )
    return model


def fit_sm_parameters(data, grid, device, epochs):
    """Per-sample spectral-mixture NLL fitting used by Figures 6, 8, and 10."""
    num_samples, num_sensors = data.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device).double()
    train_y = data.to(device).double()
    likelihood = GaussianLikelihood(
        batch_shape=torch.Size([num_samples]),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-5),
    ).to(device).double()
    with torch.no_grad():
        likelihood.noise = torch.full((num_samples, 1), 1e-3, device=device, dtype=torch.double)
    model = BatchSMGP(train_x, train_y, likelihood, batch_shape=torch.Size([num_samples]), num_mixtures=2).to(device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    mll = ExactMarginalLogLikelihood(likelihood, model)
    model.train()
    likelihood.train()
    for _ in tqdm(range(epochs), desc='SM Function GP', leave=False):
        optimizer.zero_grad()
        loss = -mll(model(train_x), train_y).mean()
        loss.backward()
        optimizer.step()
    return {
        'mean': model.mean_module.constant.detach().cpu().unsqueeze(-1).float(),
        'weight': model.covar_module.mixture_weights.detach().cpu().float(),
        'mixmean': model.covar_module.mixture_means.detach().cpu().squeeze(-1).float(),
        'mixscale': model.covar_module.mixture_scales.detach().cpu().squeeze(-1).float(),
        'noise': likelihood.noise.detach().cpu().float(),
    }


def configure_sm(grid, posterior_mean, parameters, device):
    num_samples, num_sensors = posterior_mean.shape
    likelihood = GaussianLikelihood(
        batch_shape=torch.Size([num_samples]),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-5),
    ).to(device)
    model = BatchSMGP(
        grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device),
        posterior_mean.to(device),
        likelihood,
        batch_shape=torch.Size([num_samples]),
        num_mixtures=2,
    ).to(device)
    with torch.no_grad():
        model.mean_module.constant.copy_(parameters['mean'].reshape_as(model.mean_module.constant).to(device))
        model.covar_module.raw_mixture_weights.copy_(
            gpytorch.constraints.Positive().inverse_transform(parameters['weight'].to(device)).reshape_as(model.covar_module.raw_mixture_weights)
        )
        model.covar_module.raw_mixture_means.copy_(
            gpytorch.constraints.Positive().inverse_transform(parameters['mixmean'].to(device)).reshape_as(model.covar_module.raw_mixture_means)
        )
        model.covar_module.raw_mixture_scales.copy_(
            gpytorch.constraints.Positive().inverse_transform(parameters['mixscale'].to(device)).reshape_as(model.covar_module.raw_mixture_scales)
        )
        model.likelihood.raw_noise.copy_(
            gpytorch.constraints.GreaterThan(0).inverse_transform(parameters['noise'].to(device)).reshape_as(model.likelihood.raw_noise)
        )
    return model


def propagate_variance(model, grid_low, grid_full, data_covariance):
    """Propagate physical-unit Data GP covariance using fixed Function GP hyperparameters."""
    device = next(model.parameters()).device
    low_kernel = model.covar_module(grid_low.to(device)).evaluate().detach().cpu()
    cross_kernel = model.covar_module(grid_low.to(device), grid_full.to(device)).evaluate().detach().cpu()
    # A shared-hyperparameter Function GP has no parameter batch dimension.
    # Broadcast its common kernel matrices over the independent Data-GP samples.
    if low_kernel.ndim == 2:
        low_kernel = low_kernel.unsqueeze(0).expand(data_covariance.shape[0], -1, -1)
        cross_kernel = cross_kernel.unsqueeze(0).expand(data_covariance.shape[0], -1, -1)
    noise = model.likelihood.noise.detach().cpu().reshape(-1)
    if noise.numel() == 1:
        noise = noise.expand(low_kernel.shape[0])
    identity = torch.eye(low_kernel.shape[-1], dtype=low_kernel.dtype)
    weights = torch.linalg.solve(low_kernel + noise[:, None, None] * identity, cross_kernel)
    return torch.diagonal(weights.transpose(1, 2) @ data_covariance @ weights, dim1=-2, dim2=-1).clamp_min(0)


def metric_dict(mean, variance, target):
    variance = variance.clamp_min(1e-12)
    error = rel_L2_error(mean, target)
    std = variance.sqrt()
    coverage = ((target - mean).abs() <= 1.96 * std).float().mean()
    nll = 0.5 * (np.log(2 * np.pi) + variance.log() + (target - mean).square() / variance)
    spatial_variance = variance.mean(dim=1)
    if error.numel() < 2 or spatial_variance.std() == 0 or error.std() == 0:
        correlation = torch.tensor(float('nan'))
    else:
        correlation = torch.corrcoef(torch.stack((error.float(), spatial_variance.float())))[0, 1]
    return {
        'mean_relative_l2': float(error.mean()),
        'coverage_95': float(coverage),
        'pointwise_nll': float(nll.mean()),
        'variance_error_pearson': float(correlation),
        'num_test_samples': int(target.shape[0]),
        'num_high_resolution_outputs': int(target.shape[1]),
    }


def evaluate(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    state = load_data_gp(args.data, args.data_gp, device)
    model = state['model']
    grid_low = state['grid_low']
    grid_full = state['grid_full']
    test_input = state['test_input']
    target = state['test_target_full']
    normalizer = state['output_normalizer']

    with torch.no_grad():
        data_posterior = model(test_input.to(device))
        data_mean = normalizer.decode(data_posterior.mean.detach().cpu())
    covariance_normalized = posterior_covariances(model, test_input)
    output_scale = normalizer.std + normalizer.eps
    covariance_physical = covariance_normalized * output_scale.outer(output_scale)

    if args.problem == 'sincos':
        epochs = args.function_gp_epochs if args.function_gp_epochs is not None else 10000
        parameters = fit_rbf_parameters(data_mean, grid_low, device, epochs)
        function_gp = configure_rbf(grid_low, data_mean, parameters, device)
    else:
        default_epochs = {'burgers': 5000, 'VP': 10000, 'weather': 5000}[args.problem]
        epochs = args.function_gp_epochs if args.function_gp_epochs is not None else default_epochs
        parameters = fit_sm_parameters(data_mean, grid_low, device, epochs)
        function_gp = configure_sm(grid_low, data_mean, parameters, device)

    function_gp.eval()
    with torch.no_grad():
        function_posterior = function_gp(grid_full.to(device))
        prediction = function_posterior.mean.detach().cpu()
        intrinsic_variance = function_posterior.variance.detach().cpu().clamp_min(0)
    propagated_variance = propagate_variance(function_gp, grid_low, grid_full, covariance_physical)
    total_variance = intrinsic_variance + propagated_variance

    ensemble = torch.load(args.deeponet, map_location='cpu', weights_only=False)
    results = {
        'problem': args.problem,
        'data_gp_checkpoint': str(args.data_gp),
        'deeponet_results': str(args.deeponet),
        'data_gp_seed': int(state['args'].seed),
        'grid': 'test high-resolution output grid',
        'interval': 'mean +/- 1.96 standard deviations',
        'deepopgp': metric_dict(prediction, total_variance, target),
        'deeponet_ensemble': metric_dict(ensemble['test_pred_high'], ensemble['test_var_high'], target),
        'variance_decomposition': {
            'intrinsic_spatial_mean': float(intrinsic_variance.mean()),
            'propagated_spatial_mean': float(propagated_variance.mean()),
            'propagated_fraction_of_total': float((propagated_variance.mean() / total_variance.mean()).clamp_min(0)),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results, output)
    print(f'Saved {output}')
    for method in ('deepopgp', 'deeponet_ensemble'):
        metrics = results[method]
        print(
            f"{method}: relL2={metrics['mean_relative_l2']:.5f}, "
            f"coverage={metrics['coverage_95']:.4f}, NLL={metrics['pointwise_nll']:.5f}, "
            f"corr={metrics['variance_error_pearson']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', choices=['sincos', 'burgers', 'VP', 'weather'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--data-gp', required=True)
    parser.add_argument('--deeponet', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument(
        '--function-gp-epochs',
        type=int,
        default=None,
        help='Override the finalized per-problem Function GP fitting epoch count.',
    )
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
