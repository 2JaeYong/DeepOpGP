"""Evaluate the finalized 12-sensor sincos extrapolation experiment."""

import argparse
import random
from pathlib import Path

import gpytorch
import numpy as np
import torch
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from tqdm import tqdm

from model import BatchRBFGP, MultitaskGP, WNO1d
from utils import UnitGaussianNormalizer, rel_L2_error


def fit_function_gp_parameters(data, grid, epochs, learning_rate, starts, device):
    """Fit one RBF Function GP per low-resolution Data GP posterior mean.

    All samples are optimized as one batch.  Multiple lengthscale starts reduce
    local-optimum sensitivity while keeping the selected parameters per sample.
    """
    num_samples, num_sensors = data.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device).double()
    train_y = data.to(device).double()
    best_loss = torch.full((num_samples,), torch.inf, device=device, dtype=torch.double)
    best_parameters = None

    for start in starts:
        likelihood = GaussianLikelihood(
            batch_shape=torch.Size([num_samples]),
            noise_constraint=gpytorch.constraints.GreaterThan(1e-3),
        ).to(device).double()
        model = BatchRBFGP(
            train_x,
            train_y,
            likelihood,
            batch_shape=torch.Size([num_samples]),
            lengthscale_prior=gpytorch.priors.GammaPrior(2.0, 15.0),
        ).to(device).double()
        with torch.no_grad():
            model.covar_module.base_kernel.lengthscale = start
            likelihood.noise = 1e-2

        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        mll = ExactMarginalLogLikelihood(likelihood, model)
        for _ in tqdm(range(epochs), desc=f'Function GP start={start:.2f}', leave=False):
            optimizer.zero_grad()
            loss_per_sample = -mll(model(train_x), train_y)
            loss_per_sample.mean().backward()
            optimizer.step()

        model.eval()
        likelihood.eval()
        with torch.no_grad():
            loss_per_sample = -mll(model(train_x), train_y)
            update = loss_per_sample < best_loss
            if best_parameters is None:
                best_parameters = {
                    'mean': model.mean_module.constant.detach().clone(),
                    'outputscale': model.covar_module.outputscale.detach().clone(),
                    'lengthscale': model.covar_module.base_kernel.lengthscale.detach().reshape(num_samples, -1).clone(),
                    'noise': likelihood.noise.detach().clone(),
                }
            else:
                best_parameters['mean'][update] = model.mean_module.constant.detach()[update]
                best_parameters['outputscale'][update] = model.covar_module.outputscale.detach()[update]
                best_parameters['lengthscale'][update] = model.covar_module.base_kernel.lengthscale.detach().reshape(num_samples, -1)[update]
                best_parameters['noise'][update] = likelihood.noise.detach()[update]
            best_loss[update] = loss_per_sample[update]

    return {key: value.cpu().float() for key, value in best_parameters.items()}


def configure_function_gp(grid, posterior_mean, parameters, device):
    """Instantiate batched RBF posterior GPs with empirical-Bayes parameters."""
    num_samples, num_sensors = posterior_mean.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device)
    likelihood = GaussianLikelihood(
        batch_shape=torch.Size([num_samples]),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-3),
    ).to(device)
    model = BatchRBFGP(
        train_x,
        posterior_mean.to(device),
        likelihood,
        batch_shape=torch.Size([num_samples]),
    ).to(device)

    with torch.no_grad():
        model.mean_module.constant.copy_(parameters['mean'].to(device))
        outputscale = parameters['outputscale'].reshape(-1).to(device)
        model.covar_module.raw_outputscale.copy_(
            model.covar_module.raw_outputscale_constraint.inverse_transform(outputscale)
        )
        lengthscale = parameters['lengthscale'].reshape(num_samples, 1, 1).to(device)
        model.covar_module.base_kernel.raw_lengthscale.copy_(
            model.covar_module.base_kernel.raw_lengthscale_constraint.inverse_transform(lengthscale)
        )
        noise = parameters['noise'].to(device)
        model.likelihood.raw_noise.copy_(
            model.likelihood.noise_covar.raw_noise_constraint.inverse_transform(noise)
        )
    return model


def posterior_covariances(model, inputs):
    """Return one low-resolution Data GP covariance matrix per input sample."""
    matrices = []
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
        for input_sample in inputs.split(1):
            matrices.append(model(input_sample).covariance_matrix.detach().cpu())
    return torch.stack(matrices)


def propagated_variance(model, grid_low, grid_full, data_gp_covariance):
    """Propagate the physical-unit low-resolution covariance through the RBF GP."""
    low_kernel = model.covar_module(grid_low).evaluate().detach().cpu()
    cross_kernel = model.covar_module(grid_low, grid_full).evaluate().detach().cpu()
    noise = model.likelihood.noise.detach().cpu()
    identity = torch.eye(low_kernel.shape[-1], dtype=low_kernel.dtype)
    weights = torch.linalg.solve(low_kernel + noise[:, None] * identity, cross_kernel)
    return torch.diagonal(
        weights.transpose(1, 2) @ data_gp_covariance @ weights,
        dim1=-2,
        dim2=-1,
    ).clamp_min(0)


def evaluate_split(mean_data, data_covariance, target_full, grid_low, grid_full, args, device):
    parameters = fit_function_gp_parameters(
        mean_data,
        grid_low,
        args.function_gp_epochs,
        args.function_gp_lr,
        args.function_gp_starts,
        device,
    )
    model = configure_function_gp(grid_low, mean_data, parameters, device)
    model.eval()
    with torch.no_grad():
        posterior = model(grid_full.to(device))
        mean_high = posterior.mean.detach().cpu()
        variance_high = posterior.variance.detach().cpu().clamp_min(0)
    propagated = propagated_variance(model, grid_low.to(device), grid_full.to(device), data_covariance)
    return mean_high, variance_high, propagated, rel_L2_error(mean_high, target_full), parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--data-gp', required=True)
    parser.add_argument('--deeponet', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--function-gp-epochs', type=int, default=10000)
    parser.add_argument('--function-gp-lr', type=float, default=1e-1)
    parser.add_argument('--function-gp-starts', type=float, nargs='+', default=[0.05, 0.10, 0.20, 0.40])
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    data = torch.load(args.data, map_location='cpu', weights_only=False)
    checkpoint = torch.load(args.data_gp, map_location='cpu', weights_only=False)
    data_gp_args = torch.load(Path(args.data_gp).with_name('args.bin'), map_location='cpu', weights_only=False)

    grid_full = data['grid_y_full'].float()
    sensor_indices = data['idx_resol_out']
    grid_low = grid_full[sensor_indices].float()
    train_input = data['train_x'].float()
    test_input = data['test_x'].float()
    train_target_full = data['train_y'].float()
    test_target_full = data['test_y'].float()
    train_target_low = train_target_full[:, sensor_indices]
    test_target_low = test_target_full[:, sensor_indices]

    # Recreate the seeded noise and normalization used by train_dataGP.py.
    train_target_low = train_target_low + torch.randn_like(train_target_low) * data_gp_args.noise_level
    test_target_low = test_target_low + torch.randn_like(test_target_low) * data_gp_args.noise_level
    input_normalizer = UnitGaussianNormalizer(train_input)
    output_normalizer = UnitGaussianNormalizer(train_target_low)
    train_input_normalized = input_normalizer.encode(train_input)
    test_input_normalized = input_normalizer.encode(test_input)
    train_target_normalized = output_normalizer.encode(train_target_low)

    likelihood = MultitaskGaussianLikelihood(num_tasks=train_target_low.shape[-1]).to(device)
    feature_model = WNO1d(16, 4, torch.zeros(1, 1, train_input.shape[-1])).to(device)
    data_gp = MultitaskGP(
        train_input_normalized.to(device),
        train_target_normalized.to(device),
        likelihood,
        feature_model,
    ).to(device)
    data_gp.load_state_dict(checkpoint['model'])
    data_gp.eval()
    likelihood.eval()
    with torch.no_grad():
        train_output = data_gp(train_input_normalized.to(device))
        test_output = data_gp(test_input_normalized.to(device))
        train_data_mean = output_normalizer.decode(train_output.mean.detach().cpu())
        test_data_mean = output_normalizer.decode(test_output.mean.detach().cpu())
        output_scale = output_normalizer.std + output_normalizer.eps
        train_data_variance = train_output.variance.detach().cpu() * output_scale.square()
        test_data_variance = test_output.variance.detach().cpu() * output_scale.square()

    train_covariance_normalized = posterior_covariances(data_gp, train_input_normalized.to(device))
    test_covariance_normalized = posterior_covariances(data_gp, test_input_normalized.to(device))
    covariance_scale = output_scale.outer(output_scale)
    train_covariance = train_covariance_normalized * covariance_scale
    test_covariance = test_covariance_normalized * covariance_scale

    train_result = evaluate_split(
        train_data_mean, train_covariance, train_target_full, grid_low, grid_full, args, device
    )
    test_result = evaluate_split(
        test_data_mean, test_covariance, test_target_full, grid_low, grid_full, args, device
    )
    train_mean, train_variance, train_propagated, train_error, train_parameters = train_result
    test_mean, test_variance, test_propagated, test_error, test_parameters = test_result

    ensemble = torch.load(args.deeponet, map_location='cpu', weights_only=False)
    ensemble_train_error = rel_L2_error(ensemble['train_pred_high'], train_target_full)
    ensemble_test_error = rel_L2_error(ensemble['test_pred_high'], test_target_full)
    output = {
        'source': 'final 12-sensor sincos extrapolation; retrained Data GP and DeepONet ensemble',
        'train_omega': data['train_omega'],
        'test_omega': data['test_omega'],
        'train_range': data['train_range'],
        'test_range': data['test_range'],
        'data_gp_train_mean': train_data_mean,
        'data_gp_train_var': train_data_variance,
        'data_gp_test_mean': test_data_mean,
        'data_gp_test_var': test_data_variance,
        'deeponet_train_mean': ensemble['train_pred_high'],
        'deeponet_train_var': ensemble['train_var_high'],
        'deeponet_test_mean': ensemble['test_pred_high'],
        'deeponet_test_var': ensemble['test_var_high'],
        'deeponet_train_rel_l2': ensemble_train_error,
        'deeponet_test_rel_l2': ensemble_test_error,
        'function_gp_train_mean': train_mean,
        'function_gp_test_mean': test_mean,
        'function_gp_train_var': train_variance,
        'function_gp_test_var': test_variance,
        'propagated_data_gp_train_var': train_propagated,
        'propagated_data_gp_test_var': test_propagated,
        'function_gp_train_rel_l2': train_error,
        'function_gp_test_rel_l2': test_error,
        'function_gp_fit': f'four-start RBF empirical-Bayes fit ({args.function_gp_starts})',
        'function_gp_train_parameters': train_parameters,
        'function_gp_test_parameters': test_parameters,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print(f'Saved {output_path}')
    print(f'Data GP test relative L2: {rel_L2_error(test_data_mean, test_target_low).mean():.4f}')
    print(f'DeepOpGP test relative L2: {test_error.mean():.4f}')
    print(f'DeepONet ensemble test relative L2: {ensemble_test_error.mean():.4f}')


if __name__ == '__main__':
    main()
