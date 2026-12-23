"""Evaluate variance components for one sensor-resolution condition."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import gpytorch
import numpy as np
import torch
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model import BatchRBFGP, MultitaskGP, WNO1d
from utils import UnitGaussianNormalizer, rel_L2_error


def fit_function_gp_parameters(data, grid, epochs, learning_rate, starts, device):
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
        for _ in trange(epochs, desc=f'Function GP start={start:.2f}', leave=False):
            optimizer.zero_grad()
            loss_per_sample = -mll(model(train_x), train_y)
            loss_per_sample.mean().backward()
            optimizer.step()

        model.eval()
        likelihood.eval()
        with torch.no_grad():
            loss_per_sample = -mll(model(train_x), train_y)
            update = loss_per_sample < best_loss
            parameters = {
                'mean': model.mean_module.constant.detach().clone(),
                'outputscale': model.covar_module.outputscale.detach().clone(),
                'lengthscale': model.covar_module.base_kernel.lengthscale.detach().reshape(num_samples, -1).clone(),
                'noise': likelihood.noise.detach().clone(),
            }
            if best_parameters is None:
                best_parameters = parameters
            else:
                for key, value in parameters.items():
                    best_parameters[key][update] = value[update]
            best_loss[update] = loss_per_sample[update]
    return {key: value.cpu().float() for key, value in best_parameters.items()}


def configure_function_gp(grid, posterior_mean, parameters, device):
    num_samples, num_sensors = posterior_mean.shape
    train_x = grid.reshape(1, num_sensors, -1).repeat(num_samples, 1, 1).to(device)
    likelihood = GaussianLikelihood(
        batch_shape=torch.Size([num_samples]),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-3),
    ).to(device)
    model = BatchRBFGP(train_x, posterior_mean.to(device), likelihood, batch_shape=torch.Size([num_samples])).to(device)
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
    matrices = []
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
        for input_sample in inputs.split(1):
            matrices.append(model(input_sample).covariance_matrix.detach().cpu())
    return torch.stack(matrices)


def propagated_variance(model, grid_low, grid_full, data_gp_covariance):
    low_kernel = model.covar_module(grid_low).evaluate().detach().cpu()
    cross_kernel = model.covar_module(grid_low, grid_full).evaluate().detach().cpu()
    noise = model.likelihood.noise.detach().cpu()
    identity = torch.eye(low_kernel.shape[-1], dtype=low_kernel.dtype)
    weights = torch.linalg.solve(low_kernel + noise[:, None] * identity, cross_kernel)
    covariance_high = weights.transpose(1, 2) @ data_gp_covariance @ weights
    return torch.diagonal(covariance_high, dim1=-2, dim2=-1).clamp_min(0)


def evaluate_split(mean_data, covariance_data, target_full, grid_low, grid_full, args, device):
    parameters = fit_function_gp_parameters(
        mean_data, grid_low, args.function_gp_epochs, args.function_gp_lr, args.function_gp_starts, device
    )
    model = configure_function_gp(grid_low, mean_data, parameters, device)
    model.eval()
    with torch.no_grad():
        posterior = model(grid_full.to(device))
        mean_high = posterior.mean.detach().cpu()
        intrinsic = posterior.variance.detach().cpu().clamp_min(0)
    propagated = propagated_variance(model, grid_low.to(device), grid_full.to(device), covariance_data)
    total = intrinsic + propagated
    return {
        'mean': mean_high,
        'intrinsic_variance': intrinsic,
        'propagated_variance': propagated,
        'total_variance': total,
        'relative_l2': rel_L2_error(mean_high, target_full),
        'parameters': parameters,
    }


def test_region(omega, train_min, train_max):
    if omega < train_min:
        return 'low_ood_test'
    if omega > train_max:
        return 'high_ood_test'
    return 'id_test'


def write_rows(path, num_sensors, seed, split, omegas, data_sensor_variance, result, train_range):
    fields = [
        'num_output_sensors', 'seed', 'split', 'omega', 'intrinsic_variance',
        'propagated_variance', 'total_variance', 'data_gp_sensor_posterior_variance', 'relative_l2',
    ]
    write_header = not path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for index, omega in enumerate(omegas.tolist()):
            region = split if split == 'train' else test_region(omega, train_range[0], train_range[1])
            writer.writerow(
                {
                    'num_output_sensors': num_sensors,
                    'seed': seed,
                    'split': region,
                    'omega': omega,
                    'intrinsic_variance': result['intrinsic_variance'][index].mean().item(),
                    'propagated_variance': result['propagated_variance'][index].mean().item(),
                    'total_variance': result['total_variance'][index].mean().item(),
                    'data_gp_sensor_posterior_variance': data_sensor_variance[index].mean().item(),
                    'relative_l2': result['relative_l2'][index].item(),
                }
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--function-gp-epochs', type=int, default=10000)
    parser.add_argument('--function-gp-lr', type=float, default=1e-1)
    parser.add_argument('--function-gp-starts', type=float, nargs='+', default=[0.05, 0.10, 0.20, 0.40])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.data, map_location='cpu', weights_only=False)
    checkpoint = torch.load(args.checkpoint_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
    preprocessing = torch.load(args.checkpoint_dir / 'preprocessing.pt', map_location='cpu', weights_only=False)

    sensor_indices = data['idx_resol_out']
    grid_full = data['grid_y_full'].float()
    grid_low = grid_full[sensor_indices].float()
    train_input = data['train_x'].float()
    test_input = data['test_x'].float()
    train_target_full = data['train_y'].float()
    test_target_full = data['test_y'].float()
    train_target_normalized = (preprocessing['train_target_low_noisy'] - preprocessing['output_mean']) / (
        preprocessing['output_std'] + preprocessing['normalizer_eps']
    )
    input_normalizer = UnitGaussianNormalizer(train_input)
    train_input_normalized = input_normalizer.encode(train_input)
    test_input_normalized = input_normalizer.encode(test_input)

    likelihood = MultitaskGaussianLikelihood(num_tasks=sensor_indices.numel()).to(device)
    feature_model = WNO1d(16, 4, torch.zeros(1, 1, train_input.shape[-1])).to(device)
    data_gp = MultitaskGP(
        train_input_normalized.to(device), train_target_normalized.to(device), likelihood, feature_model
    ).to(device)
    data_gp.load_state_dict(checkpoint['model'])
    data_gp.eval()
    likelihood.eval()
    output_scale = preprocessing['output_std'] + preprocessing['normalizer_eps']
    covariance_scale = output_scale.outer(output_scale)

    with torch.no_grad():
        train_output = data_gp(train_input_normalized.to(device))
        test_output = data_gp(test_input_normalized.to(device))
        train_data_mean = train_output.mean.detach().cpu() * output_scale + preprocessing['output_mean']
        test_data_mean = test_output.mean.detach().cpu() * output_scale + preprocessing['output_mean']
        train_sensor_variance = train_output.variance.detach().cpu() * output_scale.square()
        test_sensor_variance = test_output.variance.detach().cpu() * output_scale.square()

    train_covariance_normalized = posterior_covariances(data_gp, train_input_normalized.to(device))
    test_covariance_normalized = posterior_covariances(data_gp, test_input_normalized.to(device))
    train_covariance = train_covariance_normalized * covariance_scale
    test_covariance = test_covariance_normalized * covariance_scale
    max_diagonal_error = max(
        (torch.diagonal(train_covariance, dim1=-2, dim2=-1) - train_sensor_variance).abs().max().item(),
        (torch.diagonal(test_covariance, dim1=-2, dim2=-1) - test_sensor_variance).abs().max().item(),
    )
    if max_diagonal_error > 2e-4:
        raise RuntimeError(f'Physical covariance diagonal check failed: {max_diagonal_error:.3e}')

    train_result = evaluate_split(
        train_data_mean, train_covariance, train_target_full, grid_low, grid_full, args, device
    )
    test_result = evaluate_split(
        test_data_mean, test_covariance, test_target_full, grid_low, grid_full, args, device
    )
    per_sample_path = args.output_dir / 'per_sample_metrics.csv'
    if per_sample_path.exists():
        per_sample_path.unlink()
    num_sensors = int(sensor_indices.numel())
    write_rows(
        per_sample_path, num_sensors, args.seed, 'train', data['train_omega'], train_sensor_variance,
        train_result, data['train_range']
    )
    write_rows(
        per_sample_path, num_sensors, args.seed, 'test', data['test_omega'], test_sensor_variance,
        test_result, data['train_range']
    )
    torch.save(
        {
            'num_output_sensors': num_sensors,
            'seed': args.seed,
            'grid_full': grid_full,
            'grid_low': grid_low,
            'sensor_indices': sensor_indices,
            'train_omega': data['train_omega'],
            'test_omega': data['test_omega'],
            'train_result': train_result,
            'test_result': test_result,
            'train_data_gp_sensor_variance': train_sensor_variance,
            'test_data_gp_sensor_variance': test_sensor_variance,
            'covariance_diagonal_max_abs_error': max_diagonal_error,
            'covariance_definition': 'latent posterior covariance rescaled as D Sigma_normalized D',
        },
        args.output_dir / 'evaluation.pt',
    )
    (args.output_dir / 'covariance_check.json').write_text(
        json.dumps(
            {
                'max_diagonal_abs_error': max_diagonal_error,
                'definition': 'latent posterior covariance; likelihood observation noise excluded',
            },
            indent=2,
        )
        + '\n'
    )
    print(f'Saved evaluation to {args.output_dir}')
    print(f'Max physical covariance-diagonal error: {max_diagonal_error:.3e}')


if __name__ == '__main__':
    main()
