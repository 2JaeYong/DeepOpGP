"""Generate the isolated differentiation sensor-resolution study data."""

import argparse
from pathlib import Path

import torch


LEGACY_SENSOR_INDICES_60 = torch.tensor(
    [0, 5, 11, 16, 21, 27, 32, 38, 43, 48, 54, 59], dtype=torch.long
)


def make_data(omega, grid_x, grid_y):
    omega_column = omega.reshape(-1, 1)
    inputs = torch.sin(grid_x.reshape(1, -1) * (2.0 * torch.pi * omega_column))
    outputs = omega_column * torch.cos(grid_y.reshape(1, -1) * (2.0 * torch.pi * omega_column))
    return inputs.float(), outputs.float()


def output_sensor_indices(num_sensors, full_resolution):
    if num_sensors == 12:
        if (full_resolution - 1) % 59 != 0:
            raise ValueError('The 12-sensor control requires a grid containing the legacy 60-point grid.')
        indices = LEGACY_SENSOR_INDICES_60 * ((full_resolution - 1) // 59)
    else:
        indices = torch.linspace(0, full_resolution - 1, num_sensors).round().long()
    if torch.unique(indices).numel() != num_sensors:
        raise ValueError('Output sensor locations must be unique.')
    return indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--num-output-sensors', required=True, type=int)
    parser.add_argument('--full-resolution', type=int, default=473)
    parser.add_argument('--num-input-sensors', type=int, default=10)
    parser.add_argument('--num-train', type=int, default=50)
    parser.add_argument('--num-test', type=int, default=100)
    parser.add_argument('--train-min', type=float, default=0.8)
    parser.add_argument('--train-max', type=float, default=1.2)
    parser.add_argument('--test-min', type=float, default=0.75)
    parser.add_argument('--test-max', type=float, default=1.25)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if args.full_resolution != 473:
        raise ValueError('This study fixes the shared high-resolution grid at 473 points.')
    torch.manual_seed(args.seed)
    grid_x = torch.linspace(-1, 1, args.num_input_sensors).reshape(-1, 1)
    grid_y_full = torch.linspace(-1, 1, args.full_resolution).reshape(-1, 1)
    sensor_indices = output_sensor_indices(args.num_output_sensors, args.full_resolution)
    train_omega = torch.linspace(args.train_min, args.train_max, args.num_train)
    test_omega = args.test_min + (args.test_max - args.test_min) * torch.rand(args.num_test)
    train_x, train_y = make_data(train_omega, grid_x, grid_y_full)
    test_x, test_y = make_data(test_omega, grid_x, grid_y_full)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'train_x': train_x,
            'train_y': train_y,
            'test_x': test_x,
            'test_y': test_y,
            'grid_y_full': grid_y_full,
            'idx_resol_out': sensor_indices,
            'train_omega': train_omega,
            'test_omega': test_omega,
            'train_range': (args.train_min, args.train_max),
            'test_range': (args.test_min, args.test_max),
            'operator': 'normalized_derivative',
            'study': 'differentiation_output_sensor_resolution',
            'seed': args.seed,
        },
        args.output,
    )
    print(f'Saved {args.output}')
    print(f'Input sensors: {args.num_input_sensors}; output sensors: {args.num_output_sensors}')
    print(f'Full evaluation grid: {args.full_resolution}; sensor indices: {sensor_indices.tolist()}')


if __name__ == '__main__':
    main()
