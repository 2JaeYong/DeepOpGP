"""Create the finalized sincos extrapolation dataset used in Figures 4 and 5."""

import argparse
from math import pi
from pathlib import Path

import torch


def make_data(frequencies, grid_x, grid_y, operator):
    frequencies = frequencies.reshape(-1, 1)
    inputs = torch.sin(grid_x.reshape(1, -1) * (2 * pi * frequencies))
    phase = grid_y.reshape(1, -1) * (2 * pi * frequencies)
    normalized_derivative = frequencies * torch.cos(phase)
    if operator == 'normalized_derivative':
        outputs = normalized_derivative
    elif operator == 'identity_plus_normalized_derivative':
        outputs = torch.sin(phase) + normalized_derivative
    elif operator == 'anchored_integral':
        # u(x) = integral_{-1}^x f(s) ds keeps the inverse derivative well-defined.
        outputs = (torch.cos(2 * pi * frequencies) - torch.cos(phase)) / (2 * pi * frequencies)
    elif operator == 'normalized_integral':
        # 2*pi times the anchored integral is the scale-matched counterpart of D/(2*pi).
        outputs = (torch.cos(2 * pi * frequencies) - torch.cos(phase)) / frequencies
    else:
        raise ValueError(f'Unknown operator: {operator}')
    return inputs.float(), outputs.float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/data_sincos_extrapolation.pt')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-train', type=int, default=50)
    parser.add_argument('--num-test', type=int, default=100)
    parser.add_argument('--train-min', type=float, default=0.8)
    parser.add_argument('--train-max', type=float, default=1.2)
    parser.add_argument('--test-min', type=float, default=0.75)
    parser.add_argument('--test-max', type=float, default=1.25)
    parser.add_argument('--num-input-sensors', type=int, default=10)
    parser.add_argument('--num-output-sensors', type=int, default=10)
    parser.add_argument(
        '--operator',
        choices=(
            'normalized_derivative',
            'identity_plus_normalized_derivative',
            'anchored_integral',
            'normalized_integral',
        ),
        default='normalized_derivative',
        help='Operator used to map f to u. The default preserves the original u=f\'/(2*pi).',
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    grid_x = torch.linspace(-1, 1, args.num_input_sensors).reshape(-1, 1)
    grid_y_full = torch.linspace(-1, 1, 60).reshape(-1, 1)
    idx_resol_out = torch.linspace(0, len(grid_y_full) - 1, args.num_output_sensors).round().long()

    train_omega = torch.linspace(args.train_min, args.train_max, args.num_train)
    test_omega = args.test_min + (args.test_max - args.test_min) * torch.rand(args.num_test)
    train_x, train_y = make_data(train_omega, grid_x, grid_y_full, args.operator)
    test_x, test_y = make_data(test_omega, grid_x, grid_y_full, args.operator)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'train_x': train_x,
        'train_y': train_y,
        'test_x': test_x,
        'test_y': test_y,
        'grid_y_full': grid_y_full,
        'idx_resol_out': idx_resol_out,
        # These metadata fields make the extrapolation split explicit for plotting.
        'train_omega': train_omega,
        'test_omega': test_omega,
        'train_range': (args.train_min, args.train_max),
        'test_range': (args.test_min, args.test_max),
        'num_input_sensors': args.num_input_sensors,
        'num_output_sensors': args.num_output_sensors,
        'operator': args.operator,
        'seed': args.seed,
    }, output)
    print(f'Saved {output}')
    print(f'Train omega: [{args.train_min}, {args.train_max}] ({args.num_train} samples)')
    print(f'Test omega:  [{args.test_min}, {args.test_max}] ({args.num_test} samples)')
    print(f'Input/output sensors: {args.num_input_sensors}/{args.num_output_sensors}')
    print(f'Operator: {args.operator}')


if __name__ == '__main__':
    main()
