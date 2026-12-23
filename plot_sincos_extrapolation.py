"""Render V4 Figures 3 and 4 from the finalized differentiation evaluation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def make_figure3(data, evaluation, output):
    grid = data['grid_y_full'].squeeze().numpy()
    low_grid = data['grid_y_full'][data['idx_resol_out']].squeeze().numpy()
    omega = evaluation['test_omega']
    id_index = torch.argmin((omega - 0.849).abs()).item()
    low_frequency_indices = torch.where(omega < 0.8)[0]
    low_frequency_uncertainty = evaluation['data_gp_test_var'][low_frequency_indices].clamp_min(0).sqrt().mean(dim=1)
    low_ood_index = low_frequency_indices[low_frequency_uncertainty.argmax()].item()

    def sample(index):
        function_sigma = evaluation['function_gp_test_var'][index].clamp_min(0).sqrt().numpy()
        propagated_sigma = evaluation['propagated_data_gp_test_var'][index].clamp_min(0).sqrt().numpy()
        return {
            'omega': float(omega[index]),
            'input': np.sin(2 * np.pi * float(omega[index]) * grid),
            'input_sensors': data['test_x'][index].numpy(),
            'exact': data['test_y'][index].numpy(),
            'data_mean': evaluation['data_gp_test_mean'][index].numpy(),
            'data_sigma': evaluation['data_gp_test_var'][index].clamp_min(0).sqrt().numpy(),
            'mean': evaluation['function_gp_test_mean'][index].numpy(),
            'function_sigma': function_sigma,
            'total_sigma': np.sqrt(function_sigma ** 2 + propagated_sigma ** 2),
        }

    rows = [sample(id_index), sample(low_ood_index)]
    lower = min(
        *(row['input'].min() for row in rows), *(row['exact'].min() for row in rows),
        *((row['data_mean'] - 2 * row['data_sigma']).min() for row in rows),
        *((row['mean'] - 2 * row['total_sigma']).min() for row in rows),
    )
    upper = max(
        *(row['input'].max() for row in rows), *(row['exact'].max() for row in rows),
        *((row['data_mean'] + 2 * row['data_sigma']).max() for row in rows),
        *((row['mean'] + 2 * row['total_sigma']).max() for row in rows),
    )
    margin = max(0.08 * (upper - lower), 0.08)

    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.25), sharex='col', sharey=True)
    fig.subplots_adjust(left=.12, right=.99, bottom=.09, top=.91, wspace=.18, hspace=.18)
    titles = [r'(a) Discretized input $f(x)$', '(b) Data GP (low resolution)', '(c) DeepOpGP (high resolution)']
    labels = [
        rf'ID sample\n$\omega={rows[0]["omega"]:.3f}$',
        rf'Low-frequency OOD sample\n$\omega={rows[1]["omega"]:.3f}$',
    ]
    for row_number, (row, row_axes) in enumerate(zip(rows, axes)):
        row_axes[0].plot(grid, row['input'], color='#4D4D4D', lw=1.25, label='Input')
        row_axes[0].scatter(np.linspace(-1, 1, len(row['input_sensors'])), row['input_sensors'], color='black', marker='s', s=14, label='Sensors')
        row_axes[1].plot(grid, row['exact'], '--', color='#222222', lw=1.15, label='Exact')
        row_axes[1].errorbar(low_grid, row['data_mean'], yerr=2 * row['data_sigma'], fmt='o', color='#0072B2', ecolor='#0072B2', capsize=1.8, elinewidth=.9, ms=3.0, label='Data GP 95% CI')
        row_axes[2].plot(grid, row['exact'], '--', color='#222222', lw=1.15, label='Exact')
        row_axes[2].fill_between(grid, row['mean'] - 2 * row['total_sigma'], row['mean'] + 2 * row['total_sigma'], color='#0072B2', alpha=.16, label='Total 95% CI')
        row_axes[2].fill_between(grid, row['mean'] - 2 * row['function_sigma'], row['mean'] + 2 * row['function_sigma'], color='#0072B2', alpha=.30, label='Function GP 95% CI')
        row_axes[2].plot(grid, row['mean'], color='#0072B2', lw=1.3, label='DeepOpGP mean')
        for column, axis in enumerate(row_axes):
            axis.set(xlabel=r'$x$', ylabel=r'$f(x)$' if column == 0 else r'$u(x)$', ylim=(lower - margin, upper + 3 * margin))
            axis.tick_params(labelsize=7)
            axis.xaxis.label.set_size(8.5)
            axis.yaxis.label.set_size(8.5)
            axis.grid(alpha=.18)
            if row_number == 0:
                axis.set_title(titles[column], fontsize=8.5)
    fig.text(.024, .73, labels[0], rotation=90, va='center', ha='center', fontsize=8.0)
    fig.text(.024, .27, labels[1], rotation=90, va='center', ha='center', fontsize=8.0)
    axes[0, 0].legend(loc='upper right', fontsize=6.5, framealpha=.9)
    axes[0, 1].legend(loc='upper left', fontsize=6.3, framealpha=.9)
    axes[0, 2].legend(loc='upper right', fontsize=6.1, framealpha=.9)
    fig.savefig(output, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return rows[0]['omega'], rows[1]['omega']


def make_figure4(evaluation, output):
    omega = evaluation['test_omega']
    id_mask = (omega >= 0.8) & (omega <= 1.2)
    ood_mask = ~id_mask
    panels = [
        ('(a) DeepONet ensemble', evaluation['deeponet_train_rel_l2'], evaluation['deeponet_train_var'].mean(dim=1), evaluation['deeponet_test_rel_l2'], evaluation['deeponet_test_var'].mean(dim=1)),
        ('(b) DeepOpGP total variance', evaluation['function_gp_train_rel_l2'], evaluation['function_gp_train_var'].mean(dim=1) + evaluation['propagated_data_gp_train_var'].mean(dim=1), evaluation['function_gp_test_rel_l2'], evaluation['function_gp_test_var'].mean(dim=1) + evaluation['propagated_data_gp_test_var'].mean(dim=1)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.75), constrained_layout=True)
    for axis, (title, train_error, train_variance, test_error, test_variance) in zip(axes, panels):
        axis.scatter(train_error, train_variance, color='#1F77B4', marker='o', s=18, alpha=.80, label='Train')
        axis.scatter(test_error[id_mask], test_variance[id_mask], color='#FF7F0E', marker='s', s=20, alpha=.85, label='ID test')
        axis.scatter(test_error[ood_mask], test_variance[ood_mask], color='#D55E00', marker='^', s=20, alpha=.85, label=r'OOD test ($\omega \notin [0.8, 1.2]$)')
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(r'High-resolution relative $L_2$ error', fontsize=8.5)
        axis.set_ylabel('Mean predictive variance', fontsize=8.5)
        axis.tick_params(labelsize=7)
        axis.set_yscale('log')
        axis.grid(alpha=.25)
        axis.legend(loc='upper left' if axis is axes[0] else 'lower right', fontsize=7.2, framealpha=.9, markerscale=1.5)
    fig.savefig(output, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--evaluation', required=True)
    parser.add_argument('--figure3', required=True)
    parser.add_argument('--figure4', required=True)
    args = parser.parse_args()
    data = torch.load(args.data, map_location='cpu', weights_only=False)
    evaluation = torch.load(args.evaluation, map_location='cpu', weights_only=False)
    figure3_path = Path(args.figure3)
    figure4_path = Path(args.figure4)
    figure3_path.parent.mkdir(parents=True, exist_ok=True)
    figure4_path.parent.mkdir(parents=True, exist_ok=True)
    id_omega, low_ood_omega = make_figure3(data, evaluation, figure3_path)
    make_figure4(evaluation, figure4_path)
    print(f'Figure 3: ID omega={id_omega:.6f}, low-frequency OOD omega={low_ood_omega:.6f}')
    print(f'Saved {figure3_path}')
    print(f'Saved {figure4_path}')


if __name__ == '__main__':
    main()
