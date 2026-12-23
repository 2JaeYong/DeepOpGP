"""Summarize the differentiation output-sensor resolution study."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


METRICS = [
    'intrinsic_variance',
    'propagated_variance',
    'total_variance',
    'data_gp_sensor_posterior_variance',
    'relative_l2',
]
GROUPS = ['train', 'id_test', 'ood_test']
GROUP_LABELS = {'train': 'Train', 'id_test': 'ID test', 'ood_test': 'OOD test'}


def load_rows(evaluation_root):
    rows = []
    for path in sorted(evaluation_root.glob('seed_*/m_*/per_sample_metrics.csv')):
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                for key in ('num_output_sensors', 'seed'):
                    row[key] = int(row[key])
                for key in METRICS + ['omega']:
                    row[key] = float(row[key])
                rows.append(row)
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        group = row['split']
        grouped[(row['num_output_sensors'], group)].append(row)
        if group in ('low_ood_test', 'high_ood_test'):
            grouped[(row['num_output_sensors'], 'ood_test')].append(row)

    summary = []
    sensor_counts = sorted({sensors for sensors, _ in grouped})
    for sensors in sensor_counts:
        for group in GROUPS:
            values = grouped.get((sensors, group))
            if not values:
                continue
            result = {'num_output_sensors': sensors, 'group': group, 'num_samples': len(values)}
            for metric in METRICS:
                result[metric] = statistics.fmean(row[metric] for row in values)
            total = result['total_variance']
            result['intrinsic_fraction'] = result['intrinsic_variance'] / total
            result['propagated_fraction'] = result['propagated_variance'] / total
            summary.append(result)
    return summary


def write_csv(path, rows):
    fields = [
        'num_output_sensors', 'group', 'num_samples', 'intrinsic_variance', 'propagated_variance',
        'total_variance', 'intrinsic_fraction', 'propagated_fraction',
        'data_gp_sensor_posterior_variance', 'relative_l2',
    ]
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path, rows):
    lines = [
        '% Seed-0 sample means on the common 473-point output grid.',
        '\\begin{table*}[t]',
        '\\centering',
        '\\caption{Differentiation output-sensor resolution study. All variances are in physical output units squared; fractions are ratios of the corresponding mean variance to the mean total variance.}',
        '\\label{tab:differentiation-sensor-resolution}',
        '\\resizebox{\\textwidth}{!}{%',
        '\\begin{tabular}{r l r r r r r r r}',
        '\\toprule',
        '$m_y$ & Split & Intrinsic & Propagated & Total & Intrinsic / total & Propagated / total & Data GP sensor var. & Rel. $L_2$ \\\\',
        '\\midrule',
    ]
    for row in rows:
        lines.append(
            f"{row['num_output_sensors']} & {GROUP_LABELS[row['group']]} & "
            f"{row['intrinsic_variance']:.3e} & {row['propagated_variance']:.3e} & "
            f"{row['total_variance']:.3e} & {row['intrinsic_fraction']:.3f} & "
            f"{row['propagated_fraction']:.3f} & {row['data_gp_sensor_posterior_variance']:.3e} & "
            f"{row['relative_l2']:.3e} \\\\"
        )
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table*}', '']
    path.write_text('\n'.join(lines))


def plot_variances(path, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    series = [
        ('intrinsic_variance', 'Intrinsic Function GP', '#d55e00'),
        ('propagated_variance', 'Propagated Data GP', '#0072b2'),
        ('total_variance', 'Total', '#000000'),
        ('data_gp_sensor_posterior_variance', 'Data GP sensor posterior', '#009e73'),
    ]
    for axis, group in zip(axes, GROUPS):
        group_rows = sorted((row for row in rows if row['group'] == group), key=lambda row: row['num_output_sensors'])
        for metric, label, color in series:
            axis.plot(
                [row['num_output_sensors'] for row in group_rows],
                [row[metric] for row in group_rows],
                marker='o', linewidth=1.8, markersize=4, label=label, color=color,
            )
        axis.set_xscale('log', base=2)
        axis.set_xticks([12, 24, 48, 96])
        axis.set_xticklabels(['12', '24', '48', '96'])
        axis.set_yscale('log')
        axis.set_title(GROUP_LABELS[group])
        axis.set_xlabel('Output sensors $m_y$')
        axis.grid(alpha=0.25)
    axes[0].set_ylabel('Mean variance (physical units squared)')
    axes[-1].legend(loc='best', fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_fractions(path, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for axis, group in zip(axes, GROUPS):
        group_rows = sorted((row for row in rows if row['group'] == group), key=lambda row: row['num_output_sensors'])
        sensors = [row['num_output_sensors'] for row in group_rows]
        axis.plot(sensors, [row['intrinsic_fraction'] for row in group_rows], 'o-', color='#d55e00', label='Intrinsic fraction')
        axis.plot(sensors, [row['propagated_fraction'] for row in group_rows], 'o-', color='#0072b2', label='Propagated fraction')
        axis.set_xscale('log', base=2)
        axis.set_xticks([12, 24, 48, 96])
        axis.set_xticklabels(['12', '24', '48', '96'])
        axis.set_ylim(-0.02, 1.02)
        axis.set_title(GROUP_LABELS[group])
        axis.set_xlabel('Output sensors $m_y$')
        axis.grid(alpha=0.25)
    axes[0].set_ylabel('Fraction of total variance')
    axes[-1].legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_error(path, rows):
    fig, axis = plt.subplots(figsize=(4.6, 3.4))
    for group, color in zip(GROUPS, ['#000000', '#009e73', '#cc79a7']):
        group_rows = sorted((row for row in rows if row['group'] == group), key=lambda row: row['num_output_sensors'])
        axis.plot(
            [row['num_output_sensors'] for row in group_rows],
            [row['relative_l2'] for row in group_rows],
            marker='o', linewidth=1.8, label=GROUP_LABELS[group], color=color,
        )
    axis.set_xscale('log', base=2)
    axis.set_xticks([12, 24, 48, 96])
    axis.set_xticklabels(['12', '24', '48', '96'])
    axis.set_xlabel('Output sensors $m_y$')
    axis.set_ylabel('Mean high-resolution relative $L_2$ error')
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_paper_decomposition(path_stem, rows):
    """Render the compact ID/OOD variance decomposition used for paper review."""
    panel_groups = [
        ('id_test', '(a) ID test'),
        ('ood_test', '(b) OOD test'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.75), constrained_layout=True)

    for axis, (group, title) in zip(axes, panel_groups):
        group_rows = sorted(
            (row for row in rows if row['group'] == group),
            key=lambda row: row['num_output_sensors'],
        )
        sensors = [row['num_output_sensors'] for row in group_rows]
        intrinsic = [row['intrinsic_variance'] for row in group_rows]
        propagated = [row['propagated_variance'] for row in group_rows]
        totals = [row['total_variance'] for row in group_rows]
        positions = list(range(len(sensors)))

        axis.bar(
            positions,
            intrinsic,
            width=.68,
            color='#0072B2',
            edgecolor='white',
            linewidth=.7,
            label='Intrinsic Function GP',
        )
        axis.bar(
            positions,
            propagated,
            bottom=intrinsic,
            width=.68,
            color='#0072B2',
            alpha=.35,
            edgecolor='white',
            linewidth=.7,
            label='Propagated Data GP',
        )
        axis.plot(
            positions,
            totals,
            color='#222222',
            marker='o',
            markerfacecolor='white',
            markeredgewidth=.9,
            markersize=3.8,
            linewidth=1.0,
            label='Total',
            zorder=3,
        )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(r'Output sensors $m_y$', fontsize=8.5)
        axis.set_xticks(positions, sensors)
        axis.tick_params(labelsize=7)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, -3))
        axis.yaxis.set_major_formatter(formatter)
        axis.yaxis.get_offset_text().set_size(7)
        axis.grid(axis='y', alpha=.25, linewidth=.6)
        axis.set_axisbelow(True)

    axes[0].set_ylabel('Spatially averaged predictive variance', fontsize=8.5)
    axes[1].legend(loc='upper right', fontsize=7.0, framealpha=.9, handlelength=1.5)
    for extension in ('.png', '.pdf'):
        fig.savefig(path_stem.with_suffix(extension), dpi=300, bbox_inches='tight')
    plt.close(fig)


def write_paper_insertion(path):
    """Write a SIAM-style figure block for the seed-0 review graphic."""
    lines = [
        '% Copy figure_sensor_resolution_decomposition_seed0.png into the manuscript images/ directory.',
        '% Suggested placement: Section 4.1, after the discussion of the differentiation experiment.',
        '',
        r'To further examine the two components of predictive uncertainty, we fix the 10 input sensors in the differentiation experiment and vary only the number of output sensors, $m_y\in\{12,24,48,96\}$. Each model is evaluated on the same 473-point output grid. As shown in \cref{fig:sensor_resolution_decomposition}, the propagated Data-GP contribution is small relative to the intrinsic Function-GP reconstruction variance on the in-distribution test inputs. On the out-of-distribution inputs, however, it constitutes a substantial part of the total predictive variance. Thus, the uncertainty in the Data-GP prediction at sparse output sensors is retained by the continuous Function-GP reconstruction. This seed-0 diagnostic illustrates the variance decomposition; it is not intended as a resolution-scaling law.',
        '',
        r'\begin{figure}[t]',
        r'  \centering',
        r'  \includegraphics[width=\textwidth]{images/figure_sensor_resolution_decomposition_seed0.png}',
        r'  \caption{Predictive-variance decomposition for the differentiation experiment with 10 fixed input sensors and varying output sensors $m_y$. Dark blue denotes the intrinsic Function-GP posterior variance, light blue the propagated Data-GP contribution, and the black marker their sum. The ID and OOD panels use separate vertical scales.}',
        r'  \label{fig:sensor_resolution_decomposition}',
        r'\end{figure}',
        '',
    ]
    path.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation-root', type=Path, default=Path('evaluations'))
    parser.add_argument('--output-dir', type=Path, default=Path('summary'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.evaluation_root)
    if not rows:
        raise RuntimeError(f'No per-sample metrics found under {args.evaluation_root}.')
    summary = summarize(rows)
    write_csv(args.output_dir / 'resolution_summary.csv', summary)
    write_latex(args.output_dir / 'table_differentiation_sensor_resolution.tex', summary)
    plot_variances(args.output_dir / 'variance_by_sensor_count.png', summary)
    plot_fractions(args.output_dir / 'variance_fractions_by_sensor_count.png', summary)
    plot_error(args.output_dir / 'relative_l2_by_sensor_count.png', summary)
    plot_paper_decomposition(args.output_dir / 'figure_sensor_resolution_decomposition_seed0', summary)
    write_paper_insertion(args.output_dir / 'paper_insert_sensor_resolution_seed0.tex')
    print(f'Saved summary for {len(summary)} sensor-count/split combinations to {args.output_dir}')


if __name__ == '__main__':
    main()
