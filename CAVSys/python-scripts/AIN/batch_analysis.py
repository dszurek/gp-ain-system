"""
AIN GP-MPC Batch Log Analysis — Research Paper Figures & Statistics
===================================================================
Processes batch simulation logs from ain_intersection_simulation.py and
generates publication-quality figures and statistical summaries for the
Gaussian Process MPC hybrid approach to autonomous intersection navigation.

Usage:
    python batch_analysis.py                          # auto-detect latest batch
    python batch_analysis.py --batch <batch_dir>      # specify batch directory
    python batch_analysis.py --output <output_dir>    # custom output location

Outputs (saved to output directory):
    figures/           — All figures as PDF + PNG (300 dpi)
    tables/            — LaTeX-ready tables
    statistics.txt     — Full statistical summary
"""

import os
import sys
import json
import glob
import argparse
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy import stats as scipy_stats

# ================================================================
# STYLE — publication quality
# ================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 1.2,
})

# Consistent color palettes
NOISE_COLORS = OrderedDict([
    ('Ideal',          '#2166ac'),
    ('ETSI Nominal',   '#4393c3'),
    ('SAE Urban',      '#f4a582'),
    ('IEEE Degraded',  '#d6604d'),
    ('Severe',         '#b2182b'),
])
NOISE_ORDER = list(NOISE_COLORS.keys())

SCENARIO_COLORS = {
    'Red Light Stop':  '#e41a1c',
    'GLOSA Advisory':  '#377eb8',
    'Green Cruise':    '#4daf4a',
    'Dilemma Zone':    '#ff7f00',
    'V2I Blackout':    '#984ea3',
    'Urban Corridor':  '#a65628',
    'GP Stress Test':  '#f781bf',
}
SCENARIO_ORDER = [
    'Red Light Stop', 'GLOSA Advisory', 'Green Cruise',
    'Dilemma Zone', 'V2I Blackout', 'Urban Corridor', 'GP Stress Test',
]

PHASE_COLORS = {3: '#d62728', 6: '#2ca02c', 8: '#ff7f0e'}
PHASE_LABELS = {3: 'Red', 6: 'Green', 8: 'Yellow'}


# ================================================================
# DATA LOADING
# ================================================================
def find_latest_batch(log_dir='sim_logs'):
    """Find the most recent batch directory."""
    batches = sorted(glob.glob(os.path.join(log_dir, 'batch_*')))
    if not batches:
        raise FileNotFoundError(f"No batch directories found in {log_dir}")
    return batches[-1]


def slug_to_key(slug):
    """Convert filesystem slug back to display name."""
    mapping = {
        'red_light_stop': 'Red Light Stop',
        'glosa_advisory': 'GLOSA Advisory',
        'green_cruise': 'Green Cruise',
        'dilemma_zone': 'Dilemma Zone',
        'v2i_blackout': 'V2I Blackout',
        'urban_corridor': 'Urban Corridor',
        'gp_stress_test': 'GP Stress Test',
        'ideal': 'Ideal',
        'etsi_nominal': 'ETSI Nominal',
        'sae_urban': 'SAE Urban',
        'ieee_degraded': 'IEEE Degraded',
        'severe': 'Severe',
    }
    return mapping.get(slug, slug)


def load_timeseries(csv_path):
    """Load a timeseries CSV, skipping the 8-line metadata header."""
    df = pd.read_csv(csv_path, skiprows=8, encoding='utf-8', encoding_errors='replace')
    return df


def load_all_runs(batch_dir):
    """Load all metrics and timeseries from a batch directory.

    Returns:
        metrics_df: DataFrame with one row per run (scenario × noise)
        timeseries: dict of (scenario, noise) -> DataFrame
    """
    metrics_list = []
    timeseries = {}

    for scenario_dir in sorted(Path(batch_dir).iterdir()):
        if not scenario_dir.is_dir():
            continue
        scenario = slug_to_key(scenario_dir.name)

        for noise_dir in sorted(scenario_dir.iterdir()):
            if not noise_dir.is_dir():
                continue
            noise = slug_to_key(noise_dir.name)

            # Load metrics JSON
            json_files = list(noise_dir.glob('*_metrics.json'))
            if json_files:
                with open(json_files[0]) as f:
                    m = json.load(f)
                m['scenario_key'] = scenario
                m['noise_key'] = noise
                metrics_list.append(m)

            # Load timeseries CSV
            csv_files = list(noise_dir.glob('*_timeseries.csv'))
            if csv_files:
                timeseries[(scenario, noise)] = load_timeseries(csv_files[0])

    metrics_df = pd.DataFrame(metrics_list)
    return metrics_df, timeseries


# ================================================================
# STATISTICAL SUMMARIES
# ================================================================
def compute_statistics(metrics_df):
    """Compute aggregate statistics for the paper."""
    lines = []
    lines.append("=" * 72)
    lines.append("AIN GP-MPC BATCH SIMULATION — STATISTICAL SUMMARY")
    lines.append("=" * 72)

    # Overall
    lines.append(f"\nTotal runs: {len(metrics_df)}")
    lines.append(f"Scenarios: {metrics_df['scenario_key'].nunique()}")
    lines.append(f"Noise profiles: {metrics_df['noise_key'].nunique()}")

    # Safety
    lines.append("\n--- SAFETY ---")
    violations = metrics_df['red_light_violations'].sum()
    lines.append(f"Total red-light violations across all runs: {violations}")
    valid_stops = metrics_df['min_stop_distance_m'].dropna()
    if len(valid_stops) > 0:
        lines.append(f"Min stop distance (across runs with stops): "
                      f"{valid_stops.min():.2f} m")
        lines.append(f"Mean min stop distance: {valid_stops.mean():.2f} m")

    # Comfort by noise level
    lines.append("\n--- COMFORT (ISO 2631-1) BY NOISE PROFILE ---")
    for noise in NOISE_ORDER:
        subset = metrics_df[metrics_df['noise_key'] == noise]
        if len(subset) == 0:
            continue
        ci = subset['comfort_index_iso2631']
        rj = subset['rms_jerk_ms3']
        lines.append(f"  {noise:20s}  comfort_idx={ci.mean():.3f}±{ci.std():.3f}  "
                      f"rms_jerk={rj.mean():.3f}±{rj.std():.3f} m/s³")

    # Efficiency by noise level
    lines.append("\n--- EFFICIENCY BY NOISE PROFILE ---")
    for noise in NOISE_ORDER:
        subset = metrics_df[metrics_df['noise_key'] == noise]
        if len(subset) == 0:
            continue
        av = subset['avg_velocity_ms']
        ep = subset['energy_proxy_Jpm']
        lines.append(f"  {noise:20s}  avg_vel={av.mean():.2f}±{av.std():.2f} m/s  "
                      f"energy={ep.mean():.3f}±{ep.std():.3f} J/m")

    # Communication
    lines.append("\n--- COMMUNICATION QUALITY ---")
    for noise in NOISE_ORDER:
        subset = metrics_df[metrics_df['noise_key'] == noise]
        if len(subset) == 0:
            continue
        pl = subset['packet_loss_actual_pct']
        sd = subset['stale_data_pct']
        lines.append(f"  {noise:20s}  pkt_loss={pl.mean():.1f}%  stale={sd.mean():.1f}%")

    # Per-scenario summary
    lines.append("\n--- PER-SCENARIO SUMMARY (averaged across noise levels) ---")
    for scen in SCENARIO_ORDER:
        subset = metrics_df[metrics_df['scenario_key'] == scen]
        if len(subset) == 0:
            continue
        lines.append(f"\n  {scen}:")
        lines.append(f"    Red-light violations: {subset['red_light_violations'].sum()}")
        lines.append(f"    Avg velocity: {subset['avg_velocity_ms'].mean():.2f} m/s")
        lines.append(f"    Time at set speed: {subset['time_at_set_speed_pct'].mean():.1f}%")
        lines.append(f"    Comfort index: {subset['comfort_index_iso2631'].mean():.3f}")
        lines.append(f"    Energy proxy: {subset['energy_proxy_Jpm'].mean():.3f} J/m")
        lines.append(f"    Velocity RMSE: {subset['velocity_rmse_ms'].mean():.3f} m/s")

    # Degradation analysis: ideal vs severe
    lines.append("\n--- DEGRADATION ANALYSIS (Ideal → Severe) ---")
    for scen in SCENARIO_ORDER:
        ideal = metrics_df[(metrics_df['scenario_key'] == scen) &
                           (metrics_df['noise_key'] == 'Ideal')]
        severe = metrics_df[(metrics_df['scenario_key'] == scen) &
                            (metrics_df['noise_key'] == 'Severe')]
        if len(ideal) == 0 or len(severe) == 0:
            continue
        ci_deg = (severe['comfort_index_iso2631'].values[0] -
                  ideal['comfort_index_iso2631'].values[0])
        vel_deg = (ideal['avg_velocity_ms'].values[0] -
                   severe['avg_velocity_ms'].values[0])
        en_deg = (severe['energy_proxy_Jpm'].values[0] -
                  ideal['energy_proxy_Jpm'].values[0])
        lines.append(f"  {scen:20s}  Δcomfort={ci_deg:+.3f}  "
                      f"Δvel={vel_deg:+.2f} m/s  Δenergy={en_deg:+.3f} J/m")

    # Correlation analysis
    lines.append("\n--- CORRELATION: PACKET LOSS vs KEY METRICS ---")
    numeric_cols = ['packet_loss_actual_pct', 'comfort_index_iso2631',
                    'avg_velocity_ms', 'energy_proxy_Jpm', 'velocity_rmse_ms',
                    'rms_jerk_ms3']
    for col in numeric_cols[1:]:
        valid = metrics_df[['packet_loss_actual_pct', col]].dropna()
        if len(valid) > 2:
            r, p = scipy_stats.pearsonr(valid['packet_loss_actual_pct'], valid[col])
            lines.append(f"  packet_loss vs {col:30s}  r={r:+.3f}  p={p:.4f}")

    return '\n'.join(lines)


# ================================================================
# LATEX TABLE GENERATION
# ================================================================
def generate_latex_tables(metrics_df, output_dir):
    """Generate LaTeX-ready tables."""
    tables_dir = os.path.join(output_dir, 'tables')
    os.makedirs(tables_dir, exist_ok=True)

    # Table 1: Key metrics by scenario × noise (pivot)
    pivot_metrics = ['comfort_index_iso2631', 'avg_velocity_ms',
                     'energy_proxy_Jpm', 'velocity_rmse_ms', 'red_light_violations']
    metric_labels = {
        'comfort_index_iso2631': 'Comfort Index',
        'avg_velocity_ms': 'Avg. Vel. (m/s)',
        'energy_proxy_Jpm': 'Energy (J/m)',
        'velocity_rmse_ms': 'Vel. RMSE (m/s)',
        'red_light_violations': 'Red Violations',
    }

    for metric in pivot_metrics:
        pivot = metrics_df.pivot(
            index='scenario_key', columns='noise_key', values=metric
        )
        # Reorder
        pivot = pivot.reindex(index=[s for s in SCENARIO_ORDER if s in pivot.index],
                              columns=[n for n in NOISE_ORDER if n in pivot.columns])

        label = metric_labels.get(metric, metric)
        lines = []
        lines.append(f"% {label} by Scenario × Noise Profile")
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append(f"\\caption{{{label} across scenarios and V2I noise profiles.}}")
        lines.append(f"\\label{{tab:{metric}}}")
        ncols = len(pivot.columns)
        lines.append("\\begin{tabular}{l" + "c" * ncols + "}")
        lines.append("\\toprule")
        header = "Scenario & " + " & ".join(pivot.columns) + " \\\\"
        lines.append(header)
        lines.append("\\midrule")
        for idx, row in pivot.iterrows():
            if metric == 'red_light_violations':
                vals = " & ".join([f"{v:.0f}" if not np.isnan(v) else "—" for v in row])
            else:
                vals = " & ".join([f"{v:.3f}" if not np.isnan(v) else "—" for v in row])
            lines.append(f"{idx} & {vals} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        with open(os.path.join(tables_dir, f'{metric}.tex'), 'w') as f:
            f.write('\n'.join(lines))

    # Table 2: Noise profile specifications
    noise_specs = [
        ('Ideal', 0.0, 0.0, '0.0\\%', '0.0\\%', 'Baseline'),
        ('ETSI Nominal', 1.5, 0.2, '0.5\\%', '2.0\\%', 'ETSI ITS-G5 $<$100m'),
        ('SAE Urban', 3.0, 0.8, '2.0\\%', '10.0\\%', 'IEEE 802.11p 100--300m'),
        ('IEEE Degraded', 5.0, 2.0, '5.0\\%', '20.0\\%', 'IEEE 802.11p 300--500m'),
        ('Severe', 8.0, 3.0, '10.0\\%', '30.0\\%', 'Stress test'),
    ]
    lines = []
    lines.append("% V2I Noise Profile Specifications")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{V2I communication noise profiles referenced to international standards.}")
    lines.append("\\label{tab:noise_profiles}")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Profile & $\\sigma_d$ (m) & $\\sigma_t$ (s) & Phase Err. & Pkt. Loss & Standard \\\\")
    lines.append("\\midrule")
    for name, sd, st, pe, pl, std in noise_specs:
        lines.append(f"{name} & {sd} & {st} & {pe} & {pl} & {std} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    with open(os.path.join(tables_dir, 'noise_profiles.tex'), 'w') as f:
        f.write('\n'.join(lines))

    print(f"  LaTeX tables saved to {tables_dir}/")


# ================================================================
# FIGURE GENERATION
# ================================================================
def save_fig(fig, fig_dir, name):
    """Save figure as both PDF and PNG."""
    fig.savefig(os.path.join(fig_dir, f'{name}.pdf'))
    fig.savefig(os.path.join(fig_dir, f'{name}.png'))
    plt.close(fig)
    print(f"    {name}")


# --- Figure 1: Performance heatmaps ---
def fig_performance_heatmaps(metrics_df, fig_dir):
    """4-panel heatmap: comfort, velocity, energy, vel RMSE across scenario × noise."""
    metrics_to_plot = [
        ('comfort_index_iso2631', 'Comfort Index (ISO 2631-1)', 'Reds'),
        ('avg_velocity_ms', 'Average Velocity (m/s)', 'Blues_r'),
        ('energy_proxy_Jpm', 'Energy Proxy (J/m)', 'Oranges'),
        ('velocity_rmse_ms', 'Velocity RMSE (m/s)', 'Purples'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for ax, (metric, title, cmap) in zip(axes, metrics_to_plot):
        pivot = metrics_df.pivot(
            index='scenario_key', columns='noise_key', values=metric
        )
        pivot = pivot.reindex(
            index=[s for s in SCENARIO_ORDER if s in pivot.index],
            columns=[n for n in NOISE_ORDER if n in pivot.columns]
        )

        im = ax.imshow(pivot.values, cmap=cmap, aspect='auto')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_title(title, fontsize=10, fontweight='bold')
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

        # Annotate cells
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    color = 'white' if im.norm(val) > 0.6 else 'black'
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                            fontsize=7, color=color)

    fig.suptitle('GP-MPC Performance Across Scenarios and V2I Noise Profiles',
                 fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig01_performance_heatmaps')


# --- Figure 2: Radar/spider chart per noise profile ---
def fig_radar_by_noise(metrics_df, fig_dir):
    """Radar chart showing normalized metrics for each noise profile."""
    radar_metrics = [
        ('avg_velocity_ms', 'Avg Velocity', False),
        ('time_at_set_speed_pct', 'Time @ Set Speed', False),
        ('comfort_index_iso2631', 'Comfort Index', True),  # lower=better
        ('rms_jerk_ms3', 'RMS Jerk', True),
        ('energy_proxy_Jpm', 'Energy', True),
        ('velocity_rmse_ms', 'Vel RMSE', True),
    ]

    # Compute means per noise level
    noise_means = {}
    for noise in NOISE_ORDER:
        subset = metrics_df[metrics_df['noise_key'] == noise]
        vals = []
        for col, _, invert in radar_metrics:
            v = subset[col].mean()
            vals.append(v)
        noise_means[noise] = vals

    # Normalize to [0, 1] per metric
    all_vals = np.array(list(noise_means.values()))  # (5, 6)
    mins = all_vals.min(axis=0)
    maxs = all_vals.max(axis=0)
    ranges = maxs - mins
    ranges[ranges == 0] = 1

    normalized = {}
    for noise, vals in noise_means.items():
        normed = []
        for i, (_, _, invert) in enumerate(radar_metrics):
            v = (vals[i] - mins[i]) / ranges[i]
            if invert:
                v = 1.0 - v  # flip so outer = better
            normed.append(v)
        normalized[noise] = normed

    # Plot
    labels = [m[1] for m in radar_metrics]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for noise in NOISE_ORDER:
        vals = normalized[noise] + normalized[noise][:1]
        ax.plot(angles, vals, 'o-', label=noise, color=NOISE_COLORS[noise],
                linewidth=1.5, markersize=4)
        ax.fill(angles, vals, alpha=0.08, color=NOISE_COLORS[noise])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7)
    ax.set_title('Normalized Performance by V2I Noise Profile\n(outer = better)',
                 fontsize=11, fontweight='bold', pad=20)
    ax.legend(loc='lower right', bbox_to_anchor=(1.25, -0.05), fontsize=8)

    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig02_radar_noise_profiles')


# --- Figure 3: Timeseries comparison (ideal vs severe) for key scenarios ---
def fig_timeseries_comparison(timeseries, fig_dir):
    """Side-by-side velocity+accel timeseries for ideal vs severe per scenario."""
    key_scenarios = ['Red Light Stop', 'V2I Blackout', 'GP Stress Test', 'Dilemma Zone']

    fig, axes = plt.subplots(len(key_scenarios), 2, figsize=(14, 3.2 * len(key_scenarios)),
                              sharex=False)

    for row, scen in enumerate(key_scenarios):
        for col, noise in enumerate(['Ideal', 'Severe']):
            ax = axes[row, col]
            key = (scen, noise)
            if key not in timeseries:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                continue

            df = timeseries[key]
            t = df['time'].values
            v = df['ego_v'].values
            a = df['accel_cmd'].values

            # Phase background shading
            phases = df['phase_true'].values
            for phase_val, color in PHASE_COLORS.items():
                mask = phases == phase_val
                if mask.any():
                    # Find contiguous regions
                    changes = np.diff(mask.astype(int))
                    starts = np.where(changes == 1)[0] + 1
                    ends = np.where(changes == -1)[0] + 1
                    if mask[0]:
                        starts = np.concatenate([[0], starts])
                    if mask[-1]:
                        ends = np.concatenate([ends, [len(mask)]])
                    for s, e in zip(starts, ends):
                        ax.axvspan(t[s], t[min(e, len(t) - 1)],
                                   alpha=0.12, color=color, linewidth=0)

            # Blackout shading
            if 'is_blackout' in df.columns:
                bl = df['is_blackout'].values.astype(bool)
                if bl.any():
                    changes = np.diff(bl.astype(int))
                    starts = np.where(changes == 1)[0] + 1
                    ends = np.where(changes == -1)[0] + 1
                    if bl[0]:
                        starts = np.concatenate([[0], starts])
                    if bl[-1]:
                        ends = np.concatenate([ends, [len(bl)]])
                    for s, e in zip(starts, ends):
                        ax.axvspan(t[s], t[min(e, len(t) - 1)],
                                   alpha=0.25, color='gray', linewidth=0,
                                   hatch='///')

            ax.plot(t, v, color='#2166ac', label='Velocity (m/s)', linewidth=1.0)
            ax.axhline(20.0, color='#2166ac', linestyle='--', alpha=0.4, linewidth=0.7)

            ax2 = ax.twinx()
            ax2.plot(t, a, color='#b2182b', alpha=0.7, label='Accel (m/s²)',
                     linewidth=0.8)
            ax2.set_ylim(-4, 4)
            ax2.tick_params(axis='y', labelcolor='#b2182b', labelsize=7)
            if col == 1:
                ax2.set_ylabel('Accel (m/s²)', color='#b2182b', fontsize=8)

            ax.set_ylim(-1, 25)
            ax.tick_params(axis='y', labelcolor='#2166ac', labelsize=7)
            if col == 0:
                ax.set_ylabel('Velocity (m/s)', color='#2166ac', fontsize=8)

            title = f'{scen} — {noise}'
            ax.set_title(title, fontsize=9, fontweight='bold')
            if row == len(key_scenarios) - 1:
                ax.set_xlabel('Time (s)', fontsize=8)

    # Shared legend
    legend_elements = [
        Line2D([0], [0], color='#2166ac', label='Velocity'),
        Line2D([0], [0], color='#b2182b', alpha=0.7, label='Acceleration'),
        Line2D([0], [0], color='#2166ac', linestyle='--', alpha=0.4, label='Set Speed'),
        mpatches.Patch(facecolor='#d62728', alpha=0.12, label='Red Phase'),
        mpatches.Patch(facecolor='#2ca02c', alpha=0.12, label='Green Phase'),
        mpatches.Patch(facecolor='#ff7f0e', alpha=0.12, label='Yellow Phase'),
        mpatches.Patch(facecolor='gray', alpha=0.25, hatch='///', label='V2I Blackout'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=8, bbox_to_anchor=(0.5, -0.03))

    fig.suptitle('Velocity & Acceleration Profiles: Ideal vs Severe Noise',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig03_timeseries_ideal_vs_severe')


# --- Figure 4: Box plots — key metrics by noise level ---
def fig_boxplots_by_noise(metrics_df, fig_dir):
    """Box plots showing metric distributions across noise levels."""
    plot_metrics = [
        ('comfort_index_iso2631', 'Comfort Index (ISO 2631-1)'),
        ('rms_jerk_ms3', 'RMS Jerk (m/s³)'),
        ('avg_velocity_ms', 'Average Velocity (m/s)'),
        ('energy_proxy_Jpm', 'Energy Proxy (J/m)'),
        ('velocity_rmse_ms', 'Velocity RMSE (m/s)'),
        ('max_deceleration_ms2', 'Max Deceleration (m/s²)'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    for ax, (metric, title) in zip(axes, plot_metrics):
        data = []
        positions = []
        colors = []
        for i, noise in enumerate(NOISE_ORDER):
            subset = metrics_df[metrics_df['noise_key'] == noise][metric].dropna()
            data.append(subset.values)
            positions.append(i)
            colors.append(NOISE_COLORS[noise])

        bp = ax.boxplot(data, positions=positions, patch_artist=True,
                        widths=0.6, showmeans=True,
                        meanprops=dict(marker='D', markerfacecolor='white',
                                       markeredgecolor='black', markersize=5))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xticks(positions)
        ax.set_xticklabels([n.replace(' ', '\n') for n in NOISE_ORDER],
                           fontsize=7)
        ax.set_title(title, fontsize=9, fontweight='bold')

    fig.suptitle('Metric Distributions Across V2I Noise Profiles',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig04_boxplots_by_noise')


# --- Figure 5: Degradation waterfall ---
def fig_degradation_waterfall(metrics_df, fig_dir):
    """Percentage degradation from Ideal for each noise step."""
    deg_metrics = [
        ('comfort_index_iso2631', 'Comfort Index', True),   # higher = worse
        ('energy_proxy_Jpm', 'Energy', True),
        ('velocity_rmse_ms', 'Vel RMSE', True),
        ('avg_velocity_ms', 'Avg Velocity', False),  # lower = worse
    ]

    fig, axes = plt.subplots(1, len(deg_metrics), figsize=(16, 5))

    for ax, (metric, label, higher_worse) in zip(axes, deg_metrics):
        ideal_vals = {}
        for scen in SCENARIO_ORDER:
            ideal_row = metrics_df[
                (metrics_df['scenario_key'] == scen) &
                (metrics_df['noise_key'] == 'Ideal')
            ]
            if len(ideal_row) > 0:
                ideal_vals[scen] = ideal_row[metric].values[0]

        x = np.arange(len(NOISE_ORDER))
        width = 0.11
        offsets = np.linspace(-0.33, 0.33, len(SCENARIO_ORDER))

        for i, scen in enumerate(SCENARIO_ORDER):
            if scen not in ideal_vals or ideal_vals[scen] == 0:
                continue
            pct_changes = []
            for noise in NOISE_ORDER:
                row = metrics_df[
                    (metrics_df['scenario_key'] == scen) &
                    (metrics_df['noise_key'] == noise)
                ]
                if len(row) > 0:
                    val = row[metric].values[0]
                    if higher_worse:
                        pct = ((val - ideal_vals[scen]) / abs(ideal_vals[scen])) * 100
                    else:
                        pct = ((ideal_vals[scen] - val) / abs(ideal_vals[scen])) * 100
                else:
                    pct = 0
                pct_changes.append(pct)

            ax.bar(x + offsets[i], pct_changes, width,
                   color=SCENARIO_COLORS[scen], alpha=0.8,
                   label=scen if ax == axes[0] else '')

        ax.set_xticks(x)
        ax.set_xticklabels([n.replace(' ', '\n') for n in NOISE_ORDER], fontsize=7)
        ax.set_ylabel('Degradation from Ideal (%)', fontsize=8)
        ax.set_title(f'{label}', fontsize=10, fontweight='bold')
        ax.axhline(0, color='black', linewidth=0.5)

    axes[0].legend(fontsize=6, loc='upper left', ncol=1)
    fig.suptitle('Performance Degradation Relative to Ideal V2I',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig05_degradation_waterfall')


# --- Figure 6: Communication quality impact ---
def fig_comm_quality_scatter(metrics_df, fig_dir):
    """Scatter plots: packet loss / stale data vs comfort and velocity."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    scatter_pairs = [
        (0, 0, 'packet_loss_actual_pct', 'comfort_index_iso2631',
         'Packet Loss (%)', 'Comfort Index'),
        (0, 1, 'packet_loss_actual_pct', 'velocity_rmse_ms',
         'Packet Loss (%)', 'Velocity RMSE (m/s)'),
        (1, 0, 'stale_data_pct', 'rms_jerk_ms3',
         'Stale Data (%)', 'RMS Jerk (m/s³)'),
        (1, 1, 'packet_loss_actual_pct', 'energy_proxy_Jpm',
         'Packet Loss (%)', 'Energy Proxy (J/m)'),
    ]

    for r, c, x_col, y_col, xlabel, ylabel in scatter_pairs:
        ax = axes[r, c]
        for scen in SCENARIO_ORDER:
            subset = metrics_df[metrics_df['scenario_key'] == scen]
            ax.scatter(subset[x_col], subset[y_col],
                       c=SCENARIO_COLORS[scen], label=scen,
                       s=50, alpha=0.8, edgecolors='white', linewidth=0.5)

        # Trend line
        valid = metrics_df[[x_col, y_col]].dropna()
        if len(valid) > 2:
            z = np.polyfit(valid[x_col], valid[y_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(valid[x_col].min(), valid[x_col].max(), 50)
            ax.plot(x_range, p(x_range), '--', color='gray', alpha=0.5, linewidth=1)
            r_val, p_val = scipy_stats.pearsonr(valid[x_col], valid[y_col])
            ax.text(0.97, 0.03, f'r={r_val:.2f}, p={p_val:.3f}',
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=7, style='italic',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)

    axes[0, 0].legend(fontsize=6, loc='upper left', ncol=2)
    fig.suptitle('V2I Communication Quality Impact on Controller Performance',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig06_comm_quality_scatter')


# --- Figure 7: V2I blackout & GP scenarios deep dive ---
def fig_gp_blackout_analysis(timeseries, fig_dir):
    """Detailed analysis of V2I Blackout and GP Stress Test scenarios
    showing sent vs true distance/time during blackouts."""
    scenarios = ['V2I Blackout', 'GP Stress Test']
    noises = ['Ideal', 'SAE Urban', 'Severe']

    fig, axes = plt.subplots(len(scenarios), len(noises),
                              figsize=(15, 3.5 * len(scenarios)))

    for row, scen in enumerate(scenarios):
        for col, noise in enumerate(noises):
            ax = axes[row, col]
            key = (scen, noise)
            if key not in timeseries:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                continue

            df = timeseries[key]
            t = df['time'].values
            dist_true = df['dist_to_inter_true'].values
            dist_sent = df['dist_sent'].values
            bl = df['is_blackout'].values.astype(bool)
            lost = df['packet_lost'].values.astype(bool)

            # Blackout shading
            if bl.any():
                changes = np.diff(bl.astype(int))
                starts = np.where(changes == 1)[0] + 1
                ends = np.where(changes == -1)[0] + 1
                if bl[0]:
                    starts = np.concatenate([[0], starts])
                if bl[-1]:
                    ends = np.concatenate([ends, [len(bl)]])
                for s, e in zip(starts, ends):
                    ax.axvspan(t[s], t[min(e, len(t) - 1)],
                               alpha=0.2, color='gray', hatch='///')

            ax.plot(t, dist_true, color='#2166ac', label='True dist', linewidth=1.0)

            # Plot sent distance only when received
            received = ~lost & ~bl
            ax.scatter(t[received], dist_sent[received],
                       c='#d6604d', s=3, alpha=0.5, label='Sent dist (received)')
            if lost.any():
                ax.scatter(t[lost & ~bl], dist_sent[lost & ~bl],
                           c='#b2182b', s=8, alpha=0.3, marker='x',
                           label='Packet lost')

            ax.set_title(f'{scen} — {noise}', fontsize=9, fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=8)
            if col == 0:
                ax.set_ylabel('Distance to Intersection (m)', fontsize=8)
            ax.tick_params(labelsize=7)

            if row == 0 and col == 0:
                ax.legend(fontsize=6, loc='upper right')

    fig.suptitle('V2I Signal Quality During Blackout Periods: True vs Received Distance',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig07_gp_blackout_analysis')


# --- Figure 8: Comfort analysis per scenario ---
def fig_comfort_analysis(metrics_df, fig_dir):
    """Grouped bar chart of comfort metrics per scenario, grouped by noise."""
    comfort_metrics = [
        ('max_deceleration_ms2', 'Max Decel (m/s²)'),
        ('max_jerk_ms3', 'Max Jerk (m/s³)'),
        ('rms_jerk_ms3', 'RMS Jerk (m/s³)'),
        ('comfort_index_iso2631', 'ISO 2631-1 Index'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.ravel()

    for ax, (metric, title) in zip(axes, comfort_metrics):
        x = np.arange(len(SCENARIO_ORDER))
        width = 0.15
        offsets = np.linspace(-0.3, 0.3, len(NOISE_ORDER))

        for i, noise in enumerate(NOISE_ORDER):
            vals = []
            for scen in SCENARIO_ORDER:
                row = metrics_df[
                    (metrics_df['scenario_key'] == scen) &
                    (metrics_df['noise_key'] == noise)
                ]
                if len(row) > 0:
                    vals.append(abs(row[metric].values[0]))
                else:
                    vals.append(0)

            ax.bar(x + offsets[i], vals, width,
                   color=NOISE_COLORS[noise], alpha=0.85, label=noise)

        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(' ', '\n') for s in SCENARIO_ORDER],
                           fontsize=7)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.tick_params(labelsize=8)

    axes[0].legend(fontsize=7, ncol=3, loc='upper left')
    fig.suptitle('Ride Comfort Metrics Across Scenarios and Noise Profiles',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig08_comfort_analysis')


# --- Figure 9: Urban corridor multi-intersection profile ---
def fig_urban_corridor(timeseries, fig_dir):
    """Detailed position-velocity-phase plot for the urban corridor scenario."""
    fig, axes = plt.subplots(len(NOISE_ORDER), 1,
                              figsize=(14, 3 * len(NOISE_ORDER)),
                              sharex=True)

    intersection_dists = [200, 450, 700, 950, 1200]

    for ax, noise in zip(axes, NOISE_ORDER):
        key = ('Urban Corridor', noise)
        if key not in timeseries:
            continue

        df = timeseries[key]
        t = df['time'].values
        pos = df['ego_x'].values
        vel = df['ego_v'].values
        phase = df['phase_true'].values

        # Phase background
        for phase_val, color in PHASE_COLORS.items():
            mask = phase == phase_val
            if mask.any():
                changes = np.diff(mask.astype(int))
                starts = np.where(changes == 1)[0] + 1
                ends = np.where(changes == -1)[0] + 1
                if mask[0]:
                    starts = np.concatenate([[0], starts])
                if mask[-1]:
                    ends = np.concatenate([ends, [len(mask)]])
                for s, e in zip(starts, ends):
                    ax.axvspan(t[s], t[min(e, len(t) - 1)],
                               alpha=0.1, color=color)

        ax.plot(t, vel, color=NOISE_COLORS[noise], linewidth=1.2)
        ax.axhline(20.0, color='gray', linestyle='--', alpha=0.3, linewidth=0.7)

        # Mark intersection crossings
        for d in intersection_dists:
            crossings = np.where(np.diff(np.sign(pos - d)) != 0)[0]
            for c in crossings:
                ax.axvline(t[c], color='black', alpha=0.2, linewidth=0.5,
                           linestyle=':')

        ax.set_ylabel(f'{noise}\nVel (m/s)', fontsize=8)
        ax.set_ylim(-1, 25)
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel('Time (s)', fontsize=9)
    fig.suptitle('Urban Corridor: Velocity Profiles Across 5 Intersections',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig09_urban_corridor')


# --- Figure 10: Safety summary —  red-light violations & stop distances ---
def fig_safety_summary(metrics_df, fig_dir):
    """Safety metrics: red-light violations and minimum stop distances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Red-light violations
    pivot_viol = metrics_df.pivot(
        index='scenario_key', columns='noise_key', values='red_light_violations'
    ).reindex(
        index=[s for s in SCENARIO_ORDER if s in metrics_df['scenario_key'].values],
        columns=[n for n in NOISE_ORDER if n in metrics_df['noise_key'].values]
    ).fillna(0)

    x = np.arange(len(pivot_viol.index))
    width = 0.15
    offsets = np.linspace(-0.3, 0.3, len(NOISE_ORDER))
    for i, noise in enumerate(NOISE_ORDER):
        if noise in pivot_viol.columns:
            ax1.bar(x + offsets[i], pivot_viol[noise].values, width,
                    color=NOISE_COLORS[noise], alpha=0.85, label=noise)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace(' ', '\n') for s in pivot_viol.index], fontsize=7)
    ax1.set_ylabel('Red-Light Violations', fontsize=9)
    ax1.set_title('Red-Light Violations by Scenario', fontsize=10, fontweight='bold')
    ax1.legend(fontsize=7, ncol=2)
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Minimum stop distance
    stop_data = metrics_df[metrics_df['min_stop_distance_m'].notna()].copy()
    for i, noise in enumerate(NOISE_ORDER):
        subset = stop_data[stop_data['noise_key'] == noise]
        if len(subset) == 0:
            continue
        ax2.scatter(subset['scenario_key'], subset['min_stop_distance_m'],
                    c=NOISE_COLORS[noise], s=80, alpha=0.8, label=noise,
                    edgecolors='white', linewidth=0.5, zorder=3)

    ax2.axhline(0, color='red', linewidth=1, alpha=0.5, linestyle='--')
    ax2.set_ylabel('Min Stop Distance (m)', fontsize=9)
    ax2.set_title('Minimum Stop Distance Before Intersection', fontsize=10,
                  fontweight='bold')
    ax2.tick_params(axis='x', rotation=35, labelsize=7)
    ax2.legend(fontsize=7, ncol=2)

    fig.suptitle('Safety Analysis: Red-Light Compliance & Stop Margin',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig10_safety_summary')


# --- Figure 11: Energy efficiency analysis ---
def fig_energy_analysis(metrics_df, fig_dir):
    """Energy proxy comparison with velocity efficiency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Energy proxy by scenario and noise
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.15
    offsets = np.linspace(-0.3, 0.3, len(NOISE_ORDER))
    for i, noise in enumerate(NOISE_ORDER):
        vals = []
        for scen in SCENARIO_ORDER:
            row = metrics_df[
                (metrics_df['scenario_key'] == scen) &
                (metrics_df['noise_key'] == noise)
            ]
            vals.append(row['energy_proxy_Jpm'].values[0] if len(row) > 0 else 0)
        ax1.bar(x + offsets[i], vals, width,
                color=NOISE_COLORS[noise], alpha=0.85, label=noise)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace(' ', '\n') for s in SCENARIO_ORDER], fontsize=7)
    ax1.set_ylabel('Energy Proxy (J/m)', fontsize=9)
    ax1.set_title('Energy Consumption by Scenario', fontsize=10, fontweight='bold')
    ax1.legend(fontsize=7, ncol=2)

    # Velocity efficiency: time at set speed
    for i, noise in enumerate(NOISE_ORDER):
        vals = []
        for scen in SCENARIO_ORDER:
            row = metrics_df[
                (metrics_df['scenario_key'] == scen) &
                (metrics_df['noise_key'] == noise)
            ]
            vals.append(row['time_at_set_speed_pct'].values[0] if len(row) > 0 else 0)
        ax2.bar(x + offsets[i], vals, width,
                color=NOISE_COLORS[noise], alpha=0.85, label=noise)

    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace(' ', '\n') for s in SCENARIO_ORDER], fontsize=7)
    ax2.set_ylabel('Time at Set Speed (%)', fontsize=9)
    ax2.set_title('Velocity Efficiency by Scenario', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=7, ncol=2)

    fig.suptitle('Energy & Velocity Efficiency Analysis',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig11_energy_analysis')


# --- Figure 12: Acceleration distribution histograms ---
def fig_accel_distributions(timeseries, fig_dir):
    """Acceleration command distributions per noise level (all scenarios combined)."""
    fig, axes = plt.subplots(1, len(NOISE_ORDER), figsize=(16, 4), sharey=True)

    for ax, noise in zip(axes, NOISE_ORDER):
        all_accel = []
        for scen in SCENARIO_ORDER:
            key = (scen, noise)
            if key in timeseries:
                all_accel.extend(timeseries[key]['accel_cmd'].values)

        all_accel = np.array(all_accel)
        ax.hist(all_accel, bins=60, color=NOISE_COLORS[noise], alpha=0.8,
                density=True, edgecolor='white', linewidth=0.3)
        ax.axvline(0, color='black', linewidth=0.5, linestyle='-')
        ax.set_title(f'{noise}\nμ={all_accel.mean():.2f}, σ={all_accel.std():.2f}',
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Accel (m/s²)', fontsize=8)
        if ax == axes[0]:
            ax.set_ylabel('Density', fontsize=8)
        ax.tick_params(labelsize=7)

    fig.suptitle('Acceleration Command Distributions by Noise Profile',
                 fontsize=12, fontweight='bold', y=1.03)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig12_accel_distributions')


# --- Figure 13: Position-velocity phase portraits ---
def fig_phase_portraits(timeseries, fig_dir):
    """Phase portrait (position vs velocity) for key scenarios."""
    key_scenarios = ['Red Light Stop', 'GLOSA Advisory', 'V2I Blackout', 'GP Stress Test']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for ax, scen in zip(axes, key_scenarios):
        for noise in NOISE_ORDER:
            key = (scen, noise)
            if key not in timeseries:
                continue
            df = timeseries[key]
            ax.plot(df['ego_x'].values, df['ego_v'].values,
                    color=NOISE_COLORS[noise], alpha=0.7, linewidth=1.0,
                    label=noise)

        ax.set_xlabel('Position (m)', fontsize=9)
        ax.set_ylabel('Velocity (m/s)', fontsize=9)
        ax.set_title(scen, fontsize=10, fontweight='bold')
        ax.tick_params(labelsize=8)

    axes[0].legend(fontsize=7, loc='best')
    fig.suptitle('Position-Velocity Phase Portraits',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig13_phase_portraits')


# --- Figure 14: Stale/lost data timeline for GP scenarios ---
def fig_data_quality_timeline(timeseries, fig_dir):
    """Timeline showing packet loss, stale data, and blackout events."""
    scenarios = ['V2I Blackout', 'GP Stress Test']
    noises = ['ETSI Nominal', 'SAE Urban', 'IEEE Degraded', 'Severe']

    fig, axes = plt.subplots(len(scenarios), len(noises),
                              figsize=(16, 2.5 * len(scenarios)))

    for row, scen in enumerate(scenarios):
        for col, noise in enumerate(noises):
            ax = axes[row, col]
            key = (scen, noise)
            if key not in timeseries:
                continue

            df = timeseries[key]
            t = df['time'].values

            # Plot as event markers
            lost = df['packet_lost'].values.astype(bool)
            stale = df['is_stale'].values.astype(bool)
            blackout = df['is_blackout'].values.astype(bool)

            y_bl = np.where(blackout, 3, np.nan)
            y_lost = np.where(lost & ~blackout, 2, np.nan)
            y_stale = np.where(stale & ~lost & ~blackout, 1, np.nan)

            ax.scatter(t, y_bl, c='gray', s=2, alpha=0.5, marker='s')
            ax.scatter(t, y_lost, c='#d62728', s=2, alpha=0.5, marker='|')
            ax.scatter(t, y_stale, c='#ff7f0e', s=2, alpha=0.5, marker='|')

            ax.set_yticks([1, 2, 3])
            ax.set_yticklabels(['Stale', 'Lost', 'Blackout'], fontsize=7)
            ax.set_ylim(0.5, 3.5)
            ax.set_title(f'{scen} — {noise}', fontsize=8, fontweight='bold')
            if row == len(scenarios) - 1:
                ax.set_xlabel('Time (s)', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(axis='y', alpha=0.2)

    fig.suptitle('V2I Data Quality Timeline: Blackout, Packet Loss, and Stale Data Events',
                 fontsize=11, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig14_data_quality_timeline')


# --- Figure 15: Summary bar chart — overall performance index ---
def fig_overall_performance_index(metrics_df, fig_dir):
    """Composite performance index combining safety, comfort, efficiency."""
    # Normalize each metric to [0,1] (0=worst, 1=best)
    index_metrics = {
        'comfort_index_iso2631': True,   # invert: lower = better
        'energy_proxy_Jpm': True,
        'velocity_rmse_ms': True,
        'avg_velocity_ms': False,         # higher = better
        'time_at_set_speed_pct': False,
    }

    df = metrics_df.copy()
    for col, invert in index_metrics.items():
        vals = df[col]
        vmin, vmax = vals.min(), vals.max()
        if vmax - vmin == 0:
            df[f'{col}_norm'] = 1.0
        elif invert:
            df[f'{col}_norm'] = 1.0 - (vals - vmin) / (vmax - vmin)
        else:
            df[f'{col}_norm'] = (vals - vmin) / (vmax - vmin)

    norm_cols = [f'{c}_norm' for c in index_metrics]
    # Add safety bonus (no violations = 1.0, any = 0.0)
    df['safety_norm'] = (df['red_light_violations'] == 0).astype(float)
    norm_cols.append('safety_norm')

    df['perf_index'] = df[norm_cols].mean(axis=1)

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(SCENARIO_ORDER))
    width = 0.15
    offsets = np.linspace(-0.3, 0.3, len(NOISE_ORDER))

    for i, noise in enumerate(NOISE_ORDER):
        vals = []
        for scen in SCENARIO_ORDER:
            row = df[(df['scenario_key'] == scen) & (df['noise_key'] == noise)]
            vals.append(row['perf_index'].values[0] if len(row) > 0 else 0)
        ax.bar(x + offsets[i], vals, width,
               color=NOISE_COLORS[noise], alpha=0.85, label=noise)

    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_ORDER, fontsize=8, rotation=15, ha='right')
    ax.set_ylabel('Composite Performance Index (0–1)', fontsize=10)
    ax.set_title('Overall GP-MPC Performance Index\n'
                 '(Safety + Comfort + Efficiency + Energy)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, ncol=5, loc='upper right')
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    save_fig(fig, fig_dir, 'fig15_overall_performance_index')


# ================================================================
# MAIN
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description='AIN GP-MPC Batch Log Analysis for Research Paper')
    parser.add_argument('--batch', type=str, default=None,
                        help='Path to batch directory')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for figures and tables')
    args = parser.parse_args()

    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, 'sim_logs')

    if args.batch:
        batch_dir = args.batch
    else:
        batch_dir = find_latest_batch(log_dir)

    batch_name = os.path.basename(batch_dir)
    if args.output:
        output_dir = args.output
    else:
        output_dir = os.path.join(script_dir, 'analysis_output', batch_name)

    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print(f"AIN GP-MPC Batch Analysis")
    print(f"{'=' * 50}")
    print(f"Batch:  {batch_dir}")
    print(f"Output: {output_dir}")

    # Load data
    print("\nLoading data...")
    metrics_df, timeseries = load_all_runs(batch_dir)
    print(f"  Loaded {len(metrics_df)} metric records")
    print(f"  Loaded {len(timeseries)} timeseries")

    # Statistics
    print("\nComputing statistics...")
    stats_text = compute_statistics(metrics_df)
    stats_path = os.path.join(output_dir, 'statistics.txt')
    with open(stats_path, 'w') as f:
        f.write(stats_text)
    print(f"  Saved to {stats_path}")

    # LaTeX tables
    print("\nGenerating LaTeX tables...")
    generate_latex_tables(metrics_df, output_dir)

    # Figures
    print("\nGenerating figures...")
    fig_performance_heatmaps(metrics_df, fig_dir)
    fig_radar_by_noise(metrics_df, fig_dir)
    fig_timeseries_comparison(timeseries, fig_dir)
    fig_boxplots_by_noise(metrics_df, fig_dir)
    fig_degradation_waterfall(metrics_df, fig_dir)
    fig_comm_quality_scatter(metrics_df, fig_dir)
    fig_gp_blackout_analysis(timeseries, fig_dir)
    fig_comfort_analysis(metrics_df, fig_dir)
    fig_urban_corridor(timeseries, fig_dir)
    fig_safety_summary(metrics_df, fig_dir)
    fig_energy_analysis(metrics_df, fig_dir)
    fig_accel_distributions(timeseries, fig_dir)
    fig_phase_portraits(timeseries, fig_dir)
    fig_data_quality_timeline(timeseries, fig_dir)
    fig_overall_performance_index(metrics_df, fig_dir)

    # Print statistics to console
    print(f"\n{stats_text}")

    print(f"\n{'=' * 50}")
    print(f"Analysis complete. Output in: {output_dir}")
    print(f"  figures/    — 15 figures (PDF + PNG)")
    print(f"  tables/     — LaTeX tables")
    print(f"  statistics.txt")


if __name__ == '__main__':
    main()
