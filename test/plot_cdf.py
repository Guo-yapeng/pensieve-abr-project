import os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def trace_rewards(folder, pat):
    """Return list of per-chunk mean QoE, one per trace file."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, pat))):
        rs = []
        with open(f) as fh:
            for line in fh:
                p = line.split()
                if len(p) >= 7:
                    rs.append(float(p[-1]))
        if rs:
            out.append(np.mean(rs))
    return np.array(out)

def plot_cdf(ax, data, label, color):
    xs = np.sort(data)
    ys = np.arange(1, len(xs)+1) / len(xs)
    ax.plot(xs, ys, label=label, color=color, linewidth=2)

schemes = [('log_sim_rl_*',  'Pensieve(RL)', '#d62728'),
           ('log_sim_mpc_*', 'robustMPC',   '#1f77b4'),
           ('log_sim_bb_*',  'BBA',         '#2ca02c')]

datasets = [('results_A', 'Dataset A: HSDPA norway_bus (n=142)'),
            ('results_B', 'Dataset B: HSDPA bus.ljansbakken (n=127)')]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, (folder, title) in zip(axes, datasets):
    for pat, label, color in schemes:
        d = trace_rewards(folder, pat)
        plot_cdf(ax, d, label, color)
        print("%-45s %-14s mean=%.3f median=%.3f n=%d" % (title, label, d.mean(), np.median(d), len(d)))
    ax.set_xlabel('Average QoE per chunk')
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.0, 2.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
axes[0].set_ylabel('CDF (fraction of traces)')
plt.suptitle('CDF of per-trace average QoE (cf. Pensieve Fig.8/9)', fontsize=12)
plt.tight_layout()
plt.savefig('qoe_cdf.png', dpi=130)
print("\nsaved qoe_cdf.png")
