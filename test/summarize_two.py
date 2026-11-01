import os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REBUF_PENALTY = 4.3
SMOOTH_PENALTY = 1.0

def qoe_per_trace(path):
    br, rb = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            br.append(float(parts[1]))
            rb.append(float(parts[3]))
    total = 0.0
    for i, b in enumerate(br):
        total += b/1000.0
        total -= REBUF_PENALTY * rb[i]
        if i > 0:
            total -= SMOOTH_PENALTY * abs(b - br[i-1])/1000.0
    return total / max(1, len(br))

schemes = [('Pensieve(RL)', 'log_sim_rl_*', '#d62728'),
           ('robustMPC',    'log_sim_mpc_*', '#1f77b4'),
           ('BBA',          'log_sim_bb_*',  '#2ca02c')]

datasets = [('results_A', 'Dataset A: HSDPA (norway_bus, n=142)'),
            ('results_B', 'Dataset B: HSDPA (bus.ljansbakken, n=127)')]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
summary_rows = []

for ax, (folder, title) in zip(axes, datasets):
    names, means, stds, colors = [], [], [], []
    for name, pat, color in schemes:
        files = sorted(glob.glob(os.path.join(folder, pat)))
        qs = [qoe_per_trace(f) for f in files]
        m, s = np.mean(qs), np.std(qs)
        names.append(name); means.append(m); stds.append(s); colors.append(color)
        summary_rows.append((title.split(':')[0], name, m, s, len(files)))
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=15)
    for b, m in zip(bars, means):
        ax.text(b.get_x()+b.get_width()/2, m, '%.3f' % m, ha='center', va='bottom', fontsize=9)

axes[0].set_ylabel('Avg QoE per chunk (Mbps·s)')
plt.suptitle('Pensieve vs baselines on two HSDPA trace sets (cf. Fig.7)', fontsize=12)
plt.tight_layout()
plt.savefig('qoe_two_datasets.png', dpi=130)
print("saved qoe_two_datasets.png")
print()
print("%-8s  %-14s  %8s  %8s  n" % ("dataset","scheme","mean","std"))
for ds, name, m, s, n in summary_rows:
    print("%-8s  %-14s  %8.3f  %8.3f  %d" % (ds, name, m, s, n))
