import os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def trace_mean_qoe(folder, pat, prefix):
    out = {}
    for f in glob.glob(os.path.join(folder, pat)):
        name = os.path.basename(f)[len(prefix):]
        rs = [float(l.split()[-1]) for l in open(f) if len(l.split()) >= 7]
        if rs:
            out[name] = np.mean(rs)
    return out

datasets = [('results_A', 'Dataset A: norway_bus (n=142)'),
            ('results_B', 'Dataset B: bus.ljansbakken (n=127)')]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (folder, title) in zip(axes, datasets):
    rl  = trace_mean_qoe(folder, 'log_sim_rl_*',  'log_sim_rl_')
    mpc = trace_mean_qoe(folder, 'log_sim_mpc_*', 'log_sim_mpc_')
    common = sorted(set(rl) & set(mpc))
    xs = np.array([mpc[k] for k in common])
    ys = np.array([rl[k]  for k in common])

    ax.scatter(xs, ys, s=18, alpha=0.6, color='#d62728', edgecolors='none')
    lims = [min(xs.min(), ys.min())-0.2, max(xs.max(), ys.max())+0.2]
    ax.plot(lims, lims, 'k--', linewidth=1, label='y = x (tie)')
    ax.set_xlim(-1, 2.5); ax.set_ylim(-1, 2.5)
    ax.set_xlabel('robustMPC  avg QoE')
    ax.set_ylabel('Pensieve(RL)  avg QoE')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='upper left')

    wins = (ys > xs).sum()
    ties = (ys == xs).sum()
    losses = (ys < xs).sum()
    print("%s: RL wins %d, ties %d, loses %d  (RL wins %.1f%% of traces)" %
          (title, wins, ties, losses, 100.0*wins/len(common)))

plt.suptitle('Per-trace QoE: Pensieve vs robustMPC (above line = Pensieve wins)', fontsize=12)
plt.tight_layout()
plt.savefig('scatter_rl_vs_mpc.png', dpi=130)
print("\nsaved scatter_rl_vs_mpc.png")
