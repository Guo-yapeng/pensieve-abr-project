import os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REBUF_PENALTY = 4.3
SMOOTH_PENALTY = 1.0
BITRATE = [300, 750, 1200, 1850, 2850, 4300]

def qoe_per_trace(path):
    """Recompute total QoE for one trace log.
    log columns: time, bitrate_kbps, buffer, rebuffer, chunk_size, download_time, reward"""
    br, rb, last_br = [], [], None
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            b = float(parts[1])
            r = float(parts[3])
            br.append(b)
            rb.append(r)
    # QoE sum = sum(br/1000 - 4.3*rebuffer - |delta_br|/1000)
    total = 0.0
    for i, b in enumerate(br):
        total += b/1000.0
        total -= REBUF_PENALTY * rb[i]
        if i > 0:
            total -= SMOOTH_PENALTY * abs(b - br[i-1])/1000.0
    # average per chunk
    return total / max(1, len(br))

schemes = {'Pensieve(RL)': 'log_sim_rl_*',
           'robustMPC':    'log_sim_mpc_*',
           'BBA':          'log_sim_bb_*'}

results = {}
for name, pat in schemes.items():
    files = sorted(glob.glob('./results/' + pat))
    qs = [qoe_per_trace(f) for f in files]
    results[name] = (np.mean(qs), np.std(qs), len(qs))
    print("%-14s  mean QoE/chunk = %.3f   std=%.3f   n=%d" % (name, results[name][0], results[name][1], results[name][2]))

# bar chart
names = list(results.keys())
means = [results[n][0] for n in names]
stds  = [results[n][1] for n in names]
colors = ['#d62728', '#1f77b4', '#2ca02c']

plt.figure(figsize=(6,4))
bars = plt.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.8)
plt.ylabel('Average QoE per chunk (Mbps·s)')
plt.title('Pensieve vs baselines on synthetic traces')
plt.grid(axis='y', alpha=0.3)
for b, m in zip(bars, means):
    plt.text(b.get_x()+b.get_width()/2, m, '%.2f' % m, ha='center', va='bottom')
plt.tight_layout()
plt.savefig('qoe_comparison.png', dpi=120)
print("saved qoe_comparison.png")
