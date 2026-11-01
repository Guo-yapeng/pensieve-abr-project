import os, numpy as np

OUT = './cooked_traces/'
if not os.path.exists(OUT):
    os.makedirs(OUT)

np.random.seed(0)
N_TRACES = 60
LEN = 1200  # seconds

for i in range(N_TRACES):
    # random-walk bandwidth around 0.5..5 Mbps
    bw = np.random.uniform(0.8, 4.5)
    rows = []
    t = 0.0
    while t < LEN:
        bw += np.random.normal(0, 0.15)
        bw = max(0.2, min(6.0, bw))
        rows.append("%.1f %.4f" % (t, bw))
        t += 1.0
    with open(OUT + 'trace_%03d' % i, 'w') as f:
        f.write('\n'.join(rows) + '\n')

print("generated", N_TRACES, "traces in", OUT)
