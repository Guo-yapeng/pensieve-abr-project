import os, numpy as np
VIDEO_LEN = 48
rewards = {}
for scheme in ['sim_rl', 'sim_mpc', 'sim_bb']:
    rewards[scheme] = []
    files = [f for f in os.listdir('./results/') if f.startswith('log_' + scheme + '_')]
    for f in files:
        with open('./results/' + f) as fh:
            lines = fh.readlines()
        s = 0
        for i, line in enumerate(lines):
            if i == 0 or i >= VIDEO_LEN:
                continue
            cols = line.split()
            s += float(cols[6])
        rewards[scheme].append(s)
    print('%s: mean = %.2f, n = %d' % (scheme, np.mean(rewards[scheme]), len(rewards[scheme])))

rl_mean = np.mean(rewards['sim_rl'])
mpc_mean = np.mean(rewards['sim_mpc'])
bb_mean = np.mean(rewards['sim_bb'])
print('RL vs MPC improvement: %.1f%%' % ((rl_mean - mpc_mean) / mpc_mean * 100))
print('RL vs BBA improvement: %.1f%%' % ((rl_mean - bb_mean) / bb_mean * 100))
