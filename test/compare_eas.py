# -*- coding: utf-8 -*-
import os
import numpy as np

def calc_avg_qoe(result_dir, prefix):
    total_reward = 0.0
    count = 0
    for fname in os.listdir(result_dir):
        if fname.startswith(prefix):
            fpath = os.path.join(result_dir, fname)
            with open(fpath, 'r') as f:
                lines = f.readlines()
            file_reward = 0.0
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) >= 7:
                    try:
                        reward = float(parts[6])
                        file_reward += reward
                    except:
                        pass
            total_reward += file_reward
            count += 1
    return total_reward / count if count > 0 else 0, count


# EAS 结果
eas_qoe, eas_count = calc_avg_qoe('./results_eas', 'log_sim_rl_eas_')
print(f"EAS Pensieve: avg QoE = {eas_qoe:.2f} (n={eas_count})")

# 原来的单模型 RL 结果（我们之前训练的 50k epochs 的那个）
rl_qoe, rl_count = calc_avg_qoe('./results', 'log_sim_rl_')
print(f"Original Pensieve (single model): avg QoE = {rl_qoe:.2f} (n={rl_count})")

# MPC 结果
mpc_qoe, mpc_count = calc_avg_qoe('./results', 'log_sim_mpc_')
print(f"MPC: avg QoE = {mpc_qoe:.2f} (n={mpc_count})")

# BBA 结果
bba_qoe, bba_count = calc_avg_qoe('./results', 'log_sim_bb_')
print(f"BBA: avg QoE = {bba_qoe:.2f} (n={bba_count})")

print("\n" + "="*50)
if rl_qoe > 0:
    improvement = (eas_qoe - rl_qoe) / rl_qoe * 100
    print(f"EAS vs Original RL: {improvement:+.2f}%")
