# -*- coding: utf-8 -*-
"""
分析 cooked_traces 目录下每个 trace 文件的平均吞吐量
按吞吐量排序，分成 low/mid/high 三组
"""
import os
import numpy as np

trace_dir = './cooked_traces'
trace_files = [f for f in os.listdir(trace_dir) if f.endswith('.log')]

print(f"共找到 {len(trace_files)} 个 trace 文件")
print("=" * 60)

results = []

for fname in trace_files:
    fpath = os.path.join(trace_dir, fname)
    with open(fpath, 'r') as f:
        lines = f.readlines()
    
    # cooked trace 格式：第一行是时间间隔，后面是吞吐量（kbps）
    # 格式：time1\tthroughput1\ntime2\tthroughput2...
    throughputs = []
    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            try:
                bw = float(parts[1])
                throughputs.append(bw)
            except:
                pass
    
    if len(throughputs) > 0:
        # cooked trace 里的 bw 单位是 MB/s，转换成 Mbps（乘以 8）
        avg_bw_mbps = np.mean(throughputs) * 8
        results.append((fname, avg_bw_mbps))

# 按平均吞吐量排序
results.sort(key=lambda x: x[1])

print("\n吞吐量从低到高排序：")
print(f"{'文件名':<70} {'平均吞吐量(Mbps)':>15}")
print("-" * 90)

for fname, avg_bw in results:
    print(f"{fname:<70} {avg_bw:>15.3f}")

print("\n" + "=" * 60)
print(f"吞吐量范围: {results[0][1]:.3f} Mbps ~ {results[-1][1]:.3f} Mbps")
print(f"中位数: {np.median([r[1] for r in results]):.3f} Mbps")
print(f"平均值: {np.mean([r[1] for r in results]):.3f} Mbps")

# 分成 3 组
n = len(results)
low = results[:n//3]
mid = results[n//3:2*n//3]
high = results[2*n//3:]

print(f"\n按吞吐量三等分分组：")
print(f"  低吞吐量组: {len(low)} 个文件, 范围 {low[0][1]:.3f} ~ {low[-1][1]:.3f} Mbps")
print(f"  中吞吐量组: {len(mid)} 个文件, 范围 {mid[0][1]:.3f} ~ {mid[-1][1]:.3f} Mbps")
print(f"  高吞吐量组: {len(high)} 个文件, 范围 {high[0][1]:.3f} ~ {high[-1][1]:.3f} Mbps")

# 保存分组结果
import json
groups = {
    'low': [f[0] for f in low],
    'mid': [f[0] for f in mid],
    'high': [f[0] for f in high],
    'thresholds': {
        'low_max': low[-1][1],
        'mid_max': mid[-1][1]
    }
}

with open('./trace_groups.json', 'w') as f:
    json.dump(groups, f, indent=2)

print(f"\n分组结果已保存到 trace_groups.json")
