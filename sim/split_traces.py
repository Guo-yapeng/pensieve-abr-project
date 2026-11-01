# -*- coding: utf-8 -*-
"""
把 cooked_traces 里的文件按吞吐量分组复制到 low/mid/high 三个目录
"""
import os
import json
import shutil

# 读取分组结果
with open('./trace_groups.json', 'r') as f:
    groups = json.load(f)

src_dir = './cooked_traces'

# 复制低吞吐量组
for fname in groups['low']:
    src = os.path.join(src_dir, fname)
    dst = os.path.join('./cooked_traces_low', fname)
    shutil.copy2(src, dst)

# 复制中吞吐量组
for fname in groups['mid']:
    src = os.path.join(src_dir, fname)
    dst = os.path.join('./cooked_traces_mid', fname)
    shutil.copy2(src, dst)

# 复制高吞吐量组
for fname in groups['high']:
    src = os.path.join(src_dir, fname)
    dst = os.path.join('./cooked_traces_high', fname)
    shutil.copy2(src, dst)

print(f"低吞吐量组: {len(groups['low'])} 个文件")
print(f"中吞吐量组: {len(groups['mid'])} 个文件")
print(f"高吞吐量组: {len(groups['high'])} 个文件")
print("复制完成！")
