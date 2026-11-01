# 基于强化学习的自适应视频流（ABR）算法复现与 EAS 集成改造

> 复现 SIGCOMM 2017 经典论文 *Neural Adaptive Video Streaming with Pensieve*，并借鉴 IEEE TMC 2020 论文 *Ensemble Adaptive Streaming (EAS)* 的思想，将单一 RL 模型改造为按网络条件分类的多模型集成系统。

---

## 一、项目背景

视频流媒体占全球互联网流量的绝大部分，其核心技术是 **ABR（Adaptive Bitrate Streaming，自适应码率）算法**——根据实时网络带宽和播放缓冲区大小，动态选择视频块（chunk）的码率，在"画面清晰度、卡顿、码率跳变"三者之间做权衡。

传统 ABR 算法（BBA、MPC）依赖人工设计的规则和带宽预测模型，在波动剧烈的移动网络中表现不稳定。Pensieve 提出用 **深度强化学习（A3C）** 直接从历史观测中学习码率决策策略，无需人工建模。本项目完整复现了 Pensieve，并进一步探索了 EAS 集成范式。

---

## 二、技术栈

| 类别 | 技术 |
|------|------|
| 强化学习 | A3C（Asynchronous Advantage Actor-Critic）、策略梯度、TD 误差、熵正则化 |
| 深度学习 | TensorFlow 1.15、TFLearn、1D-CNN、全连接网络 |
| 编程语言 | Python 3.6（原项目为 Python 2.7，完成全量迁移） |
| 工程工具 | Conda、Git、多进程（multiprocessing）、Matplotlib |
| 仿真环境 | Mahimahi 风格 trace 驱动的网络仿真器 |

---

## 三、核心工作

### 1. 遗留代码的 Python 2 → Python 3 全量迁移

原仓库为 2017 年 Python 2.7 + TensorFlow 1.1 代码，且 Windows 平台无对应二进制包。独立完成：
- `xrange→range`、`print` 语法、字符串/字节流处理、文件打开模式等全量兼容改造
- 修复 `env.py` 中 Tab/空格缩进混用导致的 `TabError`
- 搭建 Python 3.6 + TensorFlow 1.15 + TFLearn 可运行环境，训练与测试流程全部跑通

### 2. 复现 RL / MPC / BBA 三方对比实验

- 基于真实网络 trace（Norway 3G 车载、FCC 宽带等数据集），在统一仿真框架下对比三类算法
- 编写 `quick_stats.py`、`plot_cdf.py`、`plot_scatter.py` 等分析工具，计算平均 QoE 与累积分布（CDF）
- 复现 C++ 版 DP oracle（动态规划离线最优），作为性能上界参照

### 3. 从零实现 A3C 训练并完成 50k epochs 训练

- 深入理解并改造 Actor-Critic 双网络结构，配置 4 个并行 worker 异步采样
- 完成 50,000 epochs 训练，掌握策略梯度、优势函数、熵正则化衰减等完整机制

### 4. 借鉴 EAS 思想设计多模型集成系统（核心拓展）

EAS 的核心观点：**没有单一模型能在所有网络条件下最优**。据此实现：
- 编写吞吐量分析脚本，计算每个 trace 的平均吞吐量，将训练数据按吞吐量自动分为低/中/高三组
- 为每组数据分别训练一个专门的 ABR 模型（共 3 个）
- 实现运行时分类器：前 4 个 chunk 采集带宽数据估计当前网络类型，动态加载对应模型（intra-stream estimation）
- 完整搭建 `rl_eas_test.py` 集成推理流程

---

## 四、系统架构与算法原理

### 4.1 状态表示

状态为 6×8 矩阵（6 类特征 × 过去 8 步历史）：

| 行 | 特征 | 处理方式 |
|----|------|----------|
| 0 | 上一帧码率 | 取最新值，全连接 |
| 1 | 当前缓冲区大小 | 取最新值，全连接 |
| 2 | 重缓冲时间序列 | 1D 卷积 |
| 3 | 历史带宽序列 | 1D 卷积 |
| 4 | 未来 chunk 大小 / 剩余 chunk 数 | 1D 卷积 + 全连接 |

### 4.2 QoE 奖励函数

$$R = \text{bitrate} - 4.3 \times \text{rebuffer\_time} - 1.0 \times |\text{bitrate}_t - \text{bitrate}_{t-1}|$$

三项分别对应视频质量、卡顿惩罚、码率平滑度。

### 4.3 A3C 训练机制

- **Actor（演员）**：输出 6 档码率的概率分布（softmax），按策略梯度更新，TD 误差作为优势函数权重
- **Critic（评论家）**：输出状态价值 V(s)，以 MSE 拟合实际回报，为 Actor 提供"动作好坏"的评价
- **熵正则化**：在 loss 中加入策略熵项，鼓励探索、避免过早收敛，权重从 1 衰减到 0.1
- **异步训练**：多个 worker 进程独立采样，定期与中央参数同步，降低样本相关性

---

## 五、实验结果

### 主要 QoE 对比（Norway 车载 trace，142 条）

| 算法 | 平均 QoE |
|------|----------|
| 官方预训练 Pensieve | 43.47 |
| MPC | 41.19 |
| BBA | 13.35 |

### 关键发现

- 官方预训练 RL 模型优于 MPC，验证了强化学习在 ABR 场景的有效性
- 复现的提升幅度（约 5%）小于论文报告的 12–25%，经 GitHub issue 与源码核实：公开仓库仅提供 sample subset，且论文数据主要基于 QoE_hd 指标
- DP oracle 显著高于所有在线算法，量化了"未来信息"带来的性能上界差距
- EAS 集成实验表明：在训练数据量有限（每组仅 20+ trace）时，模型拆分导致单模型训练不充分，效果反而下降——这反向印证了 EAS 论文对大规模数据的依赖，是重要的工程经验

---

## 六、项目收获

- 系统掌握了强化学习 Actor-Critic 框架、策略梯度定理、TD 学习、探索-利用平衡等核心理论
- 具备了独立复现顶会论文、排查遗留代码、搭建深度学习训练环境的完整工程能力
- 学会用数据驱动方法替代人工启发式规则，并理解了数据规模对模型性能的决定性影响
- 锻炼了论文精读、公式推导与代码逐行对照分析的科研能力

---

## 七、目录结构

```
pensieve-abr-project/
├── README.md                     # 项目经历主文档
├── sim/                          # 训练代码
│   ├── multi_agent.py            # A3C 多进程训练入口（支持命令行参数）
│   ├── a3c.py                    # Actor/Critic 网络定义
│   ├── env.py                    # 网络仿真环境
│   ├── analyze_trace_throughput.py  # EAS: 吞吐量分析与分组
│   ├── split_traces.py           # EAS: trace 分组脚本
│   └── ...
├── test/                         # 测试与对比实验
│   ├── rl_no_training.py         # 单模型 RL 测试
│   ├── rl_eas_test.py            # EAS 集成推理（网络分类+模型切换）
│   ├── mpc.py / bb.py            # MPC / BBA 对比算法
│   ├── plot_results.py / plot_cdf.py  # 可视化
│   ├── compare_eas.py            # EAS 对比分析
│   └── models/                   # 三个 EAS 专门模型 checkpoint
└── docs/                         # 论文研读文档
    ├── Pensieve论文研读总结.md
    ├── Pensieve论文深度精读报告.md
    └── Pensieve论文解读笔记.md
```

---

## 八、快速开始

```bash
# 环境
conda create -n pensieve python=3.6
conda activate pensieve
pip install tensorflow==1.15.0 tflearn==0.5.0 numpy==1.16.6 matplotlib==3.1.3

# A3C 训练（可指定 trace 目录与保存路径）
python sim/multi_agent.py --trace_dir ./cooked_traces/ --save_dir ./results --total_epochs 50000

# EAS 集成测试
python test/rl_eas_test.py
```
