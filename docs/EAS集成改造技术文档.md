# EAS 集成改造技术文档

> 借鉴 *Ensemble Adaptive Streaming — A New Paradigm to Generate Streaming Algorithms via Specializations*（IEEE TMC 2020）第四章思想，对 Pensieve 进行多模型集成改造。

---

## 一、EAS 核心思想

论文通过实验发现：单一 ABR 算法无法在所有网络条件下都表现良好。不同吞吐量等级下，最优决策逻辑存在本质差异。

EAS 提出：
1. **Network Differentiator（网络区分器 ND）**：选择会话平均吞吐量作为区分指标，将网络环境划分为若干类别
2. **专门化（Specialization）**：为每个网络类别训练一个专门的 ABR 算法
3. **运行时匹配**：播放时先估计当前网络属于哪一类，再调用对应模型

---

## 二、改造实现

### 2.1 数据分组

- `analyze_trace_throughput.py`：读取全部 trace，计算每个文件的平均吞吐量（原始单位 MB/s，乘以 8 换算为 Mbps），按吞吐量排序后三等分
- `split_traces.py`：依据 `trace_groups.json` 将文件复制到 `cooked_traces_low/mid/high` 三个目录

分组结果（68 个 trace）：

| 分组 | 文件数 | 吞吐量范围 |
|------|--------|-----------|
| 低 | 22 | 1.0 ~ 6.9 Mbps |
| 中 | 23 | 7.0 ~ 13.3 Mbps |
| 高 | 23 | 13.4 ~ 28.8 Mbps |

### 2.2 训练脚本改造

`multi_agent.py` 增加命令行参数：
- `--trace_dir`：指定训练 trace 目录
- `--save_dir`：指定模型保存目录
- `--total_epochs`：指定训练轮数

三组数据分别训练，得到 `model_low/mid/high.ckpt`。

### 2.3 运行时集成（Intra-stream Estimation）

`rl_eas_test.py` 流程：
1. 前 `WARMUP_CHUNKS=4` 个 chunk 使用最低码率，安全采集带宽数据
2. 第 4 步结束后计算平均带宽，按阈值（6.9 / 13.3 Mbps）判定网络类型
3. 加载对应 checkpoint
4. 后续 chunk 由当前模型进行决策
5. 每个新视频开始时重置分类状态

---

## 三、结果与反思

### 实验结果

| 算法 | 平均 QoE |
|------|----------|
| EAS 集成（3 专门模型） | 1.69 |
| 单模型 Pensieve（全部数据训练） | 14.15 |

### 原因分析

EAS 效果不及单模型，并非方法本身错误，而是实验条件限制：

1. **数据量不足**：拆分后每组仅 22~23 个 trace，相比原单模型的 68 个，训练数据缩减为 1/3，模型无法充分学习
2. **训练/测试分布不匹配**：训练用 bus.ljansbakken trace，测试用 norway_bus trace，本就存在域差异
3. **EAS 论文的数据基础**：原论文使用 30 天、每类数百条 trace 的大规模数据，专门化优势才得以体现

### 工程经验

- 模型集成/专门化的收益建立在充足数据之上，数据稀疏时简单模型反而更稳健
- 可行的改进方向：以通用预训练模型为起点做微调（而非从头训练）、减少分组数量、引入元学习实现快速适应
