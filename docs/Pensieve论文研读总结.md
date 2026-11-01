# Pensieve 论文研读总结

> **论文**：Neural Adaptive Video Streaming with Pensieve  
> **作者**：Hongzi Mao, Ravi Netravali, Mohammad Alizadeh, Shinjer Kannan  
> **发表会议**：SIGCOMM 2017  
> **核心贡献**：提出用深度强化学习（A3C）生成 ABR（自适应码率）算法，替代传统基于启发式或模型预测的方法

---

## 一、核心思想

Pensieve 的核心观点是：**ABR 决策不应该靠人工设计规则，而应该从数据中学出来。**

传统 ABR 算法（BBA、MPC）都依赖人工设计的模型和假设：
- BBA：假设 buffer 越大越好，按 buffer 大小选码率
- MPC：假设未来带宽等于过去带宽的调和平均，枚举未来几步选最优

Pensieve 完全不依赖这些人工假设，而是：
1. 把历史观测（过去 8 步的带宽、chunk 大小、buffer 大小等）喂给神经网络
2. 网络直接输出 6 档码率的概率分布
3. 通过强化学习（A3C）不断优化策略，目标是最大化 QoE

> 论文原话："Pensieve does not rely on pre-programmed models or assumptions about the environment. Instead, it learns to make ABR decisions solely through observations of the resulting performance of past decisions."

---

## 二、系统架构

### 2.1 状态表示（State）

状态是一个 6×8 的矩阵：

| 行号 | 内容 | 处理方式 |
|------|------|----------|
| 第 0 行 | 上一帧码率（归一化后） | 只取最后一列，全连接 |
| 第 1 行 | 当前 buffer 大小（归一化后） | 只取最后一列，全连接 |
| 第 2 行 | 过去 8 步的重缓冲时间 | 整行做 1D 卷积 |
| 第 3 行 | 过去 8 步的实测带宽 | 整行做 1D 卷积 |
| 第 4 行 | 前 6 列：未来 6 个 chunk 的大小（归一化后）；最后一列：剩余 chunk 数 | 前 6 列做 1D 卷积 + 最后一列全连接 |

### 2.2 网络结构

```
输入 (6×8)
    │
    ├─ 第 0 行 ──→ 全连接(128, ReLU) ──┐
    ├─ 第 1 行 ──→ 全连接(128, ReLU) ──┤
    ├─ 第 2 行 ──→ 1D卷积(128 filters, size=4) ──→ 展平 ──┤
    ├─ 第 3 行 ──→ 1D卷积(128 filters, size=4) ──→ 展平 ──┤
    ├─ 第 4 行前6列 ──→ 1D卷积(128 filters, size=4) ──→ 展平 ──┤
    └─ 第 4 行最后一列 ──→ 全连接(128, ReLU) ──────────────┤
                                                           │
                    拼接（concat）───────────────────────────┤
                                                           ▼
                                          全连接(128, ReLU)
                                                           │
                                          ┌────────────────┴──────────────┐
                                          │                              │
                                    Actor 输出                     Critic 输出
                                 (6维, softmax)                (1维, linear)
                                 动作概率分布                     状态价值 V(s)
```

### 2.3 动作空间

6 档码率（单位：Kbps）：`[300, 750, 1200, 1850, 2850, 4300]`

### 2.4 QoE 奖励函数

$$
R = \text{bitrate} - 4.3 \times \text{rebuffer\_time} - 1.0 \times |\text{bitrate}_t - \text{bitrate}_{t-1}|
$$

三项分别对应：
1. **视频质量**：码率越高，用户看得越清楚
2. **卡顿惩罚**：卡顿 1 秒扣 4.3 Mbps 的分（比码率收益大得多）
3. **平滑度惩罚**：码率跳变用户会感知到，也要扣分

---

## 三、算法原理：A3C（Asynchronous Advantage Actor-Critic）

### 3.1 Actor-Critic 框架

- **Actor（演员）**：策略网络，输入状态，输出动作概率分布 $\pi(a|s)$
- **Critic（评论家）**：价值网络，输入状态，输出状态价值 $V(s)$——"从这个状态出发，未来能拿多少奖励"

### 3.2 策略梯度更新

Actor 的目标是最大化期望奖励：

$$
\nabla_\theta J(\theta) = \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t\right]
$$

其中 $A_t$ 是优势函数——"这个动作比平均好还是差"。

### 3.3 TD 误差作为优势函数的近似

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

- $\delta_t > 0$：这个动作比 Critic 预期的好 → 增大这个动作的概率
- $\delta_t < 0$：这个动作比 Critic 预期的差 → 减小这个动作的概率

### 3.4 Critic 更新

Critic 的目标是让 $V(s_t)$ 逼近真实回报 $R_t$：

$$
\text{Loss} = \frac{1}{2} \sum_t \left( V(s_t) - R_t \right)^2
$$

### 3.5 熵正则化

$$
\text{Loss}_{\text{total}} = \text{Loss}_{\text{policy}} + \beta \cdot H(\pi_t)
$$

- $H(\pi_t) = -\sum_i \pi_i \log \pi_i$ 是策略的熵
- 最大化熵 = 鼓励策略保持随机性，不要过早收敛到某个固定动作
- 论文里 $\beta$ 从 1 衰减到 0.1，共 $10^5$ 次迭代

### 3.6 超参数

| 参数 | 值 | 含义 |
|------|----|------|
| $\gamma$ | 0.99 | 折扣因子，约等于考虑未来 100 步的影响 |
| Actor 学习率 | $10^{-4}$ | 策略网络学习率 |
| Critic 学习率 | $10^{-3}$ | 价值网络学习率（更快） |
| Entropy 权重 | 0.5 | 熵正则化系数 |
| Worker 数量 | 16 | 并行采样的 agent 数 |
| 总迭代数 | $5 \times 10^4$ | 训练轮数 |

---

## 四、对比算法

### 4.1 BBA（Buffer-Based ABR）

**决策逻辑**：完全根据当前 buffer 大小选码率。
- buffer 很小 → 最低码率
- buffer 中等 → 中间码率
- buffer 很大 → 最高码率

**优点**：简单，计算量为 0。  
**缺点**：完全不看网络带宽变化，网络波动大的时候表现差。

### 4.2 MPC（Model Predictive Control）

**决策逻辑**：向前看 5 步，枚举所有可能的码率组合，选总 reward 最大的。

```
每一步决策：
  1. 预测未来带宽：过去 5 步带宽的调和平均，再除以 (1 + max_error) 做鲁棒性调整
  2. 枚举未来 5 步所有码率组合（6^5 = 7776 种）
  3. 对每种组合，模拟未来 5 步的 buffer 变化和卡顿时间
  4. 计算总 reward = 码率总和 - 4.3×卡顿时间 - 平滑度惩罚
  5. 选 reward 最大的组合，取第一个码率作为当前决策
```

**优点**：有前瞻性，比 BBA 好。  
**缺点**：
- 依赖带宽预测——预测错了后面全错
- 计算量大（每次枚举 7776 种组合）
- 鲁棒系数 (1+max_error) 是人工设计的，不一定最优
- 没有学习能力，不能从经验中改进

### 4.3 两种 MPC 实现的对比

| 维度 | 查表版 MPC（论文3） | 在线计算版 MPC（Pensieve 仓库） |
|------|---------------------|--------------------------------|
| 决策逻辑 | 一样：枚举未来 5 步组合选最优 | 一样 |
| 计算时机 | 离线预计算所有状态的结果，在线查表 | 在线现场枚举计算 |
| 在线计算量 | O(1)，查表即可 | O(6^5)，每次都要算 |
| 码率档位 | 9 档 | 6 档 |
| 卡顿惩罚 | 3000 | 4.3 |
| 未来步长 | 5 步 | 5 步 |

> **本质**：查表版 MPC 就是把 MPC 的计算从在线提前到离线，用空间换时间，决策逻辑完全一样。

---

## 五、Pensieve 的优势

相比 MPC 和 BBA，Pensieve 解决了这些问题：

| MPC/BBA 的问题 | Pensieve 怎么解决 |
|---------------|------------------|
| 依赖人工带宽预测 | 不需要预测——直接从历史数据中学规律 |
| 计算量大（枚举几千种组合） | 一次前向传播就出结果，O(1) 复杂度 |
| 人工设计的鲁棒系数 | 网络自己学到不确定情况下该怎么决策 |
| 没有学习能力 | 从大量 trace 中训练，越练越好 |
| 只看 5 步未来 | γ=0.99，相当于考虑约 100 步的影响 |

论文报告的结果：在 FCC 宽带 trace 上，Pensieve 的 QoE 比 robustMPC 高 12-25%。

---

## 六、Pensieve 的局限性（论文 §6 Discussion）

### 6.1 和离线最优还有差距

虽然 Pensieve 比现有 ABR 好，但和**离线最优（oracle）**之间还有差距：
- 离线最优是"开了天眼"——完全知道未来带宽
- Pensieve 只知道过去，不知道未来
- 这个 gap 本质上是预测不确定性带来的，任何在线算法都不可能完全消除

论文 Figure 15 显示，Pensieve 比离线最优低约 9.1%（$QoE_{lin}$ 指标下）。

### 6.2 离线训练，不能适应网络变化

论文里的 Pensieve 是**离线训练好、然后固定部署**的。但网络环境是会变的（用户换网络、运营商升级、高峰低谷），离线训练的策略部署到新环境效果会打折扣。

### 6.3 训练成本高

- CPU 上 16 个 worker 并行训练，需要约 4 小时
- 需要大量 trace 数据

### 6.4 客户端-服务器通信延迟

Pensieve 部署在服务器端，客户端发状态、服务器返回决策，有 RTT 延迟。
- 论文测试了 0~100ms RTT，QoE 只降 3.5%（因为有 playback buffer 缓冲）
- 但如果 RTT 更大（跨洋），就需要客户端部署

### 6.5 黑盒，不可解释

为什么选这个码率？神经网络说不清楚——不像 MPC 有明确的优化目标。

---

## 七、优化方向（论文提到的 future work）

1. **周期性在线训练**：收集用户实际播放数据，定期重训练，让策略适应网络变化
2. **GPU 加速训练**：降低 4 小时的训练时间成本
3. **客户端部署**：用 WebAssembly 把模型跑在浏览器里，消除 RTT 延迟
4. **更好的状态表示**：更长时间尺度的历史特征
5. **元学习/在线学习**：部署后还能继续学，快速适应新网络
6. **MPC + RL 混合**：用 RL 学带宽预测器，再喂给 MPC 做规划

---

## 八、复现实验结果

### 8.1 环境配置

- Python 3.6 + TensorFlow 1.15.0 + tflearn 0.5.0
- Windows 系统

### 8.2 实验结果

| 数据集 | 算法 | 平均 QoE |
|--------|------|----------|
| norway_bus (n=142) | 官方预训练 RL | 43.47 |
| norway_bus (n=142) | MPC | 41.19 |
| norway_bus (n=142) | BBA | 30.04 |
| FCC trace (n=127) | RL | 28.10 |
| FCC trace (n=127) | MPC | 26.39 |
| FCC trace (n=127) | BBA | 15.68 |
| FCC trace (n=127) | DP oracle | 40.01 |
| norway_bus (n=142) | 从头训练 50k epochs RL | 30.84 |

### 8.3 复现偏差分析

复现结果只比 MPC 高 5-6%，远小于论文报告的 12-25%，原因：
1. 仓库提供的 trace 只是 sample subset，不是完整数据集
2. 论文报告的提升主要在 $QoE_{hd}$ 指标下，我们用的是 $QoE_{lin}$
3. 从头训练的模型因为训练/测试 trace 分布不匹配 + agent 数太少（4 vs 16），效果远不如官方预训练模型

---

## 九、关键概念速查

| 术语 | 含义 |
|------|------|
| ABR | Adaptive Bitrate Streaming，自适应码率流媒体 |
| QoE | Quality of Experience，用户体验质量 |
| Rebuffering | 卡顿，buffer 空了没法继续播放 |
| MPC | Model Predictive Control，模型预测控制 |
| BBA | Buffer-Based Approach，基于 buffer 的 ABR |
| A3C | Asynchronous Advantage Actor-Critic，异步优势演员评论家算法 |
| TD 误差 | Temporal Difference error，时序差分误差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ |
| 熵正则化 | Entropy regularization，鼓励策略保持随机性，避免过早收敛 |
| Offline optimal | 离线最优，开了天眼知道未来带宽的理想算法 |
| DP oracle | Dynamic Programming oracle，动态规划求最优解 |
