# Candidate-conditioned Engram

训练配置：`configs/qwen3-4b-dspark-markov-engram-candidate-10x-table.json`。
基于 `codex/dspark-v1.5-markov-engram`，保留原 backbone、W₁/W₂ 和训练损失。

每个 draft 位置先计算 baseline logits `backbone_logits + W₂(W₁[previous_token])`，
从中选 Top-32，再由共享网络逐候选产生一个 logit 修正。候选之外的 logits 保留，
CE/L1/KL 和采样仍使用完整词表。候选选择不读取 teacher 的标签或概率。

| 输入 | 维度 | 投影后 |
| --- | ---: | ---: |
| 当前 backbone hidden | 2560 | 128 |
| 前一个 token 的 target input embedding | 2560 | 128 |
| 候选 token 的 target input embedding | 2560 | 128 |
| 历史 Engram memory | 256 | 128 |

拼接后为 `512 → Linear(128) → SiLU → Linear(1)`。输入投影无 bias，
两层打分 Linear 带 bias。没有额外 attention、gate 或 RMSNorm。
最后一层的 weight/bias 零初始化，起点严格保持 baseline 输出。
第一次 backward 更新最后一层；更新一次后，梯度可进入输入投影和查表。

memory 使用 2-gram、3-gram 各 8 个哈希头，每头 16 维；每头桶数沿用 10x 配置，
分别约 1.31M / 2.62M。历史截至前一个 token：位置 0 用 anchor 及其前面的历史，
位置 i 用截至 `anchor+i` 的历史，预测 `anchor+i+1`。候选 token 不参与历史 hash。

## 训练

沿用原 online training 命令，替换：

```bash
model.draft_model_config=configs/qwen3-4b-dspark-markov-engram-candidate-10x-table.json
```

支持从头训练、从 vanilla baseline 的训练 checkpoint/HF 权重初始化、
或恢复同结构 checkpoint。`model.draft_checkpoint_path` 只用于初始化；完整 resume
继续使用项目原有恢复方式。旧 gated/vector-gate Engram 的配置与本结构不同，
直接 warm-start 会拒绝加载。

可沿用 `training.dspark_backbone_muon=true` 和
`training.dspark_engram_table_5x_lr=true`：Muon 负责原 backbone 矩阵，
AdamW 负责 Markov 与新打分器，只有 Engram 查表参数使用 5x LR。
`training.dspark_train_engram_only=true` 冻结 baseline，仅训练查表和候选打分器。

JSON 中 `engram.candidate_scorer` 控制候选数、投影宽度、打分隐藏宽度和训练分块大小。
`chunk_size=64` 配合非 reentrant activation checkpoint，避免 backward 保留全部
`[位置数, 32, 2560]` 候选 embedding。target embedding 沿用训练 wrapper 已加载的冻结表。
Engram 查表及 memory 投影在分块前统一计算，各候选块共享结果；每张大表每次
backward 只生成一次稠密梯度，避免按候选块反复分配整张表的梯度。

将 `use_memory` 改为 `false` 可以做无 Engram 对照：不创建表和 memory 投影，
memory 输入槽置零，其他三路与打分器不变；此时不要启用 table 5x LR。

## HF 导出

```bash
specforge export --to hf \
  --checkpoint "$CHECKPOINT" \
  --draft-config configs/qwen3-4b-dspark-markov-engram-candidate-10x-table.json \
  --output-dir "$EXPORT_DIR"
```

导出 JSON 必须与训练的 hash、候选数、宽度和 `use_memory` 一致；若改过配置，
使用训练时的那份 JSON。HF 文件包含原 Markov、Engram 表和全部打分器权重。
与 DFlash-family 一致，target input embedding 由 target 提供，不在 draft 中复制。
直接调用 `apply_logits_head` 时需要传入 `target_embedding_weight`。

本分支实现训练与 HF 导出。vLLM 需要单独适配 candidate readout，现有 gated Engram
推理分支不能直接服务这个新结构。
