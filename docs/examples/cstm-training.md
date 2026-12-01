# CSTM：训练与 HF 导出

分支：`codex/dspark-v1.5-markov-cstm`。

CSTM 保留 baseline 的 backbone、W1 和 W2，并对查到的候选 token 增加稀疏 logits 修正：

$$\Delta z[T_n] = b_n + M_n\,\mathrm{Linear}(\mathrm{RMSNorm}(h))/\sqrt{r}.$$

每条精确 n-gram 最多 K=16 个后继候选，r=16。先查 3-gram，未命中再查 2-gram，都未命中则修正为零。只读取截至当前已知 token 的历史。b 和 M 零初始化，初始输出保持 baseline。

## 启动训练

在原有 online 训练命令中设置固定配置即可：

```bash
model.draft_model_config=configs/qwen3-4b-dspark-cstm.json
```

不需要单独执行建表脚本，也不需要指定候选表路径。首次启动会在启动 teacher 和训练进程之前：

1. 使用训练数据、tokenizer、chat template、长度、loss mask 和样本筛选设置准备输入。
2. 统计每条 2/3-gram 的后继 token，每阶最多保留 130 万条、最低出现两次，每条最多保留 16 个后继。
3. 将候选表放进 `data.cache_dir/cstm/`，自动生成内部完整配置并传给子进程。训练复用同一份 tokenization 缓存。

缓存键包含数据内容摘要、tokenizer、预处理设置和建表参数。相同设置复用候选表；变更数据或参数后重新建表。并发启动使用文件锁，建表完成后原子发布，失败不会留下可被误用的半张表。首次统计可能耗时较长，需要预留 CPU、内存和磁盘空间。

计数默认使用 16 个进程，可通过启动参数调整：

```bash
data.cstm_count_num_proc=32
```

设为 `1` 使用串行路径。该参数独立于 tokenize 的 `data.build_dataset_num_proc`。各进程独立统计，合并完整频次后统一执行频次门槛与 Top-K，候选及并列排序与串行一致。日志分别显示 `Counted` 和分片合并进度。进程数不进入缓存键，已有候选表无需重建。独立脚本对应 `--count-num-proc`。

固定 JSON 中的 `entries_per_order`、`min_count`、`candidate_count`、`query_rank` 可调整。实际条目数和表校验值由程序填写，无需手动管理。

### 联合训练

沿用 baseline 的启动脚本；需要 Muon + AdamW 时使用：

```bash
training.dspark_train_cstm_only=false \
training.dspark_train_engram_only=false \
training.dspark_backbone_muon=true \
training.dspark_engram_table_5x_lr=false \
training.fsdp_sharding=NO_SHARD
```

当前 CSTM 表使用普通学习率的 AdamW，尚未适配 Engram 的 5× 分组。可以从头训练，也可以通过 `model.draft_checkpoint_path` 加载 baseline 增训。

### 只训练 CSTM

```bash
model.draft_checkpoint_path="$BASELINE_CHECKPOINT" \
training.dspark_train_cstm_only=true \
training.dspark_train_engram_only=false \
training.dspark_engram_table_5x_lr=false \
training.dspark_backbone_muon=false
```

以上只更新 CSTM，冻结 backbone 与原有 Markov head。损失可沿用 CE=0.1、L1=0.9。

GBS=504、7 个训练进程、全量 rollout10 约一轮时，可沿用 `batch_size=4`、`accumulation_steps=18`、`num_epochs=1`、`total_steps=max_steps=26782`。

## 恢复和导出

中断后用 `training.resume_from` 指向 CSTM checkpoint。实际布局从 checkpoint 读取，候选表缓冲区随模型权重恢复，无需重新建表或保留原候选缓存。

HF 导出仍使用仓库里的固定配置：

```bash
specforge export --to hf \
  --checkpoint "$CSTM_CHECKPOINT" \
  --draft-config configs/qwen3-4b-dspark-cstm.json \
  --output-dir "$HOME/models/cstm-hf"
```

导出自动从 checkpoint 补齐条目数与校验值。HF 权重包含精确索引、候选 ID 和学习参数，不依赖外部候选表。vLLM 推理尚需适配。

若想在两台机器间共享已建好的候选表，仍可显式指定 `model.cstm_table_path`，跳过自动统计。独立脚本 `scripts/build_cstm_table.py` 也保留，但只生成候选表和中间统计库，不再生成模型 JSON。

容量按每阶 130 万条计算：共最多 260 万条，表参数约 7.072 亿、BF16 约 1.414 GB；候选 ID 与索引另占约 187 MB。训练还需梯度、FP32 主权重和 AdamW 状态。
