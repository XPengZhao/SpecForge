# DSpark 流式端到端测试

在 SpecForge 根目录运行。使用同一台机器上的独占 GPU 和空闲端口。客户端依赖
aiohttp 和 numpy，生成 SVG 需要 matplotlib，采样显存需要 nvidia-ml-py。
服务端使用支持 Qwen3 DSpark-Engram 和每请求 speculative metrics 的 vLLM 分支，
可执行文件位于 `$VLLM_DIR/.venv/bin/vllm`。先设置 VLLM_DIR、TARGET、MARKOV、
ENGRAM、DATA_DIR，分别指向仓库、目标模型、普通 Markov 导出权重、Engram 导出权重
和数据目录。请使用两个分别训练的 drafter，关闭 Triton 仍会运行 PyTorch Engram。

## 数据

沿用 sweep_dspark_checkpoints.py 的本地数据。已有数据可跳过下载。

```bash
PY="$VLLM_DIR/.venv/bin/python"
"$PY" scripts/prepare_dspark_eval_data.py "$DATA_DIR"
"$PY" scripts/benchmark_dspark_e2e.py --dry-run --data-dir "$DATA_DIR" \
  --datasets gsm8k humaneval mtbench mtbench-zh math500 aime --sessions 64
```

- GSM8K 使用 gsm8k/test.jsonl，零样本。其余使用数据集名加 .jsonl。
- mtbench 和 mtbench-zh 都执行两轮。每个会话的第二轮使用本次第一轮实际回复。
- regen 和 belle 使用 conversations 或 messages，移除末尾参考回答。可用
  `--belle-path` 指向独立文件。regen 跳过格式不符的记录并汇报数量。
- custom.jsonl 每行提供一个字符串字段 prompt。所有数据只测性能，不进行答案评分。

## 运行

```bash
export CUDA_VISIBLE_DEVICES=7
PY="$VLLM_DIR/.venv/bin/python"
common=(--vllm-dir "$VLLM_DIR" --target "$TARGET" --markov "$MARKOV"
        --engram "$ENGRAM" --data-dir "$DATA_DIR")
"$PY" scripts/benchmark_dspark_e2e.py "${common[@]}" --output results/smoke \
  --datasets mtbench-zh --concurrencies 4 --sessions 8 --max-tokens 128 --repeats 1
"$PY" scripts/benchmark_dspark_e2e.py "${common[@]}" --output results/mtzh \
  --datasets mtbench-zh --concurrencies 1 4 8 16 32 64 128 --sessions 512 --repeats 3
```

每次指定新输出目录。默认按 ar、markov、engram 顺序各启停一次服务。
可用 `--variants markov engram` 只比较两组。BF16、V2、关闭 prefix caching、
batch invariant 及 decode profiling。Engram 使用 Triton h4，7 个 draft token，
默认 probabilistic、T=1、top-p=1、top-k=-1、关闭 thinking。
`--mode greedy` 为 T=0，`--mode greedy-t1` 为 T=1 配 greedy draft。

固定并发闭环发请求，最大并发决定所有服务的 max-num-seqs。并发是同时活跃的
会话上限，实际调度 BS 会变化。每个点预热一次，默认预热会话数等于并发。
计时涵盖请求填充和收尾，不含启动、预热、写文件。默认每次遍历整个数据集，
`--sessions N` 以固定种子抽样，数据不足时循环补齐。建议 N 至少为最高并发的
4 倍。相同重复编号在各组使用相同种子和题目顺序，不保证生成文本完全相同。
默认自然 EOS，单轮上限 4096。检查 length_fraction 和输出长度是否接近。
如需固定长度可加 `--ignore-eos --max-tokens 256`。两轮总上下文需留在
`--max-model-len` 范围内。可加 `--nvml-index 7` 每 200 ms 采样指定物理 GPU
整卡已用显存，短暂峰值可能漏采。

## 稳态吞吐

在原命令中增加 `--steady-state` 并使用新的输出目录。建议先跑
`--variants markov engram --datasets gsm8k --concurrencies 16 32 64 --sessions 512 --repeats 3`。
每组都要启用相同选项，流式返回累计 token 数会增加传输和解析开销。

设本轮有 N 个会话，并发上限为 C。完成第 C 个会话时记录起点，完成第
N − C + 1 个会话时记录终点，此时首次没有新会话可补。MT-Bench 两轮算一个会话。
要求 N ≥ 2C，建议至少 8C。这个窗口近似客户端满载阶段，仍包括新请求的
prefill 和调度开销，不能视为固定 GPU batch 的纯 decode。

按 SSE 中每个请求的累计 completion_tokens 差值计数。在窗口内收到的 token
都计入，包括跨越窗口的请求，最终 usage 不重复计数。旧日志无法回算该指标。

- `steady_output_tps` 为窗口内的 `steady_output_tokens` 除以 `steady_seconds`。
  汇总中 `steady_vs_markov_pct` 和 `steady_vs_ar_pct` 比较各组稳态吞吐中位数。
- 启用后 SVG 的吞吐和相对收益使用稳态值。原有 `output_tps`、延迟和 MAL
  仍覆盖全轮。未启用时沿用原有输出。

## 结果

- summary.csv 按数据集、并发和模型汇总各轮指标的中位数。vs_ar_pct 和
  vs_markov_pct 使用输出吞吐中位数之比。各数据集 SVG 展示吞吐、TPOT 和相对收益。
- runs.jsonl 每行是一个正式轮次。output_tps 使用所有请求的 completion_tokens
  总和除以墙钟秒数，request_tps 按 HTTP 请求计，MT-Bench 每个会话计两次。
  MAL 为 1 + 接受的草稿 token 总数 / 投机轮数总和。AR 留空。
- 各组目录含服务命令、日志和每次测试的请求级 JSONL。index 和 turn 可关联两轮。
  TTFT 计至首个非空文本块，E2EL 计至 SSE 完成，TPOT 为
  (E2EL − TTFT) / (输出 token 数 − 1)，单 token 请求不参与 TPOT。
  ITL 为相邻非空文本块间隔，可能覆盖多个 token。延迟单位均为毫秒。
- 断线后若服务主进程仍在运行，每组最多自动重启一次，重新预热并重测未完成的整轮。
  若服务已退出或再次失败，请先检查该组 serve.log。在原工作目录用原命令追加
  `--resume`，保留原输出目录、GPU、数据和权重。脚本校验配置，按 runs.jsonl
  跳过已完成轮次，保留原重复编号和种子。旧版输出也可续跑。请勿同时写同一个目录。
  可用
  `"$PY" scripts/benchmark_dspark_e2e.py --report results/mtzh` 从已完成轮次重新汇总。
  请求级文件不写原文，配置和服务日志可能含本地路径，分享前请检查。
