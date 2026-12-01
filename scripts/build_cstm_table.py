#!/usr/bin/env python3
"""Build exact 2/3-gram successor tables from the training tokenizer's cached rows."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path



from specforge.training.cstm_builder import count_transitions_parallel, select_table


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--baseline-config", default="configs/qwen3-4b-dspark.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--cache-key", required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-proc", type=int, default=32)
    parser.add_argument("--count-num-proc", type=int, default=16)
    parser.add_argument("--chat-template", default="qwen")
    parser.add_argument("--train-only-last-turn", action="store_true")
    parser.add_argument("--entries-per-order", type=int, default=1300000)
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--query-rank", type=int, default=16)
    parser.add_argument("--min-count", type=int, default=2)
    args = parser.parse_args()
    if min(args.entries_per_order, args.candidate_count, args.query_rank, args.min_count, args.count_num_proc) < 1:
        parser.error("table dimensions and min-count must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from datasets import load_dataset
    from specforge.data.preprocessing import build_eagle3_dataset
    from specforge.utils import load_tokenizer

    config = json.loads(Path(args.baseline_config).read_text())
    if config["dflash_config"]["markov_head_type"] != "vanilla":
        raise ValueError("CSTM requires a vanilla baseline config")
    tokenizer = load_tokenizer(args.tokenizer_path)
    rows = build_eagle3_dataset(
        dataset=load_dataset("json", data_files=args.data_path, split="train"),
        tokenizer=tokenizer, chat_template=args.chat_template, max_length=args.max_length,
        num_proc=args.num_proc, cache_dir=args.cache_dir, cache_key=args.cache_key,
        train_only_last_turn=args.train_only_last_turn, minimum_valid_tokens=1,
        is_preformatted=False,
    ).with_format("numpy", columns=["input_ids", "loss_mask"])
    with sqlite3.connect(args.output_dir / "counts.sqlite") as db:
        count_transitions_parallel(rows, db, config["vocab_size"],
                                   num_proc=args.count_num_proc, work_dir=args.output_dir)
        table = select_table(db, args.entries_per_order, args.candidate_count,
                             args.min_count, config["vocab_size"])
    if not table["keys2"].numel() and not table["keys3"].numel():
        raise ValueError("No n-grams meet min-count")
    table_path = args.output_dir / "candidates.pt"
    torch.save(table, table_path)
    with table_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"Saved {table_path} (SHA-256: {digest})")


if __name__ == "__main__":
    main()
