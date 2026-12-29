# Position-three DSpark prefix pairs

Run from the SpecForge root in its training environment. This offline diagnostic
loads three local HF exports together on one device in BF16. It uses a
full-attention Qwen3 target, a vanilla DSpark drafter and a DSpark-Engram
drafter with the same block size and full vocabulary. No vLLM server is needed.

```bash
python -m scripts.diagnose_dspark_counterfactual \
  --eval-dir "$RUN_DIR/eval" --target "$TARGET_MODEL" \
  --baseline "$DSPARK_CHECKPOINT" --engram "$ENGRAM_CHECKPOINT" \
  --contexts 256 --samples-per-context 32 --seed 42 \
  --output "$RUN_DIR/pairs-256"
```

Use a single completed MT-Bench or MT-Bench-Zh run from
`run_ngram_diagnostics.py`. Its `eval/` directory must contain `config.json`,
`turn1.responses.jsonl` and `turn2.responses.jsonl` with generated history.
Choose a new output directory for each run. Increase `--contexts` to 2048
after checking the pilot's coverage and bin counts.

The script rotates through shuffled question-turns, sampling answer prefix
lengths without replacement within each request. The committed context ends
at a generated token and has at most `--max-length` tokens (default 4096).
Text responses are re-tokenized with the target tokenizer and the saved chat
template options. These are sampled contexts, not exact verification boundaries.
Original prompt and completion token IDs take precedence when supplied.

For each context, sample independent two-token continuations from the target
at T=1 without vocabulary truncation. Discard paths containing EOS. Choose
one unordered pair of draw indices uniformly among those with distinct first
tokens and identical second tokens. Repeated samples retain their multiplicity.
Pair selection never uses third-token probabilities. For each drafter, run
its backbone once and teacher-force both histories through its head.

- `run.json` and `contexts.jsonl` record settings and sampled prefix locations.
- `pairs.jsonl` records selected token IDs and scores. Each pair has equal
  weight, and each branch contributes half its pair's score.
- `summary.json` reports the fraction of contexts with a match at this sampling
  budget, plus means over matched contexts only. This is not an estimate of
  the unconditional online acceptance rate.
- `tv_bins.csv` groups pairs by target TV distance. Bins include the lower
  endpoint, and the last bin also includes 1. Empty bins have blank means.
  `bound` averages 1 − TV/2 over the pairs in the bin. `dspark` and `engram`
  are mean distribution overlaps. `gain` is Engram minus DSpark and `excess`
  is Engram minus the bound. Multiply differences by 100 for percentage points.
  `exceeds_bound` is the fraction of pairs where Engram exceeds the bound
  by more than 1e-9. Inspect both pair and distinct-question counts before
  interpreting sparse bins. Prefixes from the same question are correlated.
