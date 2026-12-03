# Shared Engram memory for backbone anchor and Markov head

Use `configs/qwen3-4b-dspark-backbone-markov-engram-1.3M-table.json` with the
existing DSpark online training command:

```bash
model.draft_model_config=configs/qwen3-4b-dspark-backbone-markov-engram-1.3M-table.json
```

This config preserves the original 10x-table model and adds
`dflash_config.engram.anchor_injection_layer=1` (zero-based: before layer 2).
Omitting this field or setting it to `null` disables injection. The default
config still predicts from the anchor; `sample_from_anchor=false` is also
supported and injects the anchor before it is dropped from the prediction head.

For each sampled block, lookup keys end at its actual anchor token. The anchor's
layer-1 hidden supplies a query, and the shared n-gram memory supplies a key.
Separate normalized Q/K projections produce a scalar sigmoid gate. A separate
value projection maps memory to backbone hidden width (2560), and the gated
value is added only to the anchor before layer 2's input RMSNorm and attention.
The other block positions receive memory through the existing block attention.
Padding blocks get no injection. Target context features and positions are
unchanged. There is no short convolution.

The original Markov head continues to lookup history ending at each preceding
token and generate its sequential correction. Both consumers use the same
`markov_head.memory.tables`, saved only once. The new readout lives under
`markov_head.memory.anchor_readout`; its query/key/value and norms are independent
of the Markov readout. The new value projection always starts at zero, including
when the original Markov value uses random initialization. With 256-wide memory,
the added readout has 1,376,768 parameters, independent of bucket counts.

`vector_gate` continues to affect only the Markov readout. `signed_sqrt_gate`
affects both scalar gates. Mixed head patterns can be used by copying
`anchor_injection_layer=1` into that model's config.

From-scratch training and initialization from a matching vanilla or original
Markov-Engram checkpoint are supported. To initialize from an existing model,
set `model.draft_checkpoint_path` and keep its table layout and gate settings;
only add `anchor_injection_layer`. Existing weights are loaded, and the new
readout starts with a zero residual. Exact resume and HF export require the
training config, including the injection layer.

Existing optimizer options still apply: Muon manages backbone matrices,
AdamW manages Markov and both memory readouts, and optional table 5x LR applies
only to the shared lookup tables. Engram-only training freezes the backbone,
W1/W2 and confidence head while training the shared tables and both readouts.
The injection remains differentiable through the frozen backbone.

Export using the same draft JSON as training. This branch covers training and
HF export; the backbone injection needs separate vLLM adaptation before serving
these checkpoints. The existing Markov-Engram inference branch does not inject
memory into the backbone.
