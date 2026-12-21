# Markov-Engram signed-square-root gate ablation

In the draft JSON, set `dflash_config.engram.signed_sqrt_gate` to `true`:

```json
"signed_sqrt_gate": true
```

Omitting it or setting it to `false` preserves the existing behavior exactly.
This can be combined with `vector_gate: true` (Hidden Gate).

For the FP32 normalized Q/K dot product `s`, the enabled gate computes:

```python
g = (s.abs().clamp_min(1e-6).sqrt() * s.sign()).sigmoid()
```

This matches the original Engram demo, including its exact-zero behavior.
It adds no parameters and leaves the value projection and vector gate unchanged.
Use the edited draft JSON for training and HF export. The setting is retained in
HF `config.json` and checked by the existing checkpoint configuration contract;
missing and explicit `false` are compatible. Baseline warm-start is supported.

This change covers SpecForge training and HF export. The vLLM Engram implementation
must also honor this flag before evaluating a checkpoint trained with it enabled.
