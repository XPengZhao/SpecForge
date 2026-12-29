"""Compare position-three proposals on natural target samples (a,b) and (a',b).

Run from the SpecForge root with python -m scripts.diagnose_dspark_counterfactual.
All probabilities use the full vocabulary at T=1. See docs/examples/dspark-pairs.md.
"""

import argparse
import csv
import json
import random
from itertools import combinations
from pathlib import Path
from statistics import fmean

import torch

if __package__:
    from .diagnose_dspark_prefixes import load_draft, read_json, token_sequence
else:
    from diagnose_dspark_prefixes import load_draft, read_json, token_sequence


def trajectories(directory, tokenizer):
    """Reconstruct both turns in question order, independent of completion order."""
    cfg = read_json(directory / "config.json")
    if cfg.get("history_mode") != "generated":
        raise ValueError(
            "Expected an MT-Bench evaluation with generated first-turn history"
        )
    first = {}
    for turn in (1, 2):
        path = directory / f"turn{turn}.responses.jsonl"
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        questions = {r["question_id"] for r in rows}
        if len(questions) != len(rows) or (turn == 2 and questions != first.keys()):
            raise ValueError(f"Duplicate or mismatched question IDs: {path}")
        for row in sorted(rows, key=lambda r: r["question_id"]):
            qid = row["question_id"]
            if "error" in row or row["turn"] != turn:
                raise ValueError(f"Invalid response for question {qid}, turn {turn}")
            messages = [dict(role="user", content=row["turns"][0])]
            if turn == 1:
                first[qid] = row["content"]
            else:
                messages.extend(
                    [
                        dict(role="assistant", content=first[qid]),
                        dict(role="user", content=row["turns"][1]),
                    ]
                )
            request = dict(
                messages=messages, chat_template_kwargs=cfg["chat_template_kwargs"]
            )
            prompt, answer, source = token_sequence(
                dict(row, request=request), tokenizer
            )
            yield dict(
                question_id=qid,
                turn=turn,
                category=row.get("category"),
                token_source=source,
            ), prompt, answer


def select_contexts(rows, count, max_length, rng):
    # Draw without replacement within requests; rotate through all requests
    # before drawing another context from a long response.
    pool = []
    for meta, prompt, answer in rows:
        lengths = list(range(1, min(len(answer), max_length - len(prompt)) + 1))
        if lengths:
            rng.shuffle(lengths)
            pool.append((meta, prompt, answer, lengths))
    selected = []
    while pool and len(selected) < count:
        rng.shuffle(pool)
        for meta, prompt, answer, lengths in pool:
            n = lengths.pop()
            selected.append((dict(meta, answer_tokens=n), prompt + answer[:n]))
            if len(selected) == count:
                break
        pool = [item for item in pool if item[-1]]
    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} eligible prefixes; reduce --contexts or raise --max-length"
        )
    return selected


def choose_pair(first, second, eos, rng):
    # Uniform over eligible pairs of draw indices, including multiplicities.
    pairs = [
        (i, j)
        for i, j in combinations(range(len(first)), 2)
        if first[i] != first[j]
        and second[i] == second[j]
        and first[i] not in eos
        and first[j] not in eos
        and second[i] not in eos
    ]
    return rng.choice(pairs) if pairs else None


def prefill(target, ids, layers):
    # Use decoder layer outputs before final RMSNorm, like capture_target.
    hidden = {}

    def hook(i):
        def record(module, inputs, output):
            hidden[i] = output[0] if isinstance(output, tuple) else output

        return record

    handles = []
    try:
        for i in layers:
            handles.append(target.model.layers[i].register_forward_hook(hook(i)))
        result = target.model(input_ids=ids, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    return (
        result.past_key_values,
        hidden,
        target.lm_head(result.last_hidden_state[0, -1]),
    )


def branch_logits(target, cache, length, tokens, parents=None):
    """Append siblings to a single KV cache. No sibling can attend to another."""
    device = tokens.device
    offset = cache.get_seq_length()
    n = tokens.numel()
    row = torch.arange(n, device=device)
    mask = torch.zeros((n, offset + n), device=device, dtype=torch.bool)
    mask[:, :length] = True
    mask[row, offset + row] = True
    if parents is not None:
        mask[row, length + parents] = True
    position = length + int(parents is not None)
    output = target.model(
        input_ids=tokens[None],
        past_key_values=cache,
        attention_mask=mask[None, None],
        use_cache=True,
        position_ids=torch.full_like(tokens[None], position),
    )
    return target.lm_head(output.last_hidden_state[0])


def draft_logits(wrapper, ids, hidden, paths):
    """Compute the full block once, then evaluate position 3 on both histories."""
    model = wrapper.draft_model
    context = torch.cat([hidden[i] for i in model.target_layer_ids], dim=-1)
    anchor = ids.new_tensor([[ids.size(1) - 1]])
    _, _, states = wrapper._forward_draft_blocks(
        ids,
        context,
        torch.ones_like(ids),
        anchor_positions=anchor,
        block_keep_mask=torch.ones_like(anchor, dtype=torch.bool),
    )
    # The first three inputs to the head are the anchor, a and b. Preserve
    # both predecessors of the anchor for models that use trigram memory.
    history = torch.cat([ids[:, -3:].expand(2, -1), paths], dim=1)
    kwargs = {}
    if model.requires_engram_history:
        kwargs["engram_bucket_ids"] = model.markov_head.memory.bucket_ids(history)[
            :, None, -3:
        ]
    h = states[:, None, :3]
    base = wrapper.lm_head(h)
    logits = model.apply_logits_head(
        base.expand(2, -1, -1, -1),
        prev_token_ids=history[:, None, -3:],
        hidden_states=h.expand(2, -1, -1, -1),
        **kwargs,
    )
    return logits[:, 0, 2]


def metrics(target, baseline, engram):
    if not torch.equal(baseline[0], baseline[1]):
        raise ValueError("First-order logits differ for a shared last token")
    p, q, r = [logits.double().softmax(-1) for logits in (target, baseline, engram)]
    tv = (p[0] - p[1]).abs().sum().item() / 2
    bound = 1 - tv / 2
    a, b = [torch.minimum(p, x).sum(-1).mean().item() for x in (q, r)]
    if not (0 <= tv <= 1 + 1e-9 and 0 <= a <= bound + 1e-9 and 0 <= b <= 1 + 1e-9):
        raise ValueError("Invalid overlap or shared-proposal bound violation")
    return dict(
        tv=tv,
        bound=bound,
        dspark=a,
        engram=b,
        gain=b - a,
        excess=b - bound,
        exceeds_bound=b > bound + 1e-9,
    )


def evaluate(target, wrappers, layers, ids, draws, eos, generator, rng):
    cache, hidden, logits = prefill(target, ids, layers)
    first = torch.multinomial(
        logits.float().softmax(-1), draws, replacement=True, generator=generator
    )
    tokens, index = first.unique(return_inverse=True)
    next_logits = branch_logits(target, cache, ids.size(1), tokens)
    second = torch.multinomial(
        next_logits.float().softmax(-1)[index], 1, generator=generator
    ).flatten()
    pair = choose_pair(first.tolist(), second.tolist(), eos, rng)
    if pair is None:
        return None
    selected = list(pair)
    paths = torch.stack([first[selected], second[selected]], dim=1)
    p = branch_logits(target, cache, ids.size(1), paths[:, 1], index[selected])
    base, memory = [draft_logits(w, ids, hidden, paths) for w in wrappers]
    return dict(paths=paths.tolist(), **metrics(p, base, memory))


def averages(rows):
    keys = ("tv", "bound", "dspark", "engram", "gain", "excess", "exceeds_bound")
    return {k: fmean(row[k] for row in rows) if rows else None for k in keys}


def report(out, pairs, contexts, bins):
    groups = [[] for _ in range(bins)]
    for row in pairs:
        groups[min(int(row["tv"] * bins), bins - 1)].append(row)
    with (out / "tv_bins.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["lower", "upper", "pairs", "questions", *averages([])]
        )
        writer.writeheader()
        for i, group in enumerate(groups):
            writer.writerow(
                dict(
                    lower=i / bins,
                    upper=(i + 1) / bins,
                    pairs=len(group),
                    questions=len({r["question_id"] for r in group}),
                    **averages(group),
                )
            )
    summary = dict(
        contexts=contexts,
        valid_pairs=len(pairs),
        coverage=len(pairs) / contexts,
        matched_questions=len({r["question_id"] for r in pairs}),
        means=averages(pairs),
    )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(text)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("eval-dir", "target", "baseline", "engram", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--contexts", type=int, default=256)
    p.add_argument("--samples-per-context", type=int, default=32)
    p.add_argument(
        "--max-length", type=int, default=4096, help="Maximum committed prefix length"
    )
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if (
        min(args.contexts, args.bins, args.max_length) < 1
        or args.samples_per_context < 2
    ):
        p.error("Positive counts and at least two samples per context required")
    return args


@torch.inference_mode()
def run(args):
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        __version__ as hf_version,
    )
    from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel

    out = args.output
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    contexts = select_contexts(
        trajectories(args.eval_dir, tokenizer),
        args.contexts,
        args.max_length,
        random.Random(args.seed),
    )
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to(args.device)
    )
    if target.config.model_type != "qwen3" or set(target.config.layer_types) != {
        "full_attention"
    }:
        raise ValueError("Expected a full-attention Qwen3 target")
    wrappers = []
    layers = set()
    for path, expected in ((args.baseline, "vanilla"), (args.engram, "engram")):
        config = read_json(path / "config.json")
        if (
            config["model_type"] != "qwen3"
            or config["block_size"] < 3
            or config["vocab_size"] != target.config.vocab_size
            or config.get("draft_vocab_size") not in (None, config["vocab_size"])
            or config["dflash_config"].get("markov_head_type") != expected
        ):
            raise ValueError(
                f"Expected a full-vocabulary {expected} Qwen3 DSpark export: {path}"
            )
        model, _ = load_draft(path / "config.json", path, args.device)
        layers.update(model.target_layer_ids)
        wrappers.append(
            OnlineDSparkModel(
                model,
                target.get_output_embeddings(),
                target.get_input_embeddings(),
                model.mask_token_id,
                block_size=model.block_size,
                attention_backend="sdpa",
            ).eval()
        )
    if wrappers[0].draft_model.block_size != wrappers[1].draft_model.block_size:
        raise ValueError("Use the same draft block size")
    eos = target.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.add(tokenizer.eos_token_id)
    rng = random.Random(args.seed + 1)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    out.mkdir(parents=True)
    (out / "run.json").write_text(
        json.dumps(
            dict(
                vars(args),
                position=3,
                temperature=1.0,
                torch_version=torch.__version__,
                transformers_version=hf_version,
            ),
            default=str,
            indent=2,
        )
    )
    with (out / "contexts.jsonl").open("x") as stream:
        for i, (meta, prefix) in enumerate(contexts, 1):
            stream.write(
                json.dumps(dict(meta, context_index=i, length=len(prefix))) + "\n"
            )
    pairs = []
    with (out / "pairs.jsonl").open("x") as stream:
        for i, (meta, prefix) in enumerate(contexts, 1):
            ids = torch.tensor([prefix], device=args.device)
            result = evaluate(
                target,
                wrappers,
                layers,
                ids,
                args.samples_per_context,
                stops,
                generator,
                rng,
            )
            if result is not None:
                row = dict(meta, context_index=i, length=len(prefix), **result)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                pairs.append(row)
            if i % 16 == 0 or i == len(contexts):
                stream.flush()
                print(f"{i}/{len(contexts)} contexts, {len(pairs)} matched", flush=True)
    report(out, pairs, len(contexts), args.bins)


if __name__ == "__main__":
    run(parse_args())
