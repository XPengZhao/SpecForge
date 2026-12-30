"""Checkpoint cursors for ordered capture and consumed row IDs for parallel capture."""

import hashlib
import itertools
import json

PLAN_KEY = "online_prompt_plan"
PROGRESS_KEY = "online_consumed_bitmap"
REBUILD_ENV = "SPECFORGE_ONLINE_REBUILD_CHECKPOINT"
PLAN_SUFFIX = ".prompt-plan.json"


def prompt_plan(prompts, *, seed, epochs, dp_size, batch_size, accumulation_steps, version=None):
    fingerprint = getattr(prompts, "fingerprint", None)
    if version is None:
        version = 2 if fingerprint is not None else 1
    if version == 1:
        # Reconstruct the original JSON digest when resuming an eager checkpoint.
        digest = hashlib.sha256()
        for prompt in prompts:
            encoded = json.dumps(
                prompt, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
            digest.update(encoded)
            digest.update(b"\n")
        fingerprint = digest.hexdigest()
    elif version != 2 or fingerprint is None:
        raise ValueError("Unsupported prompt plan or missing mmap prompt fingerprint")
    return dict(
        version=version, sha256=fingerprint, num_prompts=len(prompts),
        seed=seed, epochs=epochs, dp_size=dp_size, batch_size=batch_size,
        accumulation_steps=accumulation_steps,
    )


def read_producer_checkpoint(path):
    """Pin the trainer's checkpoint selection before publishing the stream plan."""
    import os
    import torch
    from specforge.training.checkpoint import CheckpointManager, STATE_FILE

    directory = os.path.realpath(CheckpointManager.resolve_resume_dir(path))
    state = torch.load(os.path.join(directory, STATE_FILE), map_location="cpu", weights_only=False)
    return directory, state


def resume_cursor(state, plan):
    """Online trainer epoch 0 is one concatenated producer stream."""
    for key, value in (
        ("world_size", plan["dp_size"]),
        ("batch_size", plan["batch_size"]),
        ("accumulation_steps", plan["accumulation_steps"]),
    ):
        if state.get(key) != value:
            raise ValueError(f"online resume {key} mismatch: checkpoint={state.get(key)}, current={value}")
    step = state["global_step"]
    if not isinstance(step, int) or step < 0:
        raise ValueError("online resume requires a nonnegative integer global_step")
    total = plan["num_prompts"] * plan["epochs"]
    quantum = plan["dp_size"] * plan["batch_size"] * plan["accumulation_steps"]
    if state.get("epoch") == 1:
        if (state.get("epoch_batch") != 0 or state.get("epoch_samples") != 0
                or step != total // quantum):
            raise ValueError("completed online checkpoint does not match the full prompt plan")
        # The distributor settles a final incomplete optimizer window without
        # training it. A completed stream must not regenerate that tail either.
        return total
    micro = step * plan["accumulation_steps"]
    per_rank = micro * plan["batch_size"]
    if (
        state.get("epoch") != 0
        or state.get("epoch_batch") != micro
        or state.get("epoch_samples") != per_rank
    ):
        raise ValueError("online resume requires a complete optimizer boundary in the concatenated stream (epoch=0)")
    cursor = per_rank * plan["dp_size"]
    if cursor > plan["num_prompts"] * plan["epochs"]:
        raise ValueError("online resume cursor exceeds the rebuilt prompt plan")
    return cursor


def validate_resume_plan(state, plan, prompts, *, legacy_channel=None):
    cursor = resume_cursor(state, plan)
    saved = state.get(PLAN_KEY)
    if saved is not None:
        if saved != plan:
            raise ValueError("online prompt plan changed: data, preprocessing, seed, epochs or topology differ")
        return cursor
    # Legacy checkpoints have no content fingerprint. Never silently infer their
    # consumed order from a step count; require the original publication journal.
    if not legacy_channel:
        raise ValueError(
            "legacy online checkpoint lacks online_prompt_plan; supply "
            "training.resume_ref_channel pointing to the original refs.jsonl, "
            "and retain the original unchanged dataset/preprocessing"
        )
    from specforge.launch import _epoch_online_prompts

    expected = itertools.chain.from_iterable(
        _epoch_online_prompts(prompts, epoch, plan["epochs"], seed=plan["seed"])
        for epoch in range(plan["epochs"])
    )
    with open(legacy_channel, encoding="utf-8") as stream:
        for index, prompt in enumerate(itertools.islice(expected, cursor)):
            line = stream.readline()
            if not line:
                raise ValueError(f"legacy publication journal ends before consumed sample {index}")
            ref = json.loads(line)
            if not prompt.get("task_id") or ref.get("source_task_id") != prompt["task_id"]:
                raise ValueError(f"legacy publication order differs from rebuilt plan at sample {index}; refusing ambiguous replay")
    return cursor


class PromptProgress:
    """Checkpoint one bit per (epoch, original row), independent of capture order."""

    def __init__(self, plan, state=None, *, run_id=None):
        self.size = plan["num_prompts"] * plan["epochs"]
        self.quantum = plan["dp_size"] * plan["batch_size"] * plan["accumulation_steps"]
        self.prefix = f"{run_id}:plan-"
        self.restored = state is not None
        nbytes = (self.size + 7) // 8
        if state is None:
            self.bits = bytearray(nbytes)
            return
        if state.get(PLAN_KEY) != plan or PROGRESS_KEY not in state:
            raise ValueError(
                "multi-server resume requires a matching online prompt plan and "
                "consumed bitmap; legacy unordered checkpoints cannot be replayed safely"
            )
        resume_cursor(state, plan)
        bits = state[PROGRESS_KEY]
        if not isinstance(bits, (bytes, bytearray)) or len(bits) != nbytes:
            raise ValueError("invalid consumed bitmap length")
        mask = int.from_bytes(bits, "little")
        count = state["global_step"] * self.quantum
        if mask.bit_length() > self.size or mask.bit_count() != count:
            raise ValueError("consumed bitmap does not match the checkpoint step")
        # Each epoch joins all workers before the next epoch can publish.
        # A step may straddle epochs, but no earlier epoch can have holes.
        rows = plan["num_prompts"]
        boundary = count // rows * rows
        earlier = (1 << boundary) - 1
        if mask.bit_length() > boundary + rows or mask & earlier != earlier:
            raise ValueError("consumed bitmap crosses an unfinished epoch")
        self.bits = bytearray(bits)

    @staticmethod
    def task_id(index):
        return f"plan-{index}"

    def __contains__(self, index):
        return bool(self.bits[index // 8] & (1 << (index % 8)))

    def record(self, sample_ids):
        """Called only on the authority, with the entire optimizer-step union."""
        if len(sample_ids) != self.quantum:
            raise ValueError("incomplete optimizer window in multi-server acknowledgement")
        indices = set()
        for sample_id in sample_ids:
            if not sample_id.startswith(self.prefix):
                raise ValueError(f"unexpected managed sample ID: {sample_id}")
            index = int(sample_id[len(self.prefix):])
            if not 0 <= index < self.size or index in self or index in indices:
                raise ValueError(f"invalid or repeated managed sample ID: {sample_id}")
            indices.add(index)
        for index in indices:
            self.bits[index // 8] |= 1 << (index % 8)
