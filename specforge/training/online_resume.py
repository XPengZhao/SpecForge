"""Small, deterministic cursor contract for rebuilt managed online streams."""

import hashlib
import itertools
import json
import struct

import numpy as np

PLAN_KEY = "online_prompt_plan"
REBUILD_ENV = "SPECFORGE_ONLINE_REBUILD_CHECKPOINT"
PLAN_SUFFIX = ".prompt-plan.json"


def _prompt_json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _prompt_json(prompt):
    return json.dumps(
        prompt, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        default=_prompt_json_default,
    ).encode()


def _packed_text_field(value, dtype):
    # The text prompt builder already emits contiguous int32 IDs and int8 masks.
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype == dtype:
        return np.ascontiguousarray(value)
    if isinstance(value, list) and all(type(item) is int for item in value):
        bounds = np.iinfo(dtype)
        if not value or (min(value) >= bounds.min and max(value) <= bounds.max):
            return np.asarray(value, dtype=dtype)
    return None


_ID_DTYPE = np.dtype("<i4")
_MASK_DTYPE = np.dtype("i1")
_TEXT_KEYS = {"task_id", "payload"}
_PAYLOAD_KEYS = {"input_ids", "loss_mask"}
_TEXT_HEADER = struct.Struct("<QQQ")


def _hash_prompt_v2(digest, prompt):
    payload = prompt.get("payload")
    if (prompt.keys() == _TEXT_KEYS and isinstance(prompt["task_id"], str)
            and isinstance(payload, dict) and payload.keys() == _PAYLOAD_KEYS):
        ids = _packed_text_field(payload["input_ids"], _ID_DTYPE)
        mask = _packed_text_field(payload["loss_mask"], _MASK_DTYPE)
        if ids is not None and mask is not None:
            task_id = prompt["task_id"].encode()
            digest.update(b"T")
            digest.update(_TEXT_HEADER.pack(len(task_id), ids.nbytes, mask.nbytes))
            digest.update(task_id)
            digest.update(ids)
            digest.update(mask)
            return
    # Custom adapters can supply additional fields. Fingerprint all of them.
    encoded = _prompt_json(prompt)
    digest.update(b"J")
    digest.update(struct.pack("<Q", len(encoded)))
    digest.update(encoded)


def prompt_plan(prompts, *, seed, epochs, dp_size, batch_size, accumulation_steps, version=2):
    digest = hashlib.sha256()
    if version == 2:
        for prompt in prompts:
            _hash_prompt_v2(digest, prompt)
    elif version == 1:
        for prompt in prompts:
            digest.update(_prompt_json(prompt))
            digest.update(b"\n")
    else:
        raise ValueError(f"unsupported online prompt plan version: {version}")
    return dict(
        version=version, sha256=digest.hexdigest(), num_prompts=len(prompts),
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
    # The producer only needs cursor metadata during the full dataset scan.
    fields = (PLAN_KEY, "global_step", "epoch", "epoch_batch", "epoch_samples",
              "world_size", "batch_size", "accumulation_steps")
    return directory, {name: state[name] for name in fields if name in state}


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
