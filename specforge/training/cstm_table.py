"""Load a verified, immutable CSTM candidate table into persistent model buffers."""

import hashlib

import torch


def load_cstm_table(draft, path):
    options = draft.config.dflash_config.get("cstm")
    if options is None:
        raise ValueError("model.cstm_table_path requires CSTM")
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != options["table_sha256"]:
        raise ValueError("CSTM candidate table SHA-256 mismatch")
    table = torch.load(path, map_location="cpu", weights_only=True)
    if table["vocab_size"] != draft.config.vocab_size:
        raise ValueError("CSTM candidate table vocabulary mismatch")
    memory = draft.markov_head.memory
    for order in (2, 3):
        keys = table[f"keys{order}"]
        expected = getattr(memory, f"keys{order}")
        if keys.dtype != torch.int64 or keys.shape != expected.shape:
            raise ValueError("CSTM key shape/dtype mismatch")
        if keys.numel() and (
            keys.min() < 0 or keys.max() >= memory.vocab_size**order
            or (keys[1:] <= keys[:-1]).any()
        ):
            raise ValueError("CSTM keys must be unique, sorted and in range")
    ids = table["token_ids"]
    if ids.shape != memory.token_ids.shape or ids.dtype != torch.int32:
        raise ValueError("CSTM candidate shape/dtype mismatch")
    if (ids < -1).any() or (ids >= memory.vocab_size).any() or (ids[0] != -1).any():
        raise ValueError("Invalid CSTM candidate IDs")
    if (ids[1:] < 0).all(dim=-1).any():
        raise ValueError("CSTM entries must have at least one candidate")
    sorted_ids = ids.sort(dim=-1).values
    if ((sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] >= 0)).any():
        raise ValueError("Duplicate CSTM candidates")
    for name in ("keys2", "keys3", "token_ids"):
        getattr(memory, name).copy_(table[name])
