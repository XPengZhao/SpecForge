"""Prepare CSTM before starting services or distributed process groups."""

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hydrate_options(requested, saved):
    """Fixed recipes omit derived layout; explicit layouts must match exactly."""
    for key, value in requested.items():
        if key in saved and saved[key] != value:
            raise ValueError(f"CSTM configuration differs from saved table: {key}")
    for key in ("lookup_version", "candidate_count", "query_rank", "entry_counts", "table_sha256"):
        if key not in saved:
            raise ValueError(f"CSTM checkpoint is missing {key}")
    return dict(saved)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = stream.name
        json.dump(value, stream, indent=2)
    os.replace(temporary, path)


def cached_table(rows_factory, directory, options, vocab_size, *, num_proc=1):
    """The lock and atomic rename make concurrent launches share a complete table."""
    import torch
    from filelock import FileLock
    from specforge.training.cstm_builder import count_transitions_parallel, select_table

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "candidates.pt"
    with FileLock(str(directory / "build.lock")):
        if not path.exists():
            print(f"CSTM: building candidate table in {directory}", flush=True)
            with tempfile.TemporaryDirectory(dir=directory) as work:
                with sqlite3.connect(Path(work) / "counts.sqlite") as db:
                    count_transitions_parallel(rows_factory(), db, vocab_size, num_proc=num_proc, work_dir=work)
                    table = select_table(db, options.get("entries_per_order", 1300000),
                                         options["candidate_count"], options.get("min_count", 2), vocab_size)
                if len(table["keys2"]) + len(table["keys3"]) == 0:
                    raise ValueError("CSTM: no n-grams meet min_count")
                torch.save(table, Path(work) / "candidates.pt")
                os.replace(Path(work) / "candidates.pt", path)
        else:
            print(f"CSTM: reusing {path}", flush=True)
    return path


def prepare_cstm_run(cfg, algorithm):
    """Return CLI overrides so children receive the same resolved recipe/cache."""
    if cfg.training.strategy != "dspark" or not cfg.model.draft_model_config:
        return []
    # Most runs never import model/tokenizer code here.
    source = Path(cfg.model.draft_model_config)
    if not source.is_file():
        return []
    config = json.loads(source.read_text())
    options = config.get("dflash_config", {}).get("cstm")
    if config.get("dflash_config", {}).get("markov_head_type") != "cstm":
        return []
    if options is None:
        raise ValueError("CSTM requires cstm options")
    if min(options.get("entries_per_order", 1300000), options.get("min_count", 2),
           options["candidate_count"], options["query_rank"]) < 1:
        raise ValueError("CSTM dimensions and min_count must be positive")

    if "entry_counts" in options and "table_sha256" in options:
        if cfg.training.resume_from:
            cfg.model.cstm_table_path = None
            return ["model.cstm_table_path=null"]
        if cfg.model.cstm_table_path:
            return []

    overrides = []
    if cfg.training.resume_from:
        from specforge.export.checkpoint_io import resolve_training_state
        state = resolve_training_state(cfg.training.resume_from)
        saved = state.get("dspark_cstm")
        if saved is None:
            raise ValueError("CSTM resume requires a CSTM checkpoint")
        options = hydrate_options(options, saved)
        # The trainer restores the immutable buffers with the other model weights.
        cfg.model.cstm_table_path = None
        overrides.append('model.cstm_table_path=null')
        del state
    else:
        import torch
        path = cfg.model.cstm_table_path
        if not path:
            if cfg.mode != "online" or cfg.model.input_modality != "text":
                raise ValueError("Automatic CSTM tables require online text training; provide model.cstm_table_path")
            from specforge.training.assembly import _load_text_tokenizer, _prepare_prompts
            from specforge.training.model_loading import resolve_draft_config

            tokenizer = _load_text_tokenizer(cfg)
            draft_config = resolve_draft_config(cfg, provider=algorithm.providers.model.draft_config)
            data_path = cfg.data.prompts_path or cfg.data.train_data_path
            if not data_path:
                raise ValueError("CSTM requires training data")
            tokenizer_state = (tokenizer.backend_tokenizer.to_str() if hasattr(tokenizer, "backend_tokenizer")
                               else json.dumps(tokenizer.get_vocab(), sort_keys=True))
            identity = dict(
                version=1, data_sha256=sha256(data_path), tokenizer=tokenizer_state,
                special_tokens=tokenizer.special_tokens_map, tokenizer_chat_template=tokenizer.chat_template,
                chat_template=cfg.data.chat_template, max_length=cfg.data.max_length,
                is_preformatted=cfg.data.is_preformatted, train_only_last_turn=cfg.data.train_only_last_turn,
                max_prompts=cfg.data.max_prompts,
                min_loss_tokens=algorithm.providers.model.minimum_loss_tokens(cfg, draft_config),
            )
            prompt_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            cfg.data.cache_dir = cfg.data.cache_dir or "./cache"
            cfg.data.cache_key = "cstm-prompts-" + prompt_key
            overrides.extend([f"data.cache_dir={cfg.data.cache_dir}", f"data.cache_key={cfg.data.cache_key}"])
            table_identity = dict(prompt_key=prompt_key, options=options, vocab_size=config["vocab_size"])
            key = hashlib.sha256(json.dumps(table_identity, sort_keys=True).encode()).hexdigest()
            def rows():
                prompts = _prepare_prompts(cfg, tokenizer, algorithm=algorithm, draft_config=draft_config)
                return (prompt["payload"] for prompt in prompts)
            path = cached_table(rows, Path(cfg.data.cache_dir) / "cstm" / key, options, config["vocab_size"],
                                num_proc=cfg.data.cstm_count_num_proc)
        table = torch.load(path, map_location="cpu", weights_only=True)
        if table["vocab_size"] != config["vocab_size"] or table["token_ids"].shape[1] != options["candidate_count"]:
            raise ValueError("CSTM table vocabulary/candidate_count mismatch")
        resolved = dict(options, entry_counts=[len(table['keys2']), len(table['keys3'])], table_sha256=sha256(path))
        options = hydrate_options(options, resolved)
        cfg.model.cstm_table_path = str(Path(path).resolve())
        overrides.append(f"model.cstm_table_path={cfg.model.cstm_table_path}")
    config['dflash_config']['cstm'] = options
    # Content-addressed config avoids collisions when two runs share an output root.
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    resolved_path = Path(cfg.data.cache_dir or "./cache") / "cstm" / f"draft-{key}.json"
    atomic_json(resolved_path, config)
    cfg.model.draft_model_config = str(resolved_path.resolve())
    overrides.append(f"model.draft_model_config={cfg.model.draft_model_config}")
    return overrides
