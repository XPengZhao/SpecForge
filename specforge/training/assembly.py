# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training-object assembly driven by the application composition root.

The application resolves one immutable algorithm registration and passes it
through every builder.  This module never resolves an algorithm name and never
constructs an in-process online target engine; online capture comes exclusively
from an external SGLang server through the disaggregated runtime.

Heavy model/data dependencies stay lazy so importing :mod:`specforge.training`
does not load Transformers, datasets, or a target backend.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from specforge.algorithms.contracts import FeatureMode
from specforge.algorithms.registry import AlgorithmRegistration
from specforge.config import Config
from specforge.training.provenance import (
    model_resume_provenance as _model_resume_provenance,
)


@dataclass
class ModelBundle:
    """Objects and capture metadata needed by one configured training run."""

    model: Any
    draft_model: Any
    draft_config: Any
    input_tools: Any = None
    target_head: Any = None
    target_hidden_size: int = 0
    target_vocab_size: int = 0
    draft_vocab_size: int = 0
    capture_layers: Optional[List[int]] = None
    strategy_kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class TrainingRun:
    """A fully assembled run with one lifecycle for rollout and training."""

    trainer: Any = None
    execute: Optional[Callable[[], int]] = None
    on_success: Optional[Callable[[int], None]] = None
    on_failure: Optional[Callable[[BaseException], None]] = None
    on_finally: Optional[Callable[[], None]] = None

    def __post_init__(self) -> None:
        if (self.trainer is None) == (self.execute is None):
            raise ValueError("a training run needs exactly one trainer or executor")
        if self.execute is not None and any(
            hook is not None
            for hook in (self.on_success, self.on_failure, self.on_finally)
        ):
            raise ValueError("lifecycle hooks belong to trainer-bearing runs only")

    def run(self) -> int:
        if self.execute is not None:
            return self.execute()
        try:
            result = self.trainer.fit()
            if self.on_success is not None:
                self.on_success(result)
            return result
        except BaseException as exc:
            if self.on_failure is not None:
                self.on_failure(exc)
            raise
        finally:
            if self.on_finally is not None:
                self.on_finally()


def _target_text_config(config):
    return getattr(config, "text_config", config)


def _torch_dtype(name: str):
    import torch

    return getattr(torch, name)


def _device():
    from specforge.utils import get_local_device

    return get_local_device()


def _load_draft(cfg: Config, algorithm: AlgorithmRegistration):
    """Construct the configured draft model without any legacy trainer code."""
    from specforge.modeling.draft.registry import resolve_draft
    from specforge.training.model_loading import resolve_draft_config

    provider = algorithm.providers.model
    draft_config = resolve_draft_config(cfg, provider=provider.draft_config)
    draft_model = provider.build_draft(cfg, draft_config)
    architecture = draft_config.architectures[0]
    expected_type = resolve_draft(architecture)
    if not isinstance(draft_model, expected_type):
        raise ValueError(
            f"training.strategy={algorithm.name!r} requires {architecture}, but "
            f"the resolved draft config builds "
            f"{type(draft_model).__name__}"
        )
    return draft_config, draft_model


def _load_text_tokenizer(cfg: Config):
    """Load tokenizer tooling used by current built-in text providers."""
    if cfg.model.input_modality != "text":
        raise ValueError(
            "built-in algorithms currently provide training-model input tooling "
            f"only for modality 'text', got {cfg.model.input_modality!r}; "
            "another modality must add its own input provider"
        )
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg.model.target_model_path,
        cache_dir=cfg.model.cache_dir,
        trust_remote_code=cfg.model.trust_remote_code,
    )


def _load_input_tools(
    cfg: Config,
    algorithm: AlgorithmRegistration,
    *,
    input_adapter=None,
):
    """Load modality tooling through the provider port or the text default."""

    if input_adapter is None and cfg.mode == "online":
        streaming = algorithm.providers.server_streaming_for(cfg.model.input_modality)
        input_adapter = streaming.create_input_adapter(cfg)
    if input_adapter is not None:
        return input_adapter.load_input_tools(cfg)
    return _load_text_tokenizer(cfg)


def build_model_bundle(cfg: Config, *, algorithm: AlgorithmRegistration) -> ModelBundle:
    """Build the method-specific composite model and frozen target pieces."""
    import torch
    from transformers import AutoConfig

    provider = algorithm.providers.model
    draft_config, draft_model = _load_draft(cfg, algorithm)
    needs_input_tools = provider.needs_input_tools(cfg, draft_model)
    input_tools = _load_input_tools(cfg, algorithm) if needs_input_tools else None
    target_config_loader = AutoConfig.from_pretrained
    if cfg.mode == "offline" and algorithm.name == "dspark":
        from specforge.modeling.target.offline_config import load_offline_target_config
        target_config_loader = load_offline_target_config
    target_config = target_config_loader(
        cfg.model.target_model_path,
        cache_dir=cfg.model.cache_dir,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    text_config = _target_text_config(target_config)
    if cfg.mode == "offline":
        from specforge.runtime.data_plane.deepspec_cache import (
            DeepSpecCacheReader, is_deepspec_cache,
        )

        for path in (cfg.data.hidden_states_path, cfg.data.eval_hidden_states_path):
            if path and is_deepspec_cache(path):
                if algorithm.name != "dspark":
                    raise ValueError("DeepSpec target caches currently require strategy=dspark")
                DeepSpecCacheReader(path).validate_model(
                    hidden_size=draft_config.hidden_size,
                    target_layer_ids=draft_model.target_layer_ids,
                    target_model_path=cfg.model.target_model_path,
                    target_config=target_config,
                )
    if getattr(target_config, "model_type", None) == "qwen4_exp":
        if cfg.mode != "offline" or algorithm.name != "dspark":
            raise ValueError("Qwen3.8 currently supports offline DSpark training only")
        if not cfg.data.hidden_states_path or not is_deepspec_cache(cfg.data.hidden_states_path):
            raise ValueError("Qwen3.8 requires a finalized DeepSpec cache with capture metadata")
        if draft_config.hidden_size != text_config.hidden_size or draft_config.vocab_size != text_config.vocab_size:
            raise ValueError("Qwen3.8 draft hidden/vocabulary dimensions do not match target")
    target_hidden_size = int(text_config.hidden_size)
    target_vocab_size = int(text_config.vocab_size)
    draft_vocab_size = int(
        getattr(draft_config, "draft_vocab_size", draft_config.vocab_size)
    )

    parts = provider.build_training_model(
        cfg, draft_model, draft_config, target_config, input_tools
    )
    if cfg.mode == "online" and parts.capture_layers is None:
        parts.capture_layers = provider.resolve_capture_layers(
            cfg, draft_config, target_config
        )

    # Keep the composite and target parts bf16 while avoiding accidental target
    # gradients. The optimizer still receives the strategy's trainable module.
    if parts.target_head is not None and isinstance(parts.target_head, torch.nn.Module):
        parts.target_head.requires_grad_(False)

    return ModelBundle(
        model=parts.model,
        draft_model=draft_model,
        draft_config=draft_config,
        input_tools=input_tools,
        target_head=parts.target_head,
        target_hidden_size=target_hidden_size,
        target_vocab_size=target_vocab_size,
        draft_vocab_size=draft_vocab_size,
        capture_layers=parts.capture_layers,
        # This mapping also carries the provider-bound checkpoint policy. It is
        # forwarded unchanged through every trainer-bearing topology.
        strategy_kwargs=algorithm.providers.step.bind_runtime(
            cfg,
            draft_model,
            parts.model,
            model_provenance=_model_resume_provenance(
                cfg,
                draft_config,
                target_config,
                capture_layers=parts.capture_layers,
            ),
        ),
    )


class _ConfiguredOptimizerFactory:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.total_steps = cfg.training.total_steps or cfg.training.max_steps
        self.resume_learning_rate = cfg.training.resume_learning_rate

    def configure_total_steps(self, total_steps: int) -> None:
        if self.total_steps is None:
            self.total_steps = total_steps
        elif self.total_steps != total_steps:
            raise ValueError(
                "optimizer/controller schedule mismatch: "
                f"{self.total_steps} != {total_steps}"
            )

    def __call__(self, draft_module):
        from specforge.optimizer import BF16Optimizer

        if self.total_steps is None:
            raise RuntimeError("optimizer total_steps was not resolved before assembly")
        t = self.cfg.training
        return BF16Optimizer(
            draft_module,
            lr=t.learning_rate,
            engram_table_5x_lr=t.dspark_engram_table_5x_lr,
            backbone_muon=t.dspark_backbone_muon,
            max_grad_norm=t.max_grad_norm,
            warmup_ratio=t.warmup_ratio,
            total_steps=self.total_steps,
        )


def _optimizer_factory(cfg: Config):
    return _ConfiguredOptimizerFactory(cfg)


def _logger(metrics, step):
    if int(os.environ.get("RANK", "0")) != 0:
        return
    printable = {}
    for key, value in metrics.items():
        try:
            printable[key] = float(value)
        except (TypeError, ValueError):
            try:
                printable[key] = [float(item) for item in value]
            except (TypeError, ValueError):
                continue
    loss_keys = ("train/loss", "loss", "eval/loss")
    printable = {
        **{key: printable[key] for key in loss_keys if key in printable},
        **{key: value for key, value in printable.items() if key not in loss_keys},
    }
    timing = []
    for name, label, scale, unit in (
        ("elapsed_sec", "elapsed", 60, "min"),
        ("log_interval_sec", "interval", 1, "s"),
        ("seconds_per_step", "sec/step", 1, "s"),
    ):
        for key in (f"train/{name}", name):
            if key in printable:
                timing.append(f"{label}={printable.pop(key) / scale:.1f}{unit}")
                break
    for key in ("train/eta_sec", "eta_sec"):
        if key in printable:
            seconds = max(0, round(printable.pop(key)))
            hours, seconds = divmod(seconds, 3600)
            minutes, seconds = divmod(seconds, 60)
            timing.append(f"remaining={hours}h{minutes:02d}m{seconds:02d}s")
            break
    step_label = str(step)
    for key in ("train/end_step", "end_step"):
        if key in printable:
            step_label += f"/{int(printable.pop(key))}"
            break
    # Keep the console concise; the JSONL and tracker retain both clocks.
    perf = {k.split("perf/", 1)[1]: printable.pop(k) for k in list(printable)
            if k.startswith(("perf/", "train/perf/"))}
    if "samples_per_s_per_rank" in perf:
        clock = "stream" if "fetch_stream_pct" in perf else "host"
        timing.append(f"step={perf['step_ms']:.1f}ms {perf['samples_per_s_per_rank']:.2f} samples/s/rank")
        timing.append(f"fetch_host={perf['fetch_host_pct']:.1f}%")
        if clock == "stream":
            timing.append(f"fetch_stream={perf['fetch_stream_pct']:.1f}%")
        if "valid_anchor_pct" in perf:
            timing.append(f"valid_anchors={perf['valid_anchor_pct']:.1f}%")
            timing.append(f"valid_positions={perf['valid_position_pct']:.1f}%")
        if "peak_allocated_gib" in perf:
            timing.append(f"peak_allocated={perf['peak_allocated_gib']:.2f} GiB")
            timing.append(f"peak_reserved={perf['peak_reserved_gib']:.2f} GiB")
        stages = ("data_fetch", "forward", "forward_loss", "loss", "backward", "optimizer", "ack")
        durations = " ".join(
            f"{stage}={perf[key]:.1f}" for stage in stages
            if (key := f"{stage}_{clock}_ms") in perf
        )
        timing.append(f"{clock} ms/step: {durations}")
        if perf["trace_active"]:
            timing.append("trace window")
    suffix = " | " + " | ".join(timing) if timing else ""
    print(f"step {step_label}: {printable}{suffix}", flush=True)


def _configured_logger(cfg: Config):
    """Create an external tracker only for a trainer-bearing run."""
    if cfg.tracking.report_to == "none" or cfg.training.role == "producer":
        return _logger

    from types import SimpleNamespace

    from functools import partial

    from specforge.training.tracking import create_tracker_logger, dspark_tensorboard_metrics

    options = cfg.tracking.model_dump()
    options["wandb_project"] = options["wandb_project"] or "specforge"
    options["wandb_name"] = options["wandb_name"] or cfg.run_id
    options["swanlab_project"] = options["swanlab_project"] or "specforge"
    options["swanlab_name"] = options["swanlab_name"] or cfg.run_id
    options["mlflow_experiment_name"] = options["mlflow_experiment_name"] or "specforge"
    options["mlflow_run_name"] = options["mlflow_run_name"] or cfg.run_id
    metric_filter = None
    if (cfg.training.strategy in {"dspark", "dflash"}
            and cfg.tracking.report_to == "tensorboard"):
        metric_filter = partial(
            dspark_tensorboard_metrics,
            loss_mode=(
                cfg.training.dspark_loss_mode
                if (cfg.training.strategy == "dspark" or cfg.training.loss_type == "dspark")
                else "original"
            ),
            diagnostics=cfg.tracking.dspark_diagnostics,
        )
    return create_tracker_logger(
        SimpleNamespace(**options), cfg.output_dir, console_logger=_logger,
        metric_filter=metric_filter,
    )


def _close_configured_logger(logger) -> None:
    close = getattr(logger, "close", None)
    if callable(close):
        close()


def _prompt_cache_key(cfg: Config, *, path: Optional[str] = None) -> str:
    import json

    identity = {
        "path": path or cfg.data.prompts_path or cfg.data.train_data_path,
        "max_length": cfg.data.max_length,
        "chat_template": cfg.data.chat_template,
        "is_preformatted": cfg.data.is_preformatted,
        "train_only_last_turn": cfg.data.train_only_last_turn,
        "max_prompts": cfg.data.max_prompts,
        "target_model": cfg.model.target_model_path,
        "draft_config": cfg.model.draft_model_config,
        "draft_checkpoint": cfg.model.draft_checkpoint_path,
        "draft_num_hidden_layers": cfg.model.draft_num_hidden_layers,
        "draft_block_size": cfg.model.draft_block_size,
        "strategy": cfg.training.strategy,
        "input_modality": cfg.model.input_modality,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _can_cache_prompts(cfg, algorithm):
    return (
        algorithm.name == "dspark"
        and cfg.model.input_modality == "text"
        and cfg.data.mmap_prompts
        and cfg.data.cache_dir
        and not cfg.data.max_prompts
        and bool(cfg.data.train_data_path)
    )


def prepare_online_cache(cfg, algorithm, *, import_legacy=False):
    """Prepare the same disk format as the producer without launching services."""
    from specforge.data.prompt_cache import prepare_cached_prompts
    from specforge.training.model_loading import resolve_draft_config

    if cfg.mode != "online" or not _can_cache_prompts(cfg, algorithm):
        raise ValueError("--prepare-only requires full online DSpark text data with mmap_prompts")
    if import_legacy and cfg.data.cache_key is not None:
        raise ValueError("Legacy cache import requires automatic cache keys")
    draft = resolve_draft_config(cfg, provider=algorithm.providers.model.draft_config)
    prompts = prepare_cached_prompts(
        cfg.data.train_data_path, _load_input_tools(cfg, algorithm),
        data=cfg.data, target_model=cfg.model.target_model_path,
        min_loss_tokens=algorithm.providers.model.minimum_loss_tokens(cfg, draft),
        legacy_key=_prompt_cache_key(cfg) if import_legacy else None,
    )
    if not prompts:
        raise ValueError("Expected nonempty raw conversation data with valid training tokens")
    return len(prompts)


def _prepare_prompts(
    cfg: Config,
    tokenizer,
    *,
    algorithm: AlgorithmRegistration,
    draft_config,
    path: Optional[str] = None,
    cache_key: Optional[str] = None,
) -> Sequence[dict]:
    """Prepare one prompt source with an optional path/cache namespace override.

    Training keeps the configured cache key. Evaluation supplies its own path
    and derived key so it can never read or overwrite the training prompt cache.
    """
    if cfg.model.input_modality != "text":
        raise ValueError(
            "the built-in prompt preparer supports only modality 'text'; "
            f"algorithm {algorithm.name!r} must provide a ServerInputAdapter "
            f"for {cfg.model.input_modality!r}"
        )
    from specforge.data.prompt_builder import prepare_prompt_tasks

    configured_path = cfg.data.prompts_path or cfg.data.train_data_path
    source_path = path or configured_path
    if not source_path:
        raise ValueError("prompt preparation requires a non-empty data path")
    min_loss_tokens = algorithm.providers.model.minimum_loss_tokens(cfg, draft_config)
    if path is None and cache_key is None and _can_cache_prompts(cfg, algorithm):
        from specforge.data.prompt_cache import prepare_cached_prompts

        cached = prepare_cached_prompts(
            source_path, tokenizer, data=cfg.data, min_loss_tokens=min_loss_tokens,
            target_model=cfg.model.target_model_path,
        )
        if cached is not None:
            return cached
    if cache_key is None:
        cache_key = (
            cfg.data.cache_key
            if path is None and cfg.data.cache_key is not None
            else _prompt_cache_key(cfg, path=source_path)
        )
    return prepare_prompt_tasks(
        source_path,
        tokenizer,
        chat_template=cfg.data.chat_template,
        max_length=cfg.data.max_length,
        is_preformatted=cfg.data.is_preformatted,
        train_only_last_turn=cfg.data.train_only_last_turn,
        cache_dir=cfg.data.cache_dir,
        cache_key=cache_key,
        num_proc=cfg.data.build_dataset_num_proc,
        prompt_build_num_proc=cfg.data.prompt_build_num_proc,
        min_loss_tokens=min_loss_tokens,
        max_prompts=cfg.data.max_prompts,
    )


def _install_dataset_vocab_mapping(
    cfg: Config,
    bundle: ModelBundle,
    *,
    counts: Counter,
    dataset_identity: str,
) -> None:
    """Build, cache, and install one deterministic EAGLE vocabulary map."""
    if (
        cfg.model.vocab_mapping_path
        or bundle.draft_vocab_size == bundle.target_vocab_size
    ):
        return

    key = hashlib.sha256(
        (
            f"{dataset_identity}:{bundle.target_vocab_size}:"
            f"{bundle.draft_vocab_size}"
        ).encode()
    ).hexdigest()
    directory = os.path.join(cfg.data.cache_dir, "vocab_mapping")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{key}.pt")
    if os.path.exists(path):
        bundle.draft_model.load_vocab_mapping(path)
        return

    import torch

    from specforge.data.preprocessing import process_token_dict_to_mappings

    d2t, t2d = process_token_dict_to_mappings(
        counts,
        bundle.draft_vocab_size,
        bundle.target_vocab_size,
    )

    # Every rank derives the same mapping and installs it directly, so training
    # does not depend on a shared cache filesystem. Rank 0 alone persists the
    # reusable cache file, avoiding concurrent torch.save writes.
    bundle.draft_model.d2t.copy_(d2t)
    bundle.draft_model.t2d.copy_(t2d)
    bundle.draft_model.vocab_mapping_loaded = True
    distributed = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    if not distributed or torch.distributed.get_rank() == 0:
        temporary = f"{path}.{os.getpid()}.tmp"
        torch.save({"d2t": d2t, "t2d": t2d}, temporary)
        os.replace(temporary, path)


def _ensure_offline_vocab_mapping(
    cfg: Config,
    bundle: ModelBundle,
    algorithm: AlgorithmRegistration,
) -> None:
    """Derive a local-offline map from the exact feature ids and loss masks."""
    if FeatureMode.OFFLINE not in algorithm.providers.vocab_mapping_modes:
        return
    if (
        cfg.model.vocab_mapping_path
        or bundle.draft_vocab_size == bundle.target_vocab_size
    ):
        return

    from specforge.runtime.data_plane.offline_reader import list_feature_files
    from specforge.training.vocab_mapping import count_effective_feature_tokens

    identity_parts = []
    for path in list_feature_files(cfg.data.hidden_states_path):
        stat = os.stat(path)
        identity_parts.append((os.path.abspath(path), stat.st_size, stat.st_mtime_ns))
    identity = json.dumps(
        {
            "kind": "offline-features-v1",
            "files": identity_parts,
            "max_length": cfg.data.max_length,
        },
        sort_keys=True,
    )
    counts = count_effective_feature_tokens(
        cfg.data.hidden_states_path,
        max_length=cfg.data.max_length,
        target_vocab_size=bundle.target_vocab_size,
    )
    _install_dataset_vocab_mapping(
        cfg,
        bundle,
        counts=counts,
        dataset_identity=identity,
    )


def _dataloader_num_workers(cfg: Config, algorithm: AlgorithmRegistration) -> int:
    dataloader_num_workers = cfg.data.dataloader_num_workers
    if dataloader_num_workers is None:
        dataloader_num_workers = (
            algorithm.providers.model.default_dataloader_num_workers
        )
    return dataloader_num_workers


def _profiling_options(cfg: Config):
    from specforge.training.profiling import ProfilingOptions

    return ProfilingOptions(
        enabled=cfg.profiling.enabled,
        timing=cfg.profiling.timing,
        start_step=cfg.profiling.start_step,
        num_steps=cfg.profiling.num_steps,
        record_shapes=cfg.profiling.record_shapes,
    )


def _common_launch_kwargs(
    cfg: Config,
    bundle: ModelBundle,
    algorithm: AlgorithmRegistration,
    *,
    logger=_logger,
) -> Dict[str, Any]:
    t = cfg.training
    # USP shards one logical sample over ``sp_size`` ranks.  Preserve the
    # legacy optimizer-window semantics: one user accumulation unit represents
    # a complete logical sequence, not one local sequence shard.
    accumulation_steps = t.accumulation_steps
    if t.attention_backend == "usp":
        accumulation_steps *= t.sp_ulysses_size * t.sp_ring_size
    return dict(
        algorithm=algorithm,
        modality=cfg.model.input_modality,
        optimizer_factory=_optimizer_factory(cfg),
        run_id=cfg.run_id,
        output_dir=cfg.output_dir,
        batch_size=t.batch_size,
        accumulation_steps=accumulation_steps,
        max_steps=t.max_steps,
        total_steps=t.total_steps,
        save_interval=t.save_interval,
        eval_interval=t.eval_interval,
        max_checkpoints=t.max_checkpoints,
        temp_save_interval=t.temp_save_interval,
        temp_keep=t.temp_keep,
        overwrite_checkpoints=t.overwrite_checkpoints,
        logger=logger,
        log_interval=t.log_interval,
        strategy_kwargs=bundle.strategy_kwargs,
        tp_size=t.tp_size,
        sp_ulysses_size=t.sp_ulysses_size,
        sp_ring_size=t.sp_ring_size,
        activation_checkpointing=t.activation_checkpointing,
        dataloader_num_workers=_dataloader_num_workers(cfg, algorithm),
        profiling_options=_profiling_options(cfg),
        resume_reset_data_position=t.resume_reset_data_position,
    )


def build_training_run(
    cfg: Config,
    *,
    algorithm: AlgorithmRegistration,
) -> TrainingRun:
    """Assemble one validated run from an already-resolved algorithm.

    Offline training may run in one process or with a disaggregated feature
    source.  Online training is always disaggregated and captures through
    external SGLang servers; colocated online execution is intentionally absent.
    """

    if algorithm.name != cfg.training.strategy:
        raise ValueError(
            "resolved algorithm does not match training.strategy: "
            f"{algorithm.name!r} != {cfg.training.strategy!r}"
        )

    t = cfg.training
    if t.role != "producer":
        import torch.distributed as dist

        cfg.validate_world_size(dist.get_world_size() if dist.is_initialized() else 1)

    if cfg.mode == "online" and cfg.deployment.mode != "disaggregated":
        raise ValueError(
            "online training is server-only and requires "
            "deployment.mode='disaggregated'"
        )

    if cfg.deployment.mode == "disaggregated":
        from specforge.training.disaggregated import build_disaggregated_run

        run_logger = _configured_logger(cfg)
        try:
            return build_disaggregated_run(
                cfg,
                algorithm=algorithm,
                build_model_bundle=lambda run_cfg: build_model_bundle(
                    run_cfg, algorithm=algorithm
                ),
                prepare_prompts=lambda run_cfg, tokenizer, **kwargs: _prepare_prompts(
                    run_cfg,
                    tokenizer,
                    algorithm=algorithm,
                    **kwargs,
                ),
                optimizer_factory=_optimizer_factory,
                logger=run_logger,
            )
        except BaseException:
            _close_configured_logger(run_logger)
            raise

    if cfg.mode != "offline":
        raise ValueError("colocated execution supports offline training only")

    bundle = build_model_bundle(cfg, algorithm=algorithm)
    from specforge.launch import build_offline_runtime

    _ensure_offline_vocab_mapping(cfg, bundle, algorithm)
    run_logger = _configured_logger(cfg)
    try:
        trainer = build_offline_runtime(
            hidden_states_path=cfg.data.hidden_states_path,
            eval_hidden_states_path=cfg.data.eval_hidden_states_path or None,
            draft_model=bundle.model,
            target_head=bundle.target_head,
            ttt_length=t.ttt_length,
            max_len=cfg.data.max_length,
            num_epochs=t.num_epochs,
            use_usp_preprocess=(t.attention_backend == "usp"),
            seed=t.seed,
            offline_shuffle=cfg.data.offline_shuffle,
            dspark_supervision=cfg.data.dspark_supervision,
            resume_from=t.resume_from,
            **_common_launch_kwargs(
                cfg,
                bundle,
                algorithm,
                logger=run_logger,
            ),
        )
    except BaseException:
        _close_configured_logger(run_logger)
        raise
    return TrainingRun(trainer=trainer)


__all__ = [
    "ModelBundle",
    "TrainingRun",
    "build_model_bundle",
    "build_training_run",
]
