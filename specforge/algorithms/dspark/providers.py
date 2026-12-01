"""Built-in DSpark registration and executable providers."""

from __future__ import annotations

from specforge.algorithms.common.defaults import (
    empty_options,
    no_missing_checkpoint_keys,
)
from specforge.algorithms.common.dflash_family_data import (
    DSPARK_NORMALIZER_ID,
    build_dspark_collator,
    build_offline_dspark_normalizer,
    build_offline_dspark_reader,
)
from specforge.algorithms.common.providers import (
    AlgorithmProviders,
    DraftConfigProvider,
    ModelProvider,
    OfflineDataProvider,
    ServerCaptureLayout,
    ServerStreamingProvider,
    StepProvider,
    make_registration,
)
from specforge.algorithms.contracts import (
    AlgorithmCapabilities,
    AlgorithmSpec,
    DraftRequirement,
    FeatureContract,
    FeatureMode,
    OfflineStorageContract,
)

ALGORITHM_NAME = "dspark"
DRAFT_ARCHITECTURE = "DSparkDraftModel"
DEEPSEEK_V4_DRAFT_ARCHITECTURE = "DeepseekV4DSparkDraftModel"
GLM52_DRAFT_ARCHITECTURE = "Glm52DSparkDraftModel"


class DSparkDraftConfigProvider(DraftConfigProvider):
    """DSpark accepts generic, DeepSeek-V4, and GLM-5.2 draft models."""

    @property
    def compatible_architectures(self) -> frozenset[str]:
        return frozenset(
            {
                DRAFT_ARCHITECTURE,
                DEEPSEEK_V4_DRAFT_ARCHITECTURE,
                GLM52_DRAFT_ARCHITECTURE,
            }
        )


def build_step(wrapped_model, *, target_head=None, **_options):
    del target_head
    from specforge.training.strategies.base import DSparkTrainStrategy

    return DSparkTrainStrategy(wrapped_model)


def resume_contract(config, draft_model, training_model):
    """Persist resolved DSpark model, sampling, and objective semantics."""

    draft_layers = getattr(draft_model, "mtp", None)
    num_draft_layers = (
        len(draft_layers)
        if draft_layers is not None
        else int(draft_model.config.num_hidden_layers)
    )
    contract = {
        "dspark_draft_num_hidden_layers": num_draft_layers,
        "dspark_target_layer_ids": tuple(
            int(layer_id) for layer_id in draft_model.target_layer_ids
        ),
        "dspark_sample_from_anchor": getattr(draft_model, "sample_from_anchor", True),
        "dspark_pos0_no_markov": bool(getattr(draft_model, "pos0_no_markov", False)),
        "dspark_block_size": int(training_model.block_size),
        "dspark_mask_token_id": int(training_model.mask_token_id),
        "dspark_context_window": getattr(draft_model, "context_window", None),
        "dspark_mlp_type": str(
            (getattr(draft_model.config, "dflash_config", None) or {}).get(
                "mlp_type",
                "unspecified",
            )
        ),
        "dspark_attention_backend": str(training_model.attention_backend),
        "dspark_num_anchors": int(training_model.num_anchors),
        "dspark_loss_decay_gamma": training_model.loss_decay_gamma,
        "dspark_ce_loss_alpha": float(training_model.dspark_ce_loss_alpha),
        "dspark_l1_loss_alpha": float(training_model.dspark_l1_loss_alpha),
        "dspark_confidence_head_alpha": float(
            training_model.dspark_confidence_head_alpha
        ),
    }
    if str(training_model.dspark_loss_mode) == "kl":
        contract["dspark_loss_mode"] = "kl"
        contract["dspark_kl_loss_alpha"] = float(training_model.dspark_kl_loss_alpha)
    if str(training_model.dspark_loss_mode) == "lk":
        contract["dspark_loss_mode"] = "lk"
        contract["dspark_lk_loss_type"] = str(training_model.dspark_lk_loss_type)
        contract["dspark_lk_loss_alpha"] = float(training_model.dspark_lk_loss_alpha)
        contract["dspark_lk_kl_scale"] = float(training_model.dspark_lk_kl_scale)
        contract["dspark_lk_kl_decay"] = float(training_model.dspark_lk_kl_decay)
    if getattr(getattr(draft_model, "markov_head", None), "markov_head_type", None) == "cstm":
        contract["dspark_cstm"] = dict(draft_model.config.dflash_config["cstm"])
        contract["dspark_train_cstm_only"] = config.training.dspark_train_cstm_only
    elif getattr(draft_model, "requires_engram_history", False):
        contract["dspark_engram_table_5x_lr"] = config.training.dspark_engram_table_5x_lr
        contract["dspark_train_engram_only"] = config.training.dspark_train_engram_only
        contract["dspark_engram"] = dict(draft_model.config.dflash_config["engram"])
    tau_alpha = float(getattr(training_model, "dspark_tau_loss_alpha", 0.0))
    if tau_alpha > 0:
        contract["dspark_tau_loss_alpha"] = tau_alpha
        contract["dspark_tau_objective_version"] = "mean_valid_block_prefix_deficit_v1"
    return contract


def build_draft(config, draft_config):
    from specforge.algorithms.model_providers import build_registered_draft

    draft = build_registered_draft(config, draft_config)
    if getattr(config.model, "cstm_table_path", None):
        from specforge.training.cstm_table import load_cstm_table
        load_cstm_table(draft, config.model.cstm_table_path)
    if getattr(getattr(draft, "markov_head", None), "markov_head_type", None) == "cstm":
        if not getattr(config.model, "cstm_table_path", None) and not config.training.resume_from:
            raise ValueError("CSTM requires model.cstm_table_path or resume_from")
    if config.training.dspark_train_cstm_only:
        if getattr(getattr(draft, "markov_head", None), "markov_head_type", None) != "cstm":
            raise ValueError("dspark_train_cstm_only requires a CSTM head")
        if not config.model.draft_checkpoint_path and not config.training.resume_from:
            raise ValueError("CSTM-only training requires baseline weights or resume_from")
        if not config.model.cstm_table_path and not config.training.resume_from:
            raise ValueError("Fresh CSTM training requires model.cstm_table_path")
        draft.requires_grad_(False)
        draft.markov_head.memory.requires_grad_(True)
    if config.training.dspark_train_engram_only:
        if getattr(getattr(draft, "markov_head", None), "markov_head_type", None) != "engram":
            raise ValueError("training.dspark_train_engram_only requires an Engram Markov head")
        draft.requires_grad_(False)
        draft.markov_head.memory.requires_grad_(True)
    return draft


def apply_draft_overrides(config, draft_config):
    architectures = set(getattr(draft_config, "architectures", None) or ())
    nested_architectures = {
        DEEPSEEK_V4_DRAFT_ARCHITECTURE,
        GLM52_DRAFT_ARCHITECTURE,
    }
    if not architectures.intersection(nested_architectures):
        return None

    method_config = dict(getattr(draft_config, "dflash_config", None) or {})
    if config.model.draft_num_hidden_layers is not None:
        method_config["num_layers"] = config.model.draft_num_hidden_layers
    if config.model.draft_block_size is not None:
        method_config["block_size"] = config.model.draft_block_size
    draft_config.dflash_config = method_config
    return {"num_hidden_layers", "block_size"}


def build_training_model(config, draft_model, draft_config, target_config, tokenizer):
    from specforge.algorithms.model_providers import build_dspark_model

    return build_dspark_model(
        config,
        draft_model,
        draft_config,
        target_config,
        tokenizer,
    )


def resolve_capture_layers(config, draft_config, target_config):
    from specforge.algorithms.model_providers import resolve_dflash_capture_layers

    return resolve_dflash_capture_layers(config, draft_config, target_config)


def minimum_loss_tokens(config, draft_config):
    from specforge.algorithms.model_providers import dflash_min_loss_tokens

    return dflash_min_loss_tokens(config, draft_config)


def needs_input_tools(config, draft_model):
    from specforge.algorithms.model_providers import dflash_needs_input_tools

    return dflash_needs_input_tools(config, draft_model)


def algorithm_spec() -> AlgorithmSpec:
    required = {
        "input_ids",
        "loss_mask",
        "hidden_states",
        "target_last_hidden_states",
    }
    return AlgorithmSpec(
        name=ALGORITHM_NAME,
        draft=DraftRequirement(
            compatible_architectures={
                DRAFT_ARCHITECTURE,
                DEEPSEEK_V4_DRAFT_ARCHITECTURE,
                GLM52_DRAFT_ARCHITECTURE,
            },
            default_architecture=DRAFT_ARCHITECTURE,
            supported_overrides={"num_hidden_layers", "block_size"},
        ),
        feature_contracts=(
            FeatureContract(
                mode=FeatureMode.OFFLINE,
                modality="text",
                required_tensors=required,
                allowed_target_representations={"hidden_state"},
                default_target_representation="hidden_state",
                storage=OfflineStorageContract(
                    format="specforge_hidden_states_v1",
                    required_tensors={
                        "input_ids",
                        "loss_mask",
                        "aux_hidden_state",
                        "hidden_state",
                    },
                    normalizer=DSPARK_NORMALIZER_ID,
                ),
            ),
            FeatureContract(
                mode=FeatureMode.STREAMING,
                modality="text",
                required_tensors=required,
                allowed_target_representations={"hidden_state"},
                default_target_representation="hidden_state",
            ),
        ),
        capabilities=AlgorithmCapabilities(
            attention_backends={"eager", "sdpa", "flex_attention"},
        ),
    )


def algorithm_providers() -> AlgorithmProviders:
    return AlgorithmProviders(
        algorithm_name=ALGORITHM_NAME,
        step=StepProvider(
            build=build_step,
            options=empty_options,
            resume_contract=resume_contract,
            allowed_missing_checkpoint_keys=no_missing_checkpoint_keys,
            uses_external_target_head=False,
        ),
        model=ModelProvider(
            draft_config=DSparkDraftConfigProvider(
                architecture=DRAFT_ARCHITECTURE,
                expected_auto_map_model="dspark.DSparkDraftModel",
                apply_overrides=apply_draft_overrides,
            ),
            build_draft=build_draft,
            build_training_model=build_training_model,
            resolve_capture_layers=resolve_capture_layers,
            minimum_loss_tokens=minimum_loss_tokens,
            needs_input_tools=needs_input_tools,
            default_dataloader_num_workers=8,
        ),
        offline=(
            OfflineDataProvider(
                modality="text",
                normalizer_id=DSPARK_NORMALIZER_ID,
                build_reader=build_offline_dspark_reader,
                build_normalizer=build_offline_dspark_normalizer,
                build_collator=build_dspark_collator,
            ),
        ),
        server_streaming=(
            ServerStreamingProvider(
                modality="text",
                capture_method="dflash",
                target_representation="hidden_state",
                layout=ServerCaptureLayout(
                    aux_feature="hidden_states",
                    last_hidden_feature="target_last_hidden_states",
                    passthrough=(
                        ("input_ids", "input_ids", ()),
                        ("loss_mask", "loss_mask", ()),
                    ),
                ),
                build_collator=build_dspark_collator,
            ),
        ),
    )


def create_registration():
    return make_registration(algorithm_spec(), algorithm_providers())


__all__ = ["algorithm_providers", "algorithm_spec", "create_registration"]
