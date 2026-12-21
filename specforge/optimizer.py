import logging

import torch
import torch.distributed as dist

from specforge.training.profiling import region
from specforge.lr_scheduler import CosineAnnealingWarmupLR
from specforge.utils import print_on_rank0

logger = logging.getLogger(__name__)


class BF16Optimizer:
    """AdamW over FP32 master copies of the trainable params, with grad
    clipping and cosine warmup scheduling. Optionally use Muon for DFlash/DSpark
    backbone matrices while retaining AdamW for norms and auxiliary heads."""

    def __init__(
        self,
        model,
        lr,
        weight_decay=0.0,
        max_grad_norm=0.5,
        total_steps=800_000,
        warmup_ratio=0.015,
        backbone_muon=False,
        engram_table_5x_lr=False,
    ):
        # defaults copied from EAGLE traineagle3 ds_config.json
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.max_grad_norm = max_grad_norm
        self.fp32_params = [
            p.detach().clone().to(torch.float32) for p in self.model_params
        ]
        for mp in self.fp32_params:
            mp.requires_grad = True
        adam_masters = self.fp32_params
        self.muon = None
        if backbone_muon:
            from specforge.modeling.draft.dflash import DFlashDraftModel

            draft = next(
                (m for m in model.modules() if isinstance(m, DFlashDraftModel)), None
            )
            if draft is None:
                raise ValueError(
                    "dspark_backbone_muon requires a Qwen DFlash/DSpark backbone"
                )
            # Also accept the per-layer projection variant when this base
            # feature is merged into an ablation branch.
            projection = getattr(draft, "context_projections", None)
            if projection is None:
                projection = draft.fc
            # Match the baseline Muon grouping, including every independent W_l.
            # Norms and all Markov/confidence parameters remain on AdamW.
            matrices = {
                id(module.weight)
                for root in (projection, draft.layers)
                for module in root.modules()
                if isinstance(module, torch.nn.Linear)
            }
            adam_masters, muon_masters = [], []
            for parameter, master in zip(self.model_params, self.fp32_params):
                if id(parameter) in matrices:
                    muon_masters.append(master)
                else:
                    adam_masters.append(master)
            if not muon_masters:
                raise ValueError("Muon requires trainable backbone matrices")
            self.muon = torch.optim.Muon(
                muon_masters,
                lr=lr,
                weight_decay=weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )
        groups = adam_masters
        if engram_table_5x_lr:
            from specforge.modeling.draft.markov_engram import EngramMemory

            table_ids = {
                id(p) for module in model.modules() if isinstance(module, EngramMemory)
                for p in module.tables.parameters() if p.requires_grad
            }
            if not table_ids:
                raise ValueError("training.dspark_engram_table_5x_lr requires trainable Engram tables")
            adam_ids = {id(p) for p in adam_masters}
            regular, tables = [], []
            for parameter, master in zip(self.model_params, self.fp32_params):
                if id(parameter) in table_ids:
                    tables.append(master)
                elif id(master) in adam_ids:
                    regular.append(master)
            groups = [
                {"params": regular},
                {"params": tables, "lr": 5 * lr, "weight_decay": 0.0},
            ]
        self.optimizer = torch.optim.AdamW(
            groups, lr=lr, weight_decay=weight_decay
        )
        self.last_grad_norm = None
        self._grad_norm_process_group = None
        self._reduce_grad_norm_across_ranks = True
        self._replicated_parameter_ids = set()
        self.scheduler = CosineAnnealingWarmupLR(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=int(warmup_ratio * total_steps),
        )

    def configure_grad_norm_reduction(
        self,
        *,
        process_group=None,
        enabled: bool = True,
        replicated_parameters=(),
    ) -> None:
        """Configure the group that owns disjoint gradient shards.

        Replicated parameters contribute only once to the global norm even
        though every rank owns an identical gradient.
        """
        self._grad_norm_process_group = process_group
        self._reduce_grad_norm_across_ranks = enabled
        self._replicated_parameter_ids = {
            id(parameter) for parameter in replicated_parameters
        }

    def _clip_grad_norm(self):
        """Clip all FSDP shards with one global L2-norm coefficient."""
        parameter_grads = [
            (parameter, master.grad)
            for parameter, master in zip(self.model_params, self.fp32_params)
            if master.grad is not None
        ]
        grads = [gradient for _, gradient in parameter_grads]
        if parameter_grads:
            world_size = 1
            if (
                self._reduce_grad_norm_across_ranks
                and dist.is_available()
                and dist.is_initialized()
            ):
                world_size = dist.get_world_size(self._grad_norm_process_group)
            contributions = []
            for parameter, gradient in parameter_grads:
                contribution = gradient.square().sum()
                if id(parameter) in self._replicated_parameter_ids:
                    contribution = contribution / world_size
                contributions.append(contribution)
            total_norm_sq = torch.stack(contributions).sum()
        else:
            device = self.fp32_params[0].device if self.fp32_params else "cpu"
            total_norm_sq = torch.zeros((), dtype=torch.float32, device=device)

        if (
            self._reduce_grad_norm_across_ranks
            and dist.is_available()
            and dist.is_initialized()
        ):
            dist.all_reduce(
                total_norm_sq,
                op=dist.ReduceOp.SUM,
                group=self._grad_norm_process_group,
            )

        total_norm = total_norm_sq.sqrt()
        clip_coef = torch.clamp(self.max_grad_norm / (total_norm + 1e-6), max=1.0)
        for grad in grads:
            grad.mul_(clip_coef)
        return total_norm

    def step(self):
        with torch.no_grad():
            for p, mp in zip(self.model_params, self.fp32_params):
                mp.grad = (
                    p.grad.detach().to(torch.float32) if p.grad is not None else None
                )
        with region("grad_clip"):
            grad_norm = self._clip_grad_norm()
        self.last_grad_norm = grad_norm.detach()
        if self.muon is not None:
            self.muon.param_groups[0]["lr"] = self.get_learning_rate()
            with region("muon"):
                self.muon.step()
            self.muon.zero_grad()
        with region("adamw"):
            self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        with torch.no_grad():
            for p, mp in zip(self.model_params, self.fp32_params):
                p.data.copy_(mp.data.to(p.dtype))
                p.grad = None
        return self.last_grad_norm

    def load_state_dict(self, state_dict):
        """Restore optimizer/scheduler state and, when present, the rank-local
        fp32 master params; without them the masters are re-cloned from the
        bf16 weights and the resume is not numerically faithful."""
        saved_max_grad_norm = state_dict.get("max_grad_norm")
        if saved_max_grad_norm is not None and float(saved_max_grad_norm) != float(
            self.max_grad_norm
        ):
            raise ValueError(
                "checkpoint optimizer used max_grad_norm="
                f"{saved_max_grad_norm} but this run has "
                f"max_grad_norm={self.max_grad_norm}"
            )
        if ("muon_state_dict" in state_dict) != (self.muon is not None):
            raise ValueError("Checkpoint and current optimizer disagree on backbone Muon")
        if self.muon is not None:
            self.muon.load_state_dict(state_dict["muon_state_dict"])
        self.optimizer.load_state_dict(state_dict["optimizer_state_dict"])
        print_on_rank0("Successfully loaded optimizer state_dict.")
        self.scheduler.load_state_dict(state_dict["scheduler_state_dict"])
        print_on_rank0("Successfully loaded scheduler state_dict.")
        saved_fp32 = state_dict.get("fp32_params")
        if saved_fp32 is not None:
            if len(saved_fp32) != len(self.fp32_params):
                raise ValueError(
                    f"checkpoint carries {len(saved_fp32)} fp32 master params "
                    f"but this rank has {len(self.fp32_params)}"
                )
            with torch.no_grad():
                for i, (saved, mp) in enumerate(zip(saved_fp32, self.fp32_params)):
                    if saved.shape != mp.shape:
                        raise ValueError(
                            f"fp32 master param {i} shape mismatch: checkpoint "
                            f"{tuple(saved.shape)} vs current {tuple(mp.shape)}"
                        )
                    mp.data.copy_(saved.to(mp.device, mp.dtype))
        else:
            logger.warning(
                "checkpoint has no fp32_params; re-cloning master params from "
                "model weights — resume will not be numerically faithful"
            )
            with torch.no_grad():
                for p, mp in zip(self.model_params, self.fp32_params):
                    mp.data.copy_(p.detach().to(torch.float32))

    def state_dict(self):
        return {
            **({"muon_state_dict": self.muon.state_dict()} if self.muon is not None else {}),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "max_grad_norm": self.max_grad_norm,
            # Rank-local FP32 masters preserve updates beyond storage precision.
            "fp32_params": [t.detach().cpu() for t in self.fp32_params],
        }

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    def rebase_learning_rate(self, peak_lr: float) -> None:
        """Rescale a restored LR schedule to a new peak without resetting it."""
        old_peaks = list(self.scheduler.base_lrs)
        if not old_peaks or len(old_peaks) != len(self.optimizer.param_groups):
            raise RuntimeError("cannot rebase scheduler with incompatible LR groups")

        ratio = float(peak_lr) / float(old_peaks[0])
        new_peaks = [old * ratio for old in old_peaks]
        for group, new_peak in zip(self.optimizer.param_groups, new_peaks):
            group["lr"] = float(group["lr"]) * ratio
            group["initial_lr"] = new_peak

        self.scheduler.base_lrs = list(new_peaks)
        if getattr(self.scheduler, "_last_lr", None) is not None:
            self.scheduler._last_lr = [
                float(lr) * ratio
                for lr in self.scheduler._last_lr
            ]

        after = self.scheduler.after_scheduler
        after.base_lrs = list(new_peaks)
        if getattr(after, "_last_lr", None) is not None:
            after._last_lr = [
                float(lr) * ratio
                for lr in after._last_lr
            ]
        if hasattr(after, "eta_min"):
            # SpecForge currently uses one scalar eta_min for every group.
            after.eta_min = float(after.eta_min) * ratio

        print_on_rank0(
            f"Rebased restored LR schedule from peak {old_peaks[0]:.8g} "
            f"to {float(peak_lr):.8g}; current lr={self.get_learning_rate():.8g}."
        )
