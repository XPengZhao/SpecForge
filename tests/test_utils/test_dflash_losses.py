# coding=utf-8
"""Formula-level tests for DFlash/D-PACE/DSpark loss behavior.

The online wrappers use deterministic draft outputs, anchor sampling and
LM head outputs. They share the production profiling context.
"""

import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from specforge.algorithms.common.dflash_family_model import (
    OnlineDFlashModel,
    OnlineDSparkModel,
)


class _FixedDraft(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, position_ids, noise_embedding, target_hidden, attention_mask):
        bsz, draft_len = noise_embedding.shape[:2]
        return torch.zeros(
            bsz,
            draft_len,
            self.hidden_size,
            dtype=noise_embedding.dtype,
            device=noise_embedding.device,
        )

    def apply_logits_head(self, base_logits, **kwargs):
        del kwargs
        return base_logits

    def predict_confidence(self, hidden_states, prev_token_ids=None):
        del hidden_states, prev_token_ids
        return None


class _FixedDSparkDraft(_FixedDraft):
    def __init__(self, hidden_size: int, confidence_logits: torch.Tensor = None):
        super().__init__(hidden_size)
        if confidence_logits is not None:
            self.register_buffer("confidence_logits", confidence_logits)
        else:
            self.confidence_logits = None

    def apply_logits_head(self, base_logits, prev_token_ids, hidden_states):
        del prev_token_ids, hidden_states
        return base_logits

    def predict_confidence(self, hidden_states, prev_token_ids=None):
        del prev_token_ids
        if self.confidence_logits is None:
            return None
        return self.confidence_logits.to(device=hidden_states.device)


class _FixedHead(nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("fixed_logits", logits)

    def forward(self, hidden_states):
        return self.fixed_logits.to(device=hidden_states.device)


class _DualFixedHead(nn.Module):
    def __init__(self, draft_logits: torch.Tensor, target_logits: torch.Tensor):
        super().__init__()
        self.register_buffer("draft_logits", draft_logits)
        self.register_buffer("target_logits", target_logits)

    def forward(self, hidden_states):
        if hidden_states.ndim == 4:
            return self.target_logits.to(device=hidden_states.device)
        bsz, n_blocks, block_size, vocab_size = self.draft_logits.shape
        return self.draft_logits.reshape(bsz, n_blocks * block_size, vocab_size).to(
            device=hidden_states.device
        )


def _fixed_noise_embed(self, input_ids, anchor_positions, block_keep_mask):
    bsz, n_blocks = anchor_positions.shape
    return torch.zeros(
        bsz,
        n_blocks * self.block_size,
        self.embed_tokens.embedding_dim,
        dtype=torch.double,
        device=input_ids.device,
    )


def _fixed_anchor_sampler(anchors, keep_mask):
    def _sample(self, seq_len, loss_mask, device):
        return anchors.to(device), keep_mask.to(device)

    return _sample


def _make_model(logits, anchors, keep_mask, draft_model=None, lm_head=None, **kwargs):
    bsz, n_blocks, block_size, vocab_size = logits.shape
    model = OnlineDFlashModel(
        draft_model=draft_model or _FixedDraft(hidden_size=4),
        target_lm_head=lm_head
        or _FixedHead(logits.reshape(bsz, n_blocks * block_size, vocab_size)),
        target_embed_tokens=nn.Embedding(vocab_size, 4).double(),
        mask_token_id=0,
        block_size=block_size,
        attention_backend="sdpa",
        num_anchors=n_blocks,
        **kwargs,
    ).double()
    model._sample_anchor_positions = types.MethodType(
        _fixed_anchor_sampler(anchors, keep_mask), model
    )
    model._create_noise_embed = types.MethodType(_fixed_noise_embed, model)
    return model


def _make_dspark_model(
    logits, anchors, keep_mask, draft_model=None, lm_head=None, **kwargs
):
    bsz, n_blocks, block_size, vocab_size = logits.shape
    model = OnlineDSparkModel(
        draft_model=draft_model or _FixedDraft(hidden_size=4),
        target_lm_head=lm_head
        or _FixedHead(logits.reshape(bsz, n_blocks * block_size, vocab_size)),
        target_embed_tokens=nn.Embedding(vocab_size, 4).double(),
        mask_token_id=0,
        block_size=block_size,
        attention_backend="sdpa",
        num_anchors=n_blocks,
        **kwargs,
    ).double()
    model._sample_anchor_positions = types.MethodType(
        _fixed_anchor_sampler(anchors, keep_mask), model
    )
    model._create_noise_embed = types.MethodType(_fixed_noise_embed, model)
    if isinstance(lm_head, _DualFixedHead):
        # These loss-reference fixtures assign arbitrary logits to block slots,
        # including conflicting values for the same target position. Supply
        # them as indexed probabilities; real projection/dedup is tested with
        # a Linear head in test_dspark_target_dedup.py.
        def fixed_probs(self, target_hidden, indices):
            if target_hidden is None:
                return None
            logits = self.lm_head.target_logits
            probs = logits.float().softmax(-1).reshape(-1, logits.size(-1))
            inverse = torch.arange(indices.numel(), device=indices.device).reshape_as(indices)
            return probs, inverse
        model._unique_target_probs = types.MethodType(fixed_probs, model)
    return model


def _sample_tensors():
    torch.manual_seed(123)
    bsz, n_blocks, block_size, vocab_size = 2, 2, 5, 13
    seq_len = 9
    logits = torch.randn(bsz, n_blocks, block_size, vocab_size, dtype=torch.double)
    input_ids = torch.tensor(
        [
            [1, 4, 2, 8, 3, 7, 5, 6, 9],
            [2, 5, 1, 4, 7, 3, 8, 10, 11],
        ],
        dtype=torch.long,
    )
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.double)
    loss_mask[0, 7] = 0.0
    loss_mask[1, 6] = 0.0
    anchors = torch.tensor([[0, 3], [1, 4]], dtype=torch.long)
    keep_mask = torch.tensor([[True, True], [True, False]])
    hidden_states = torch.zeros(bsz, seq_len, 4, dtype=torch.double)
    return logits, input_ids, loss_mask, hidden_states, anchors, keep_mask


def _targets_and_mask(input_ids, loss_mask, anchors, keep_mask, block_size):
    bsz, seq_len = input_ids.shape
    n_blocks = anchors.shape[1]
    offsets = torch.arange(block_size).view(1, 1, -1)
    label_indices = anchors.unsqueeze(-1) + offsets
    safe_indices = label_indices.clamp(max=seq_len - 1)
    targets = torch.gather(
        input_ids.unsqueeze(1).expand(-1, n_blocks, -1),
        2,
        safe_indices,
    )
    binary_mask = keep_mask.unsqueeze(-1).expand(-1, -1, block_size).double()
    binary_mask = binary_mask * (label_indices < seq_len).double()
    binary_mask = binary_mask * (offsets > 0).double()
    gathered_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, n_blocks, -1),
        2,
        safe_indices,
    )
    binary_mask = binary_mask * gathered_loss_mask
    return targets, binary_mask


def _dspark_targets_and_mask(input_ids, loss_mask, anchors, keep_mask, block_size):
    bsz, seq_len = input_ids.shape
    n_blocks = anchors.shape[1]
    offsets = torch.arange(1, block_size + 1).view(1, 1, -1)
    label_indices = anchors.unsqueeze(-1) + offsets
    safe_indices = label_indices.clamp(max=seq_len - 1)
    safe_indices = torch.where(
        keep_mask.unsqueeze(-1),
        safe_indices,
        torch.zeros_like(safe_indices),
    )
    targets = torch.gather(
        input_ids.unsqueeze(1).expand(-1, n_blocks, -1),
        2,
        safe_indices,
    )
    gathered_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, n_blocks, -1),
        2,
        safe_indices,
    )
    eval_mask = (label_indices < seq_len) & (gathered_loss_mask > 0.5)
    eval_mask = eval_mask & keep_mask.unsqueeze(-1)
    eval_mask = eval_mask.to(torch.int32).cumprod(dim=-1).bool()
    return targets, eval_mask


def _neg_log_q(logits, targets):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)


def _naive_dpace_weight(prob, binary_mask, alpha, loss_type):
    smooth = (1.0 - alpha) * prob + alpha
    smooth = torch.where(binary_mask > 0, smooth, torch.ones_like(smooth))
    prefix = torch.cumprod(smooth, dim=-1)
    if loss_type == "dpace-cumulative-confidence-only":
        return prefix
    suffix = torch.flip(
        torch.cumsum(torch.flip(prefix * binary_mask, dims=[-1]), dim=-1),
        dims=[-1],
    )
    if loss_type == "dpace":
        return suffix
    if loss_type == "dpace-continuation-value-only":
        return suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)
    raise ValueError(loss_type)


def _naive_dflash_loss(neg_log_q, binary_mask, gamma):
    weight = binary_mask
    if gamma is not None and gamma > 0:
        block_size = neg_log_q.shape[-1]
        positions = torch.arange(block_size, dtype=neg_log_q.dtype).view(1, 1, -1)
        decay = torch.exp(-(positions - 1).clamp(min=0) / gamma)
        weight = weight * decay
    return (neg_log_q * weight).sum() / (weight.sum() + 1e-6)


class TestDFlashLosses(unittest.TestCase):
    def setUp(self):
        (
            self.logits,
            self.input_ids,
            self.loss_mask,
            self.hidden_states,
            self.anchors,
            self.keep_mask,
        ) = _sample_tensors()
        self.targets, self.binary_mask = _targets_and_mask(
            self.input_ids,
            self.loss_mask,
            self.anchors,
            self.keep_mask,
            self.logits.shape[2],
        )
        self.neg_log_q = _neg_log_q(self.logits, self.targets)
        self.q = torch.exp(-self.neg_log_q)

    def _forward_loss(self, **kwargs):
        model = _make_model(self.logits, self.anchors, self.keep_mask, **kwargs)
        loss, accuracy, _metrics = model(
            input_ids=self.input_ids,
            hidden_states=self.hidden_states,
            loss_mask=self.loss_mask,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(accuracy))
        return loss

    def test_logging_window_uses_all_tokens_and_excludes_anchor(self):
        from specforge.training.metric_window import MetricWindow
        from specforge.training.strategies.base import DFlashTrainStrategy
        from specforge.training.tracking import (
            dspark_tensorboard_metrics, training_metric_names,
        )
        from types import SimpleNamespace

        model = _make_model(self.logits, self.anchors, self.keep_mask,
                            loss_decay_gamma=7.0)
        strategy = DFlashTrainStrategy(model)
        window = MetricWindow()
        correct = self.logits.argmax(-1) == self.targets
        expected_num = expected_den = 0
        for mask in (self.loss_mask, self.loss_mask * 0):
            batch = SimpleNamespace(tensors=dict(
                input_ids=self.input_ids, hidden_states=self.hidden_states,
                loss_mask=mask))
            out = strategy.forward_loss(batch)
            window.update(out.metrics["log_window"])
            _, valid = _targets_and_mask(self.input_ids, mask, self.anchors,
                                        self.keep_mask, self.logits.shape[2])
            expected_num += (correct * valid).sum().item()
            expected_den += valid.sum().item()
        summary = window.summary()
        self.assertAlmostEqual(summary["acc"], expected_num / expected_den)
        self.assertEqual(summary["accuracy_denom"], expected_den)
        self.assertEqual(summary["log_micro_batches"], 2)
        expected_ce = _naive_dflash_loss(self.neg_log_q, self.binary_mask, gamma=7.)
        self.assertAlmostEqual(summary["ce_loss"], expected_ce.item(), places=5)
        tags = dspark_tensorboard_metrics(training_metric_names(summary))
        for slot in range(1, self.logits.shape[2]):
            valid = self.binary_mask[..., slot]
            expected = (correct[..., slot] * valid).sum() / valid.sum().clamp_min(1)
            self.assertAlmostEqual(tags[f"train/top1_acc@{slot-1}"], expected.item())
        self.assertNotIn("train/top1_acc@4", tags)
        model.eval()
        _, _, metrics = model(input_ids=self.input_ids,
                              hidden_states=self.hidden_states, loss_mask=self.loss_mask)
        self.assertIn("accuracy_denom", metrics)
        self.assertNotIn("log_window", metrics)

    def test_dflash_default_matches_existing_weighted_mean(self):
        got = self._forward_loss()
        want = _naive_dflash_loss(self.neg_log_q, self.binary_mask, gamma=None)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_dflash_decay_gamma_is_preserved(self):
        gamma = 7.0
        got = self._forward_loss(loss_type="dflash", loss_decay_gamma=gamma)
        want = _naive_dflash_loss(self.neg_log_q, self.binary_mask, gamma=gamma)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-8)

    def test_dpace_full_matches_naive_reference(self):
        alpha = 0.5
        got = self._forward_loss(loss_type="dpace", dpace_alpha=alpha)
        weight = _naive_dpace_weight(self.q, self.binary_mask, alpha, "dpace")
        want = (self.neg_log_q * weight * self.binary_mask).sum() / float(
            self.input_ids.shape[0]
        )
        torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_cumulative_confidence_ablation_matches_naive_reference(self):
        alpha = 0.5
        got = self._forward_loss(
            loss_type="dpace-cumulative-confidence-only", dpace_alpha=alpha
        )
        weight = _naive_dpace_weight(
            self.q,
            self.binary_mask,
            alpha,
            "dpace-cumulative-confidence-only",
        )
        want = (self.neg_log_q * weight * self.binary_mask).sum() / float(
            self.input_ids.shape[0]
        )
        torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_continuation_value_ablation_matches_naive_reference(self):
        alpha = 0.5
        got = self._forward_loss(
            loss_type="dpace-continuation-value-only", dpace_alpha=alpha
        )
        weight = _naive_dpace_weight(
            self.q,
            self.binary_mask,
            alpha,
            "dpace-continuation-value-only",
        )
        want = (self.neg_log_q * weight * self.binary_mask).sum() / float(
            self.input_ids.shape[0]
        )
        torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_dpace_loss_reduces_by_batch_size(self):
        alpha = 0.5
        got = self._forward_loss(loss_type="dpace", dpace_alpha=alpha)
        weight = _naive_dpace_weight(self.q, self.binary_mask, alpha, "dpace")
        weighted_sum = (self.neg_log_q * weight * self.binary_mask).sum()
        token_count_loss = weighted_sum / ((weight * self.binary_mask).sum() + 1e-6)
        batch_loss = weighted_sum / float(self.input_ids.shape[0])
        torch.testing.assert_close(got, batch_loss, rtol=0, atol=1e-10)
        self.assertFalse(torch.allclose(got, token_count_loss))

    def test_alpha_changes_dpace_loss(self):
        low_alpha = self._forward_loss(loss_type="dpace", dpace_alpha=0.1)
        high_alpha = self._forward_loss(loss_type="dpace", dpace_alpha=0.9)
        self.assertNotAlmostEqual(low_alpha.item(), high_alpha.item(), places=8)

    def test_invalid_loss_type_rejected(self):
        with self.assertRaisesRegex(ValueError, "loss_type"):
            _make_model(
                self.logits,
                self.anchors,
                self.keep_mask,
                loss_type="topk_mask",
            )

    def test_invalid_dpace_alpha_rejected(self):
        with self.assertRaisesRegex(ValueError, "dpace_alpha"):
            _make_model(
                self.logits,
                self.anchors,
                self.keep_mask,
                loss_type="dpace",
                dpace_alpha=1.5,
            )

    def test_dspark_ce_only_uses_next_token_labels_and_contiguous_mask(self):
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            dspark_ce_loss_alpha=1.0,
            dspark_l1_loss_alpha=0.0,
            dspark_confidence_head_alpha=0.0,
        )
        loss, accuracy, _metrics = model(
            input_ids=self.input_ids,
            hidden_states=self.hidden_states,
            loss_mask=self.loss_mask,
        )
        self.assertTrue(torch.isfinite(accuracy))
        targets, eval_mask = _dspark_targets_and_mask(
            self.input_ids,
            self.loss_mask,
            self.anchors,
            self.keep_mask,
            self.logits.shape[2],
        )
        neg_log_q = _neg_log_q(self.logits, targets)
        weights = eval_mask.double()
        want = (neg_log_q * weights).sum() / (weights.sum() + 1e-6)
        torch.testing.assert_close(loss, want, rtol=0, atol=1e-6)

    def test_dspark_eval_anchor_sampling_is_deterministic(self):
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            dspark_ce_loss_alpha=1.0,
            dspark_l1_loss_alpha=0.0,
            dspark_confidence_head_alpha=0.0,
        )
        sampler = OnlineDSparkModel._sample_anchor_positions.__get__(model)
        model.num_anchors = 4
        model.eval()
        loss_mask = torch.ones(1, 8)
        first = sampler(8, loss_mask, loss_mask.device)
        second = sampler(8, loss_mask, loss_mask.device)
        torch.testing.assert_close(first[0], second[0])
        torch.testing.assert_close(first[1], second[1])
        torch.testing.assert_close(first[0], torch.tensor([[0, 2, 4, 6]]))
        self.assertTrue(first[1].all())

        model.num_anchors = 4
        short_mask = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.float32)
        anchors, keep = sampler(5, short_mask, short_mask.device)
        torch.testing.assert_close(anchors, torch.tensor([[1, 2, 0, 0]]))
        torch.testing.assert_close(keep, torch.tensor([[True, True, False, False]]))

    def test_dspark_ce_only_skips_target_distribution(self):
        target_logits = torch.randn_like(self.logits)
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            lm_head=_DualFixedHead(self.logits, target_logits).double(),
            dspark_ce_loss_alpha=1.0,
            dspark_l1_loss_alpha=0.0,
            dspark_confidence_head_alpha=0.0,
        )

        with patch.object(torch, "softmax", side_effect=AssertionError("unexpected")):
            loss, _accuracy, _metrics = model(
                input_ids=self.input_ids,
                hidden_states=self.hidden_states,
                loss_mask=self.loss_mask,
                target_last_hidden_states=torch.zeros_like(self.hidden_states),
            )

        self.assertTrue(torch.isfinite(loss))

    def test_dspark_eval_reports_l1_when_training_weight_is_zero(self):
        target_logits = torch.randn_like(self.logits)
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            lm_head=_DualFixedHead(self.logits, target_logits).double(),
            dspark_ce_loss_alpha=1.0,
            dspark_l1_loss_alpha=0.0,
            dspark_confidence_head_alpha=0.0,
        )
        model.eval()
        _loss, _accuracy, metrics = model(
            input_ids=self.input_ids,
            hidden_states=self.hidden_states,
            loss_mask=self.loss_mask,
            target_last_hidden_states=torch.zeros_like(self.hidden_states),
        )
        self.assertGreater(metrics["eval_metric_denoms"]["l1_loss"].item(), 0)
        self.assertGreater(metrics["eval_metric_sums"]["l1_loss"].item(), 0)

    def test_dspark_l1_and_confidence_match_reference(self):
        torch.manual_seed(321)
        target_logits = torch.randn_like(self.logits)
        confidence_logits = torch.randn(
            self.logits.shape[:3],
            dtype=torch.double,
        )
        draft = _FixedDSparkDraft(
            hidden_size=4,
            confidence_logits=confidence_logits,
        ).double()
        head = _DualFixedHead(self.logits, target_logits).double()
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            draft_model=draft,
            lm_head=head,
            dspark_ce_loss_alpha=0.1,
            dspark_l1_loss_alpha=0.9,
            dspark_confidence_head_alpha=1.0,
        )
        loss, _accuracy, metrics = model(
            input_ids=self.input_ids,
            hidden_states=self.hidden_states,
            loss_mask=self.loss_mask,
            target_last_hidden_states=torch.zeros_like(self.hidden_states),
        )
        targets, eval_mask = _dspark_targets_and_mask(
            self.input_ids,
            self.loss_mask,
            self.anchors,
            self.keep_mask,
            self.logits.shape[2],
        )
        weights = eval_mask.double()
        ce = (_neg_log_q(self.logits, targets) * weights).sum() / (weights.sum() + 1e-6)
        draft_probs = torch.softmax(self.logits.float(), dim=-1)
        target_probs = torch.softmax(target_logits.float(), dim=-1)
        l1_dist = (draft_probs - target_probs).abs().sum(dim=-1).double()
        l1 = (l1_dist * weights).sum() / (weights.sum() + 1e-6)
        accept_rate = (1.0 - 0.5 * l1_dist).clamp(0.0, 1.0)
        conf = F.binary_cross_entropy_with_logits(
            confidence_logits.float(),
            accept_rate.float(),
            reduction="none",
        ).double()
        conf = (conf * weights).sum() / (weights.sum() + 1e-6)
        want = 0.1 * ce + 0.9 * l1 + conf
        torch.testing.assert_close(loss, want, rtol=0, atol=1e-6)
        stats = metrics["log_window"]
        means = {name: value / stats["denoms"][name].clamp_min(1e-6)
                 for name, value in stats["sums"].items()}
        torch.testing.assert_close(means["ce_loss"], ce, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            means["l1_loss"], l1, rtol=0, atol=1e-6, check_dtype=False
        )
        torch.testing.assert_close(
            means["confidence_loss"],
            conf,
            rtol=0,
            atol=1e-6,
            check_dtype=False,
        )

    def test_dspark_unbind_matches_independent_slices(self):
        def slices(tensor, dim):
            self.assertEqual(dim, 2)
            return tuple(tensor[:, :, i, :] for i in range(tensor.size(dim)))

        shape = (2, 3, 7)
        ids = torch.randint(13, shape)
        probs = torch.randn(8, 13).softmax(-1)
        inverse = torch.randint(8, shape)
        valid = torch.arange(7) < torch.tensor([[7, 1, 0], [0, 3, 5]])[..., None]
        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.randn(*shape, 13, dtype=dtype, requires_grad=True)
            confidence = torch.randn(*shape, requires_grad=True)
            for recompute in (False, True):
                model = _make_dspark_model(
                    logits, self.anchors, self.keep_mask, recompute_loss=recompute,
                    dspark_confidence_head_alpha=1.0, loss_decay_gamma=4.0,
                )

                def compute():
                    loss, stats = model._compute_dspark_loss(
                        draft_logits=logits, target_ids=ids, eval_mask=valid,
                        confidence_pred=confidence, unique_target_probs=(probs, inverse),
                    )
                    return loss, stats, torch.autograd.grad(loss, (logits, confidence))

                with self.subTest(dtype=dtype, recompute=recompute):
                    with patch.object(torch.Tensor, "unbind", slices):
                        reference = compute()
                    torch.testing.assert_close(compute(), reference, rtol=0, atol=0)

    def test_dspark_requires_target_logits_for_l1_or_confidence(self):
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            dspark_ce_loss_alpha=0.1,
            dspark_l1_loss_alpha=0.9,
            dspark_confidence_head_alpha=0.0,
        )
        with self.assertRaisesRegex(ValueError, "target_last_hidden_states"):
            model(
                input_ids=self.input_ids,
                hidden_states=self.hidden_states,
                loss_mask=self.loss_mask,
            )

    def _lk_reference(self, lk_loss_type, kl_scale=1.0, kl_decay=1.0):
        """Brute-force LK loss over the fixed-logits fixture."""
        target_logits = self.lk_target_logits
        draft_probs = self.logits.float().softmax(dim=-1)
        target_probs = target_logits.float().softmax(dim=-1)
        acceptance = torch.minimum(target_probs, draft_probs).sum(dim=-1)
        if lk_loss_type == "alpha":
            lk = -torch.log(acceptance.clamp_min(1e-8))
        else:
            kl = F.kl_div(
                self.logits.float().log_softmax(dim=-1),
                target_probs,
                reduction="none",
            ).sum(dim=-1)
            kl_weight = kl_scale * torch.exp(-kl_decay * acceptance.detach())
            lk = kl_weight * kl + (1.0 - kl_weight) * (1.0 - acceptance)
        _targets, eval_mask = _dspark_targets_and_mask(
            self.input_ids,
            self.loss_mask,
            self.anchors,
            self.keep_mask,
            self.logits.shape[2],
        )
        mask = eval_mask.to(torch.float32)
        return (lk * mask).sum() / mask.sum()

    def _run_lk(self, lk_loss_type, kl_scale=1.0, kl_decay=1.0):
        target_logits = torch.randn_like(self.logits)
        self.lk_target_logits = target_logits
        model = _make_dspark_model(
            self.logits,
            self.anchors,
            self.keep_mask,
            lm_head=_DualFixedHead(self.logits, target_logits).double(),
            dspark_loss_mode="lk",
            dspark_lk_loss_type=lk_loss_type,
            dspark_lk_kl_scale=kl_scale,
            dspark_lk_kl_decay=kl_decay,
            dspark_ce_loss_alpha=0.0,
            dspark_l1_loss_alpha=0.0,
            dspark_confidence_head_alpha=0.0,
        )
        loss, _accuracy, metrics = model(
            input_ids=self.input_ids,
            hidden_states=self.hidden_states,
            loss_mask=self.loss_mask,
            target_last_hidden_states=torch.zeros_like(self.hidden_states),
        )
        return loss, metrics

    def test_dspark_lk_alpha_matches_reference(self):
        loss, metrics = self._run_lk("alpha")
        torch.testing.assert_close(
            loss.detach(), self._lk_reference("alpha"), rtol=1e-5, atol=1e-6,
            check_dtype=False,
        )
        stats = metrics["log_window"]
        self.assertIn("lk_loss", stats["sums"])
        self.assertGreater(stats["sums"]["lk_loss"].item(), 0.0)

    def test_dspark_lk_lambda_matches_reference(self):
        loss, _metrics = self._run_lk("lambda", kl_scale=0.7, kl_decay=2.5)
        torch.testing.assert_close(
            loss.detach(),
            self._lk_reference("lambda", kl_scale=0.7, kl_decay=2.5),
            rtol=1e-5,
            atol=1e-6,
            check_dtype=False,
        )

    def test_dspark_lk_mode_requires_loss_type(self):
        with self.assertRaisesRegex(ValueError, "dspark_lk_loss_type"):
            _make_dspark_model(
                self.logits,
                self.anchors,
                self.keep_mask,
                dspark_loss_mode="lk",
            )
        with self.assertRaisesRegex(ValueError, "dspark_loss_mode='lk'"):
            _make_dspark_model(
                self.logits,
                self.anchors,
                self.keep_mask,
                dspark_lk_loss_type="alpha",
            )


if __name__ == "__main__":
    unittest.main()
