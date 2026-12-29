import csv
import json
import random
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts import diagnose_dspark_counterfactual as cf


def test_match_requires_distinct_first_shared_second_and_no_stop():
    rng = random.Random(42)
    assert cf.choose_pair([2, 2, 3, 4, 5], [8, 8, 1, 1, 8], {1, 5}, rng) is None
    assert cf.choose_pair([2, 3, 4], [7, 8, 7], set(), rng) == (0, 2)


def test_tight_bound_and_exceedance():
    p = torch.tensor([[0.9, 0.1], [0.1, 0.9]]).log()
    q = torch.zeros_like(p)
    result = cf.metrics(p, q, p)
    assert result["tv"] == pytest.approx(0.8)
    assert result["dspark"] == pytest.approx(result["bound"])
    assert result["engram"] == pytest.approx(1)
    assert result["exceeds_bound"]
    with pytest.raises(ValueError, match="First-order"):
        cf.metrics(p, p, q)


def test_coverage_and_bins(tmp_path):
    pairs = [
        dict(
            question_id=1,
            **cf.metrics(
                torch.tensor([[0.0, -torch.inf], [-torch.inf, 0.0]]),
                torch.zeros(2, 2),
                torch.zeros(2, 2),
            ),
        )
    ]
    cf.report(tmp_path, pairs, 4, 5)
    assert cf.read_json(tmp_path / "summary.json")["coverage"] == 0.25
    bins = list(csv.DictReader((tmp_path / "tv_bins.csv").open()))
    assert bins[-1]["pairs"] == "1" and bins[0]["tv"] == ""
    assert cf.averages([])["tv"] is None


def tiny_target():
    config = Qwen3Config(
        vocab_size=23,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        eos_token_id=22,
        bos_token_id=1,
    )
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).eval()


@torch.no_grad()
def test_packed_siblings_match_full_teacher_forcing():
    target = tiny_target()
    ids = torch.tensor([[1, 2, 3]])
    cache, hidden, first = cf.prefill(target, ids, [1, 2])
    second = cf.branch_logits(target, cache, 3, torch.tensor([4, 5, 6]))
    third = cf.branch_logits(
        target, cache, 3, torch.tensor([9, 9]), torch.tensor([2, 0])
    )
    expected = target(torch.tensor([[1, 2, 3, 6, 9], [1, 2, 3, 4, 9]])).logits
    assert set(hidden) == {1, 2}
    torch.testing.assert_close(first, expected[0, 2])
    torch.testing.assert_close(second[[2, 0]], expected[:, 3])
    torch.testing.assert_close(third, expected[:, 4])


def tiny_draft(head):
    from specforge.modeling.draft.dspark import DSparkDraftModel

    data = cf.read_json(
        Path(__file__).resolve().parents[2]
        / "configs/qwen3-4b-dspark-markov-engram.json"
    )
    data.update(
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        vocab_size=23,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        num_target_layers=3,
        bos_token_id=1,
        eos_token_id=22,
    )
    opts = data["dflash_config"]
    opts.update(
        markov_head_type=head, markov_rank=4, mask_token_id=22, target_layer_ids=[1, 2]
    )
    if head == "vanilla":
        del opts["engram"]
    else:
        opts["engram"].update(
            bucket_counts=[
                31,
                37,
                41,
                43,
                47,
                53,
                59,
                61,
                67,
                71,
                73,
                79,
                83,
                89,
                97,
                101,
            ],
            head_dim=2,
        )
    cfg = Qwen3Config.from_dict(data)
    cfg._attn_implementation = "sdpa"
    model = DSparkDraftModel(cfg).eval()
    if head == "engram":
        torch.nn.init.normal_(model.markov_head.memory.value.weight)
    return model


@pytest.mark.parametrize("head", ["vanilla", "engram"])
@torch.no_grad()
def test_shared_backbone_matches_independent_predictions(head):
    from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel
    from scripts.diagnose_dspark_prefixes import predict

    target = tiny_target()
    draft = tiny_draft(head)
    wrapper = OnlineDSparkModel(
        draft,
        target.lm_head,
        target.get_input_embeddings(),
        22,
        block_size=7,
        attention_backend="sdpa",
    ).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    _, hidden, _ = cf.prefill(target, ids, [1, 2])
    paths = torch.tensor([[5, 6], [7, 6]])
    actual = cf.draft_logits(wrapper, ids, hidden, paths)
    for i, path in enumerate(paths):
        full = torch.cat([ids, path[None]], dim=1)
        _, context, _ = cf.prefill(target, full, [1, 2])
        _, expected, _, _ = predict(
            wrapper, full, torch.cat(list(context.values()), -1), torch.tensor([[3]])
        )
        torch.testing.assert_close(actual[i], expected[0, 2])
    assert torch.equal(actual[0], actual[1]) == (head == "vanilla")


def test_offline_export_to_report(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(11)
    vocab = {str(i): i for i in range(23)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        eos_token="22",
        chat_template="{{ messages[0]['content'] }}",
    )
    tokenizer.save_pretrained(tmp_path / "target")
    tiny_target().save_pretrained(tmp_path / "target")
    for head in ("vanilla", "engram"):
        tiny_draft(head).save_pretrained(tmp_path / head)
    (tmp_path / "config.json").write_text(
        json.dumps(dict(history_mode="generated", chat_template_kwargs={}))
    )
    for turn in (1, 2):
        row = dict(question_id=1, turn=turn, turns=["2", "3"], content="4")
        (tmp_path / f"turn{turn}.responses.jsonl").write_text(json.dumps(row) + "\n")
    args = cf.parse_args(
        [
            "--target",
            str(tmp_path / "target"),
            "--baseline",
            str(tmp_path / "vanilla"),
            "--engram",
            str(tmp_path / "engram"),
            "--eval-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
            "--contexts",
            "2",
            "--device",
            "cpu",
        ]
    )
    cf.run(args)
    summary = cf.read_json(args.output / "summary.json")
    assert summary["valid_pairs"] == 2
    pairs = [
        json.loads(line)
        for line in (args.output / "pairs.jsonl").read_text().splitlines()
    ]
    assert {p["turn"] for p in pairs} == {1, 2}
    assert all(p["dspark"] <= p["bound"] + 1e-9 for p in pairs)


def test_no_match_and_balanced_contexts(tmp_path):
    rows = [(dict(question_id=i), [1], [2, 3, 4, 5]) for i in range(3)]
    selected = cf.select_contexts(rows, 6, 3, random.Random(42))
    assert {m["question_id"] for m, _ in selected[:3]} == {0, 1, 2}
    assert len({(m["question_id"], len(p)) for m, p in selected}) == 6
    with pytest.raises(ValueError, match="eligible prefixes"):
        cf.select_contexts(rows, 7, 3, random.Random(42))
    cf.report(tmp_path, [], 6, 5)
    summary = cf.read_json(tmp_path / "summary.json")
    assert summary["coverage"] == 0 and summary["means"]["gain"] is None
