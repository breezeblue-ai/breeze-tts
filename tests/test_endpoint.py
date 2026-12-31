from types import SimpleNamespace

import pytest
import torch

from breeze_infer.endpoint import HEADS, Endpoint, silence_table


def make_endpoint(text="甲乙。", table=(0.54, 0.55), batch=1):
    def tokenizer(*args, **kwargs):
        return {"input_ids": [1, 2, 3], "offset_mapping": [(0, 1), (1, 2), (2, 3)]}

    model = SimpleNamespace(
        config=SimpleNamespace(codec_config=SimpleNamespace(codebook_size=2)),
        backbone_eos_token_id=4,
        backbone_model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=torch.nn.Identity()) for _ in range(10)]
        ),
    )
    inputs = {"input_ids": torch.tensor([[8, 1, 2, 3]]).expand(batch, -1)}
    return Endpoint(model, tokenizer, inputs, text, table)


def steps(endpoint, pointers, codes, scores):
    layers = endpoint.model.backbone_model.layers
    history = torch.tensor(codes).reshape(1, -1, 1)
    with endpoint.track() as processors:
        assert processors(torch.tensor([[8, 1, 2, 3]]), scores) is scores
        for n, pos in enumerate(pointers, 1):
            weights = torch.zeros(1, 16, 1, 4)
            weights[..., pos + 1] = 1
            for layer in {layer for layer, _ in HEADS}:
                attention = layers[layer].self_attn
                attention((None, weights))
                attention((None, weights.flip(-1)))  # CFG negative branch
            yield processors(history[:, :n], scores)


def test_delay_then_filter_then_confirm():
    ep = make_endpoint()
    scores = torch.tensor([[5.0, 2.0, 3.0, 4.0, -1.0]])
    out = list(steps(ep, [1, 2, 2, 2, 2, 2], [0, 0, 0, 0, 1, 1], scores))
    # Punctuation after frame 2 leaves draws 3 and 4 unchanged.
    assert all(v is scores for v in out[:3])
    for v in out[3:5]:
        assert v.tolist() == [[-torch.inf, 2.0, -torch.inf, -torch.inf, -1.0]]
    assert torch.isfinite(out[-1]).nonzero().tolist() == [[0, 4]]
    assert ep.forced == 6


@pytest.mark.parametrize(
    "text,positions,codes,filtered",
    [
        ("甲乙。", [0, 2, 2, 2, 2, 2], [1] * 6, False),
        ("甲乙，", [1, 2, 2, 2, 2, 2], [1] * 6, False),
        ("甲乙。", [1, 2, 1, 2, 2, 2], [1] * 6, True),
        ("甲乙。", [1, 2, 2, 2, 2, 2], [1, 1, 1, 1, 0, 1], True),
        ("甲乙。", [1, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 0], True),
    ],
)
def test_no_early_stop(text, positions, codes, filtered):
    ep = make_endpoint(text)
    scores = torch.ones(1, 5)
    result = list(steps(ep, positions, codes, scores))[-1]
    assert (result is not scores) == filtered
    assert result[0, 1] == scores[0, 1]
    assert ep.forced is None


def test_constraints_leave_no_silence_candidates():
    ep = make_endpoint()
    scores = torch.full((1, 5), -torch.inf)
    scores[0, 0] = 1
    assert all(s is scores for s in steps(ep, [1, 2, 2, 2, 2, 2], [1] * 6, scores))
    assert ep.forced is None


def test_cleanup_after_error():
    ep = make_endpoint()
    with pytest.raises(ValueError, match="eager"), ep.track():
        ep.model.backbone_model.layers[HEADS[0][0]].self_attn((None, None))
    for layer in ep.model.backbone_model.layers:
        assert not layer.self_attn._forward_hooks


def test_invalid_inputs():
    with pytest.raises(ValueError, match="empty silence"):
        make_endpoint(table=[0, 0])
    with pytest.raises(ValueError, match="one request"):
        make_endpoint(batch=2)


def test_silence_reference_ignores_boundary_transients():
    codes = torch.tensor([0] * 6 + [1] * 10 + [0] * 6).reshape(1, -1, 1)
    quant = SimpleNamespace(
        n_q_semantic=1,
        rvq_first=SimpleNamespace(
            decode=lambda ids: torch.eye(2)[ids[0, 0]].T.unsqueeze(0)
        ),
    )
    codec = SimpleNamespace(
        model=SimpleNamespace(decoder=SimpleNamespace(quantizer=quant)),
        get_input_sample_rate=lambda: 24000,
        device="cpu",
        encode=lambda samples, sr: {"audio_codes": codes},
    )
    assert silence_table(codec, 2) == [0.0, 1.0]
