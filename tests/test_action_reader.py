"""Offline tests. Tiny random Qwen3-VL and real LeRobot N1.7 classes. No ARM100 files."""

import io
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.action_reader.reader import ActionReader, locate
from groot_spatial.adapter import _pack_workspace


def toy():
    from lerobot.policies.groot.groot_n1_7 import (
        GR00TN17,
        GR00TN17ActionHead,
        GR00TN17Config,
        Qwen3Backbone,
    )
    from lerobot.policies.groot.modeling_groot import GrootPolicy
    from transformers import (
        PreTrainedModel,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
    )

    from groot_spatial import SpatialAdapterConfig, install_spatial_adapter
    from groot_spatial.vl_padding import configure_vl_self_attention_mask

    torch.manual_seed(731)
    config = Qwen3VLConfig(
        image_token_id=99,
        vision_start_token_id=97,
        vision_end_token_id=96,
        video_token_id=98,
        text_config={
            "vocab_size": 120,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 8,
            "out_hidden_size": 16,
            "intermediate_size": 16,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
    )
    base = Qwen3Backbone.__new__(Qwen3Backbone)
    nn.Module.__init__(base)
    base.model = Qwen3VLForConditionalGeneration(config)
    base.tune_llm = base.tune_visual = False
    small = {
        "num_attention_heads": 2,
        "attention_head_dim": 8,
        "dropout": 0.0,
        "final_dropout": False,
        "positional_embeddings": None,
    }
    cfg = GR00TN17Config(
        backbone_embedding_dim=16,
        max_state_dim=6,
        max_action_dim=6,
        action_horizon=4,
        hidden_size=16,
        input_embedding_dim=16,
        state_history_length=1,
        max_num_embodiments=16,
        max_seq_len=64,
        use_alternate_vl_dit=True,
        use_vlln=True,
        state_dropout_prob=0.0,
        num_inference_timesteps=4,
        vl_self_attention_cfg=dict(num_layers=2, **small),
        diffusion_model_cfg=dict(
            num_layers=8, norm_type="ada_norm", output_dim=16, interleave_self_attention=True, **small
        ),
    )
    m = GR00TN17.__new__(GR00TN17)
    PreTrainedModel.__init__(m, cfg)
    m.backbone, m.action_head = base, GR00TN17ActionHead(cfg)
    p = GrootPolicy.__new__(GrootPolicy)
    nn.Module.__init__(p)
    p.config = SimpleNamespace(use_bf16=False)
    p._groot_model = m
    configure_vl_self_attention_mask(p, True)
    ad = install_spatial_adapter(p, SpatialAdapterConfig(attention_dim=8, num_heads=2))
    ad.enabled = False
    p.eval().requires_grad_(False)
    ids = torch.tensor([[9, 97, 99, 99, 99, 99, 96, 97, 99, 99, 99, 99, 96, 7, 8]])
    obs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 4, 4]]),
        "pixel_values": torch.randn(32, 12),
        "state": torch.randn(1, 1, 6),
        "embodiment_id": torch.zeros(1, dtype=torch.long),
    }
    targets = dict(**obs, action=torch.randn(1, 4, 6), action_mask=torch.ones(1, 4, 6))
    return p, obs, targets


def test_real_alternating_head():
    p, b, t = toy()
    r = ActionReader.for_policy(p, width=8, heads=2)
    opt = torch.optim.AdamW(r.parameters(), lr=1e-3, weight_decay=0.0)
    noise = torch.randn(1, 4, 6)

    def predict():
        p.eval()
        return p._groot_model.get_action(b, noise=noise).action_pred

    initial = predict()
    with r.bind(p, b) as info:
        torch.testing.assert_close(predict(), initial, atol=0, rtol=0)
    assert info["calls"] == 4 and info["block"] == 2
    assert info["old_reader_keys_per_image_query"] == {0: 3, 16: 4, 32: 1}

    def step():
        p.train()
        opt.zero_grad(set_to_none=True)
        with r.bind(p, t) as stats:
            loss, _ = p(t)
            loss.backward()
        assert torch.isfinite(loss) and stats["calls"] == 1
        assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in r.parameters())
        assert all(a.grad is None for a in p.parameters())
        opt.step()

    step()
    assert r.out.weight.grad.norm() > 0 and r.project_q.weight.grad.norm() == 0
    step()
    assert all(a.grad.norm() > 0 for a in r.parameters())
    with r.bind(p, b):
        result = predict()
        assert (result - initial).abs().max() > 0
    torch.testing.assert_close(predict(), initial, atol=0, rtol=0)
    buf = io.BytesIO()
    torch.save(r.state_dict(), buf)
    buf.seek(0)
    replica = ActionReader.for_policy(p, width=8, heads=2)
    replica.load_state_dict(torch.load(buf, weights_only=True))
    with replica.bind(p, b):
        torch.testing.assert_close(predict(), result, rtol=0, atol=0)
    with pytest.raises(ValueError):
        locate(p, 4)
    with pytest.raises(RuntimeError), r.bind(p, b):
        raise RuntimeError("test forced exit")
    torch.testing.assert_close(predict(), initial, atol=0, rtol=0)


def test_grid_and_visible_counts():
    ids = torch.tensor([[1, 97] + [99] * 88 + [96, 97] + [99] * 88 + [96] + [5] * 14])
    work = _pack_workspace(
        torch.randn(704, 8), torch.tensor([[1, 16, 22]] * 2), ids, torch.ones_like(ids), 99, 2, 2
    )
    assert ids.shape[1] == 195
    n = (torch.arange(195)[None, :, None] >= work[3][:, None]).sum(-1)
    assert dict(
        zip(*[a.tolist() for a in torch.unique(n[ids == 99], return_counts=True)], strict=True)
    ) == {
        0: 87,
        352: 88,
        704: 1,
    }
    assert sum(x.numel() for x in ActionReader(1536, 1024).parameters()) == 655872


def test_controls_and_padding():
    torch.manual_seed(42)
    r = ActionReader(16, 8, 8, 2)
    nn.init.normal_(r.out.weight, std=0.03)
    hidden = torch.randn(2, 5, 16)
    ids = torch.tensor([[99, 1, 99, 1], [99, 1, 99, 99]])
    ws = _pack_workspace(
        torch.randn(20, 8), torch.tensor([[1, 2, 2]] * 3 + [[1, 2, 4]]), ids, torch.ones_like(ids), 99, 2, 2
    )

    def score(w=ws, mode="full"):
        return r(hidden, r.encode(w, mode, 47))

    normal = score()
    assert torch.equal(normal[:, :1], hidden[:, :1])
    assert all(not torch.allclose(normal, score(mode=m)) for m in ("no_xy", "pooled", "shuffle_xy"))
    assert torch.equal(score(mode="shuffle_xy"), score(mode="shuffle_xy"))
    shuffled = torch.randperm(12)
    torch.testing.assert_close(score(tuple(a[:, shuffled] for a in ws)), normal, rtol=1e-5, atol=1e-6)
    ws[0][~ws[-1]] = 500.0
    torch.testing.assert_close(score(), normal, rtol=0, atol=0)
    with pytest.raises(ValueError):
        r.encode((ws[0], ws[1], torch.zeros_like(ws[2]), ws[3], ws[4]))


def test_full_size_branch_on_synthetic_tensors():
    torch.manual_seed(30)
    ids = torch.tensor([[1, 97] + [99] * 88 + [96, 97] + [99] * 88 + [96] + [5] * 14])
    work = _pack_workspace(
        torch.randn(704, 1024), torch.tensor([[1, 16, 22]] * 2), ids, torch.ones_like(ids), 99, 2, 2
    )
    reader = ActionReader(1536, 1024)
    state_action = torch.randn(1, 41, 1536)
    target = torch.randn(1, 41, 1536)
    opt = torch.optim.AdamW(reader.parameters(), lr=1e-4, weight_decay=0.0)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        y = reader(state_action, reader.encode(work))
        assert torch.equal(y[:, :1], state_action[:, :1])
        assert torch.equal(y, state_action) == (step == 0)
        (y - target).square().mean().backward()
        assert reader.out.weight.grad.norm() > 0
        if step:
            assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in reader.parameters())
        opt.step()


def test_within_view_content_permutation_at_fixed_locations():
    """Only the full reader can align changed content to the explicit coordinates."""
    torch.manual_seed(0)
    reader = ActionReader(16, 8, 8, 2)
    nn.init.normal_(reader.out.weight, std=0.05)
    ids = torch.tensor([[99, 99, 99, 99, 1, 99, 99, 99, 99]])
    workspace = _pack_workspace(
        torch.randn(32, 8),
        torch.tensor([[1, 4, 4], [1, 4, 4]]),
        ids,
        torch.ones_like(ids),
        99,
        2,
        2,
    )
    hidden = torch.randn(1, 5, 16)
    permutation = torch.cat([torch.randperm(16), 16 + torch.randperm(16)])
    moved = (workspace[0][:, permutation], *workspace[1:])
    for mode in ("full", "pooled", "no_xy"):
        before = reader(hidden, reader.encode(workspace, mode))
        after = reader(hidden, reader.encode(moved, mode))
        if mode == "full":
            assert (before - after).abs().max() > 1e-4
        else:
            torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)


def test_binding_rejects_mismatched_inputs_and_removes_hooks():
    policy, obs, _ = toy()
    reader = ActionReader.for_policy(policy, width=8, heads=2)
    noise = torch.randn(1, 4, 6)

    def predict():
        return policy._groot_model.get_action(obs, noise=noise).action_pred

    baseline = predict()
    # Both 2x8 and 4x4 require four image placeholders per view.
    wrong_grid = torch.tensor([[1, 2, 8], [1, 4, 4]])
    for key, value in (("image_grid_thw", wrong_grid), ("pixel_values", obs["pixel_values"].flip(0))):
        with pytest.raises(ValueError, match=key), reader.bind(policy, {**obs, key: value}):
            predict()
        torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)

    with pytest.raises(ValueError, match="one bind"), reader.bind(policy, obs):
        predict()
        predict()
    with reader.bind(policy, obs):
        with pytest.raises(ValueError, match="nested"), reader.bind(policy, obs):
            pytest.fail("A nested binding should have failed")
        torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)
    torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)
