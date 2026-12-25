"""Single-process research adapter for the pinned LeRobot N1.7 implementation.

This is an external nn.Module. Train and save it explicitly. One scoped bind per
policy call. The baseline Qwen readers must be off. No robot interfaces.
"""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from groot_spatial.adapter import _pack_workspace


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def locate(policy, block_index=None):
    """Select the lower middle image block, or validate an explicit block index."""
    model = policy._groot_model
    wrapper, head = model.backbone, model.action_head
    check(
        getattr(wrapper, "enabled", None) is False,
        "Install the spatial backbone wrapper and disable its Qwen readers",
    )
    dit = head.model
    check(
        type(dit).__name__ == "AlternateVLDiT" and dit.config.interleave_self_attention,
        "Expected the alternating N1.7 DiT in LeRobot 0.7.1",
    )
    period = 2 * int(dit.attend_text_every_n_blocks)
    check(period > 2, "No image cross-attention blocks")
    candidates = [i for i in range(2, len(dit.transformer_blocks), 2) if i % period != 0]
    check(candidates, "Missing image blocks")
    if block_index is None:
        block_index = candidates[(len(candidates) - 1) // 2]
    check(block_index in candidates, "Block must be an image cross-attention block after state mixing")
    block = dit.transformer_blocks[block_index]
    check(block.cross_attention_dim is not None, "Expected cross-attention")
    return wrapper, block, block_index


class ActionReader(nn.Module):
    """Condition action tokens on two ordered pre-merger camera grids."""

    def __init__(self, action_dim, visual_dim, width=128, heads=4):
        super().__init__()
        check(heads > 0 and width > 0 and width % heads == 0, "Invalid attention dimensions")
        self.heads = heads
        self.project_q = nn.Linear(action_dim, width, bias=False)
        self.project_k = nn.Linear(visual_dim, width, bias=False)
        self.project_v = nn.Linear(visual_dim, width, bias=False)
        self.location = nn.Linear(2, width, bias=False)
        self.view = nn.Embedding(2, width)
        nn.init.normal_(self.view.weight, std=0.02)
        self.out = nn.Linear(width, action_dim, bias=False)
        nn.init.zeros_(self.out.weight)

    @classmethod
    def for_policy(cls, policy, **kw):
        wrapper, block, _ = locate(policy)
        vision = int(wrapper.base.model.config.vision_config.hidden_size)
        return cls(block.dim, vision, **kw).to(next(policy.parameters()).device)

    def split_heads(self, x):
        return x.reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)

    def encode(self, workspace, mode="full", shuffle_seed=None):
        check(mode in ("full", "pooled", "no_xy", "shuffle_xy"), "Incorrect control mode")
        values, positions, cams, _, valid = workspace
        check(
            valid.dtype == torch.bool and ((cams[valid] == 0) | (cams[valid] == 1)).all(),
            "A two-camera workspace is required",
        )
        dtype = self.project_k.weight.dtype
        features = F.layer_norm(values.to(dtype), (values.size(-1),))
        xy = 2 * positions.to(dtype) - 1
        # Camera identity is the actual input order. Verify that order in the processor.
        for camera in (0, 1):
            mask = (cams == camera) & valid
            counts = mask.sum(1, keepdim=True)
            check((counts > 0).all(), "Missing camera in a sample")
            # Preserve the patch count and parameter shapes. Identical camera
            # grids make the XY offsets cancel after softmax in pooled mode.
            if mode == "pooled":
                avg = torch.where(mask[..., None], features, 0).sum(1) / counts.to(dtype)
                features = torch.where(mask[..., None], avg[:, None, :], features)
        if mode == "no_xy":
            xy = torch.zeros_like(xy)
        elif mode == "shuffle_xy":
            check(shuffle_seed is not None, "Pass a separate reproducible seed for coordinate shuffling")
            gen = torch.Generator(device="cpu").manual_seed(shuffle_seed)
            for b in range(len(cams)):
                for c in (0, 1):
                    ids = ((cams[b] == c) & valid[b]).nonzero(as_tuple=True)[0]
                    perm = torch.randperm(len(ids), generator=gen).to(ids.device)
                    xy[b, ids] = xy[b, ids[perm]]
        k = self.project_k(features)
        # Add explicit row/column and camera to keys only. Values are visual content.
        k = k + (self.location(xy) + self.view(cams.masked_fill(~valid, 0))).to(k.dtype)
        v = self.project_v(features)
        return self.split_heads(k), self.split_heads(v), valid[:, None, None, :]

    def forward(self, hidden, kv):
        k, v, valid = kv
        check(
            hidden.ndim == 3 and hidden.size(0) == k.size(0) and hidden.size(1) > 1,
            "Expected one state token followed by action tokens",
        )
        x = hidden[:, 1:]
        q = self.split_heads(self.project_q(F.layer_norm(x.to(self.project_q.weight.dtype), (x.size(-1),))))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid, dropout_p=0.0)
        delta = self.out(y.transpose(1, 2).flatten(2))
        return torch.cat((hidden[:, :1], x + delta.to(x.dtype)), dim=1)

    @contextmanager
    def bind(self, policy, batch, mode="full", shuffle_seed=None, block_index=None):
        """Scope one backbone and all DiT calls for one batch. No checkpoint recomputation."""
        wrapper, block, number = locate(policy, block_index)
        check(
            not any(getattr(m, "gradient_checkpointing", False) for m in policy.modules()),
            "Turn off gradient checkpointing for this scoped prototype",
        )
        check(
            not policy.config.use_bf16
            and all(
                t.device.type == "cpu" and t.dtype == torch.float32
                for t in (next(policy.parameters()), *self.parameters())
            ),
            "This experiment requires an FP32 policy and reader on CPU",
        )
        stats = {"block": number, "calls": 0}
        horizon = int(policy._groot_model.action_head.action_horizon)
        inputs = {}
        handles = []
        kv = None
        expected = None

        def verify_input(module, args):
            # Check the actual inputs received after GR00TN17.prepare_input.
            # The image mask alone cannot distinguish equal-area camera grids.
            check(not inputs, "Use one bind per policy call")
            check(module.enabled is False, "Qwen readers must remain disabled")
            check(not torch.is_autocast_enabled("cpu"), "Disable autocast for this experiment")
            actual = args[0]
            for key in ("pixel_values_videos", "video_grid_thw"):
                check(batch.get(key) is None and actual.get(key) is None, "Video inputs are unsupported")
            for key in ("input_ids", "attention_mask", "image_grid_thw", "pixel_values"):
                tensor = actual.get(key)
                check(
                    isinstance(tensor, torch.Tensor)
                    and isinstance(batch.get(key), torch.Tensor)
                    and batch[key].device == tensor.device
                    and torch.equal(batch[key], tensor),
                    f"Bound batch differs from the policy input for {key}",
                )
                inputs[key] = tensor

        def capture(_module, _args, out):
            nonlocal kv, expected
            check(inputs and kv is None, "Expected one vision pass per binding")
            check(isinstance(out, torch.Tensor) and out.dtype == torch.float32, "Expected FP32 patches")
            ids, valid = inputs["input_ids"], inputs["attention_mask"]
            expected = (ids == wrapper.image_token_id) & valid.bool()
            workspace = _pack_workspace(
                out, inputs["image_grid_thw"], ids, valid, wrapper.image_token_id, wrapper.merge, 2
            )
            kv = self.encode(workspace, mode, shuffle_seed)
            starts, visible = workspace[3:]
            stats["patches"] = visible.sum(1).tolist()
            # Diagnostic only. Action queries can read all valid patches.
            index = torch.arange(ids.shape[1], device=ids.device)[None, :, None]
            count = ((index >= starts[:, None, :]) & visible[:, None, :]).sum(-1)
            bins, counts = torch.unique(count[expected], return_counts=True)
            stats["old_reader_keys_per_image_query"] = dict(
                zip(bins.tolist(), counts.tolist(), strict=True)
            )

        def inject(_module, _args, kwargs, out):
            check(kv is not None, "Vision must run once before the selected action block")
            mask = kwargs.get("encoder_attention_mask")
            check(
                mask is not None and torch.equal(mask, expected),
                "Selected block did not receive image mask",
            )
            check(out.shape[1] == horizon + 1, "Unexpected state and action sequence")
            stats["calls"] += 1
            return self(out, kv)

        check(
            wrapper._forward_lock.acquire(blocking=False), "Concurrent or nested bindings are unsupported"
        )
        try:
            handles.append(wrapper.register_forward_pre_hook(verify_input))
            handles.append(wrapper.base.visual.blocks[-1].register_forward_hook(capture))
            handles.append(block.register_forward_hook(inject, with_kwargs=True))
            yield stats
            check(stats["calls"] >= 1, "No action injection observed")
        finally:
            for handle in handles:
                handle.remove()
            inputs.clear()
            kv = None
            wrapper._forward_lock.release()
