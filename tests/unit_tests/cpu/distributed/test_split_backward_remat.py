# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
from torch.distributed.pipelining._backward import (
    stage_backward_input,
    stage_backward_weight,
)

from torchtitan.distributed.split_backward_remat import (
    _REGION_STATE_TO_FRAME,
    enable_split_backward_remat,
)


class _DummySplitStage:
    def __init__(self, module: nn.Module):
        self.module = module

    def backward_maybe_with_nosync(
        self, backward_type, bwd_kwargs, last_backward=False
    ):
        del last_backward
        if backward_type == "input":
            return stage_backward_input(
                bwd_kwargs["stage_output"],
                bwd_kwargs["output_grads"],
                bwd_kwargs["input_values"],
                self.module.parameters(),
            )
        return (
            stage_backward_weight(
                self.module.parameters(), bwd_kwargs["param_groups"]
            ),
            None,
        )


class _ToyMoEBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_gate = nn.Linear(8, 4, bias=False)
        self.w1 = nn.Linear(8, 8, bias=False)
        self.w2 = nn.Linear(8, 8, bias=False)
        self.recompute_calls = 0

    def forward(self, x):
        if remat.is_recomputing():
            self.recompute_calls += 1
        gate = self.w_gate(x)
        remat.recompute_needs_tensor(gate)
        idx = remat.region(
            lambda s: s.topk(2, dim=-1).indices,
            "routing_decision",
            recompute=False,
        )(gate)
        remat.recompute_needs_tensor(idx)
        scores = gate.gather(dim=-1, index=idx).sum(dim=-1, keepdim=True)
        return self.w2(torch.relu(self.w1(x))) * scores


class _SelectiveBlock(nn.Module):
    def __init__(self, dim: int = 16, *, w13_recompute: bool):
        super().__init__()
        self.attn_proj = nn.Linear(dim, dim)
        self.w13 = nn.Linear(dim, dim * 2)
        self.w2 = nn.Linear(dim * 2, dim)
        self.w13_recompute = w13_recompute
        self.calls = {"attn": 0, "w13": 0, "w2": 0}

    def forward(self, x):
        def attn_fn(t):
            self.calls["attn"] += 1
            return F.silu(self.attn_proj(t))

        h = remat.region(attn_fn, "attn", recompute=False)(x)
        remat.recompute_needs_tensor(h)

        def w13_fn(t):
            self.calls["w13"] += 1
            return torch.relu(self.w13(t))

        mid = remat.region(w13_fn, "w13", recompute=self.w13_recompute)(h)
        remat.recompute_needs_tensor(mid)

        def w2_fn(t):
            self.calls["w2"] += 1
            return self.w2(t)

        out = remat.region(w2_fn, "w2", recompute=False)(mid)
        return remat.region(torch.add, "res", recompute=False)(x, out)


class TestSplitBackwardRemat(unittest.TestCase):
    def test_full_remat_with_saved_routing_decision(self):
        torch.manual_seed(0)
        block = _ToyMoEBlock()
        ref_block = _ToyMoEBlock()
        ref_block.load_state_dict(block.state_dict())
        block.forward = remat.checkpoint(region_name="layers.0")(block.forward)

        stage = _DummySplitStage(block)
        enable_split_backward_remat([stage])
        self.assertFalse(torch._functorch.config.donated_buffer)

        x = torch.randn(4, 8, requires_grad=True)
        y = block(x).clone()
        grad_y = torch.randn_like(y)

        x_ref = x.detach().clone().requires_grad_(True)
        ref_block(x_ref).clone().backward(grad_y)

        grads_in, param_groups = stage.backward_maybe_with_nosync(
            "input",
            {"stage_output": (y,), "output_grads": [grad_y], "input_values": [x]},
        )
        self.assertGreaterEqual(len(param_groups), 2)
        stage.backward_maybe_with_nosync("weight", {"param_groups": param_groups})

        # Recompute runs once in I and once in W (not once per param_group).
        self.assertEqual(block.recompute_calls, 2)
        torch.testing.assert_close(grads_in[0], x_ref.grad)
        for p, p_ref in zip(block.parameters(), ref_block.parameters(), strict=True):
            torch.testing.assert_close(p.grad, p_ref.grad)

    def _run_selective_case(self, *, w13_recompute: bool):
        torch.manual_seed(7)
        ref_stage = nn.Sequential(
            _SelectiveBlock(w13_recompute=w13_recompute),
            _SelectiveBlock(w13_recompute=w13_recompute),
        )
        stage_mod = nn.Sequential(
            _SelectiveBlock(w13_recompute=w13_recompute),
            _SelectiveBlock(w13_recompute=w13_recompute),
        )
        stage_mod.load_state_dict(ref_stage.state_dict())
        for idx, blk in enumerate(stage_mod):
            blk.forward = remat.checkpoint(
                region_name=f"layers.{idx}", preserve_rng_state=False
            )(blk.forward)

        stage = _DummySplitStage(stage_mod)
        enable_split_backward_remat([stage])

        # Interleave 2 microbatches (F0, F1, I0, I1, W0, W1).
        xs = [torch.randn(4, 16, requires_grad=True) for _ in range(2)]
        ys = [stage_mod(x).clone() for x in xs]
        g_outs = [torch.randn_like(y) for y in ys]

        ref_xs = [x.detach().clone().requires_grad_(True) for x in xs]
        for rx, go in zip(ref_xs, g_outs, strict=True):
            ref_stage(rx).clone().backward(go)

        grads_in_list = []
        param_groups_list = []
        for x, y, go in zip(xs, ys, g_outs, strict=True):
            gi, pgs = stage.backward_maybe_with_nosync(
                "input",
                {"stage_output": (y,), "output_grads": [go], "input_values": [x]},
            )
            grads_in_list.append(gi[0])
            param_groups_list.append(pgs)

        # No _SavedInputRef.value should stay pinned between I and W.
        for rs in list(_REGION_STATE_TO_FRAME.keys()):
            for rec in rs.records.values():
                for recipe in rec.saved_input_recipes:
                    si = recipe.packed_ref()
                    self.assertTrue(si is None or si.value is None)

        for pgs in param_groups_list:
            stage.backward_maybe_with_nosync("weight", {"param_groups": pgs})

        for rs in list(_REGION_STATE_TO_FRAME.keys()):
            for rec in rs.records.values():
                for recipe in rec.saved_input_recipes:
                    si = recipe.packed_ref()
                    self.assertTrue(si is None or si.value is None)

        for gi, rx in zip(grads_in_list, ref_xs, strict=True):
            torch.testing.assert_close(gi, rx.grad)
        for p, p_ref in zip(
            stage_mod.parameters(), ref_stage.parameters(), strict=True
        ):
            torch.testing.assert_close(p.grad, p_ref.grad)
        for blk in stage_mod:
            self.assertEqual(blk.calls["attn"], 2)
            self.assertEqual(blk.calls["w2"], 2)
            self.assertEqual(blk.calls["w13"], 6 if w13_recompute else 2)

    def test_selective_remat_interleaved_microbatches(self):
        self._run_selective_case(w13_recompute=True)

    def test_all_save_remat_interleaved_microbatches(self):
        self._run_selective_case(w13_recompute=False)


if __name__ == "__main__":
    unittest.main()
