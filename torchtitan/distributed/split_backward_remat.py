# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Split-backward compatibility for ``torch_remat`` activation checkpointing.

Zero-bubble pipeline schedules (``InterleavedZeroBubble``, ``ZBVZeroBubble``,
``DualPipeV``, and custom schedules with ``BACKWARD_WEIGHT`` actions) split
each microbatch backward into an input pass (``stage_backward_input`` with
``retain_graph=True``) and a weight pass (``stage_backward_weight`` with
``retain_graph=False``).

Without coordination with ``torch.utils.checkpoint`` and ``torch_remat``:

1. ``stage_backward_weight`` invokes ``torch.autograd.grad`` once per
   ``param_group`` without a shared ``GraphExecGroup``, causing non-reentrant
   checkpoint to recompute every block once per ``param_group`` and causing
   ``torch_remat`` to pop ``recompute=False`` region outputs (such as MoE
   ``routing_decision``) on the first recompute so subsequent recomputes fail
   reading placeholders.
2. ``stage_backward_input`` populates ``frame.recomputed[gid]`` and
   ``_SavedInputRef.value`` for dW-only tensors that are never unpacked during
   the input pass, pinning activations across ``I -> W`` until the weight pass
   completes.
3. Under selective remat (e.g. ``DefaultActivationRematConfig``), a
   ``recompute=False`` region with trainable weights stores inputs as
   ``_SavedInputRef`` rather than checkpoint ``_Holder`` objects and relies on
   the block-exit recompute boundary to trigger replay. Because
   ``stage_backward_weight`` starts from intermediate ``param_groups`` instead
   of the block output, a ``recompute=False`` group scheduled before any
   ``recompute=True`` group reads an empty ``_SavedInputRef``.

``enable_split_backward_remat`` resolves all three issues for both full and
selective remat policies while leaving non-split schedules untouched.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from functools import wraps
from typing import Any

import torch
import torch.utils.checkpoint as ckpt

# Maps each torch_remat _CheckpointRegionState to a weakref of the owning
# PyTorch _CheckpointFrame, populated during recompute inside
# _ClearingGraphExecGroup so selective SAVE regions can lazily trigger their
# block's single replay during weight backward.
_REGION_STATE_TO_FRAME: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[Any]] = (
    weakref.WeakKeyDictionary()
)


class _ClearingGraphExecGroup(ckpt.GraphExecGroup):
    """GraphExecGroup with deterministic cleanup for split backward."""

    _split_backward_clearing_group = True

    def __init__(self, *, pin_frames: bool = False) -> None:
        self._frames: list[weakref.ReferenceType[Any]] = []
        self._pinned_frames: list[Any] | None = [] if pin_frames else None
        self._region_states: list[weakref.ReferenceType[Any]] = []
        self._active_frame_ref: weakref.ReferenceType[Any] | None = None

    def take_pinned_frames(self) -> list[Any]:
        """Transfer pinned checkpoint frames to keep them alive until W."""
        if self._pinned_frames is None:
            return []
        pinned = self._pinned_frames
        self._pinned_frames = []
        return pinned

    def __exit__(self, *args: object) -> None:
        try:
            super().__exit__(*args)
        finally:
            self._active_frame_ref = None
            if self._pinned_frames is not None:
                self._pinned_frames.clear()
            for ref in self._frames:
                frame = ref()
                if frame is None:
                    continue
                frame.recomputed.pop(self, None)
                frame.is_recomputed.pop(self, None)
                frame.recomp_counter.pop(self, None)
                for weak_holder in frame.weak_holders:
                    holder = weak_holder()
                    if holder is not None:
                        holder.handles.pop(self, None)
            self._frames.clear()
            for ref in self._region_states:
                region_state = ref()
                if region_state is None:
                    continue
                for record in region_state.records.values():
                    for recipe in record.saved_input_recipes:
                        saved_input = recipe.packed_ref()
                        if saved_input is not None:
                            saved_input.value = None
            self._region_states.clear()


def _recompute_frame_once(frame: Any, gid: _ClearingGraphExecGroup) -> None:
    """Run a single checkpoint frame replay under ``gid``."""
    args = frame.get_inputs()
    try:
        with (
            ckpt._recomputation_hook(weakref.ref(frame), gid),
            torch.autograd.enable_grad(),
        ):
            ckpt._run_fn_with_dynamo_disabled(frame.recompute_fn, *args)
    except ckpt._StopRecomputationError:
        pass
    frame.is_recomputed[gid] = True
    try:
        frame.check_recomputed_tensors_match(gid)
    except ckpt.CheckpointError as exc:
        if frame.unpack_error_cb is not None:
            frame.unpack_error_cb(exc)
        raise


def _install_recomputation_frame_tracker() -> None:
    """Track checkpoint frames recomputed inside ``_ClearingGraphExecGroup``."""
    orig_init = ckpt._recomputation_hook.__init__
    if getattr(orig_init, "_split_backward_frame_tracker", False):
        return

    @wraps(orig_init)
    def tracked_init(self: Any, target_frame_ref: Any, gid: Any) -> Any:
        if getattr(gid, "_split_backward_clearing_group", False):
            gid._frames.append(target_frame_ref)
            gid._active_frame_ref = target_frame_ref
            if gid._pinned_frames is not None:
                frame = target_frame_ref()
                if frame is not None:
                    gid._pinned_frames.append(frame)
        return orig_init(self, target_frame_ref, gid)

    setattr(tracked_init, "_split_backward_frame_tracker", True)
    ckpt._recomputation_hook.__init__ = tracked_init


def _install_torch_remat_selective_hooks() -> None:
    """Enable lazy single-block replay for selective SAVE regions in W."""
    if not hasattr(ckpt.GraphExecGroup, "_get_current_group"):
        return
    try:
        import torch_remat._api as remat_api
        import torch_remat._region as remat_region
    except ImportError:
        return

    orig_phase_enter = remat_region._CheckpointPhaseContext.__enter__
    if not getattr(orig_phase_enter, "_split_backward_remat_hooks", False):

        @wraps(orig_phase_enter)
        def tracked_phase_enter(self: Any) -> Any:
            if self._phase is remat_region._Phase.RECOMPUTE:
                gid = ckpt.GraphExecGroup._get_current_group()
                if getattr(gid, "_split_backward_clearing_group", False):
                    if gid._active_frame_ref is not None:
                        _REGION_STATE_TO_FRAME[self._region_state] = (
                            gid._active_frame_ref
                        )
                    gid._region_states.append(weakref.ref(self._region_state))
            return orig_phase_enter(self)

        setattr(tracked_phase_enter, "_split_backward_remat_hooks", True)
        remat_region._CheckpointPhaseContext.__enter__ = tracked_phase_enter

    orig_load_saved_input = remat_api._load_saved_input
    if not getattr(orig_load_saved_input, "_split_backward_remat_hooks", False):

        @wraps(orig_load_saved_input)
        def lazy_load_saved_input(
            record: Any, region_state: Any, saved_input: Any
        ) -> Any:
            if saved_input.value is None:
                gid = ckpt.GraphExecGroup._get_current_group()
                if getattr(gid, "_split_backward_clearing_group", False):
                    frame_ref = _REGION_STATE_TO_FRAME.get(region_state)
                    frame = frame_ref() if frame_ref is not None else None
                    if frame is not None and not frame.is_recomputed[gid]:
                        _recompute_frame_once(frame, gid)
            return orig_load_saved_input(record, region_state, saved_input)

        setattr(lazy_load_saved_input, "_split_backward_remat_hooks", True)
        remat_api._load_saved_input = lazy_load_saved_input


def _wrap_stage_split_backward(stage: Any) -> None:
    """Scope ``_ClearingGraphExecGroup`` to this stage's split backward."""
    orig_backward = stage.backward_maybe_with_nosync
    if getattr(orig_backward, "_split_backward_remat_wrapped", False):
        return

    # Keep checkpoint frames alive across I -> W keyed by id(param_groups).
    # Needed when a block has only recompute=False regions (no _Holder left in
    # param_groups after stage_output.detach_()), and zero extra memory when
    # _Holder references already keep the frame alive.
    pending_frames: dict[int, list[Any]] = {}

    @wraps(orig_backward)
    def backward_maybe_with_nosync(
        backward_type: str,
        bwd_kwargs: dict[str, Any],
        last_backward: bool = False,
    ) -> Any:
        if backward_type == "input":
            with _ClearingGraphExecGroup(pin_frames=True) as gid:
                result = orig_backward(
                    backward_type, bwd_kwargs, last_backward=last_backward
                )
                if isinstance(result, tuple) and len(result) >= 2:
                    param_groups = result[1]
                    if param_groups:
                        pinned = gid.take_pinned_frames()
                        if pinned:
                            pending_frames[id(param_groups)] = pinned
                return result
        if backward_type == "weight":
            param_groups = bwd_kwargs.get("param_groups")
            pinned_frames = (
                pending_frames.pop(id(param_groups), None)
                if param_groups is not None
                else None
            )
            try:
                with _ClearingGraphExecGroup():
                    return orig_backward(
                        backward_type, bwd_kwargs, last_backward=last_backward
                    )
            finally:
                del pinned_frames
        return orig_backward(
            backward_type, bwd_kwargs, last_backward=last_backward
        )

    setattr(backward_maybe_with_nosync, "_split_backward_remat_wrapped", True)
    stage.backward_maybe_with_nosync = backward_maybe_with_nosync


def enable_split_backward_remat(stages: Sequence[Any]) -> None:
    """Enable ``torch_remat`` full and selective remat on split-backward stages."""
    # Split backward runs autograd.grad(retain_graph=True) in the input pass;
    # AOTAutograd rejects donated buffers with retain_graph.
    torch._functorch.config.donated_buffer = False
    _install_recomputation_frame_tracker()
    _install_torch_remat_selective_hooks()
    for stage in stages:
        _wrap_stage_split_backward(stage)


__all__ = ["enable_split_backward_remat"]
