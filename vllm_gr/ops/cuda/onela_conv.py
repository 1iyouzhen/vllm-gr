# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Four-tap GDN Decode convolution over shared prompt and Beam history."""

import torch
import triton
import triton.language as tl


@triton.jit
def _onela_conv_kernel(
    Raw,
    Weight,
    Bias,
    Tail,
    PromptSlots,
    num_slots,
    Log,
    Ancestors,
    Active,
    Out,
    batch,
    width,
    beams_per_req,
    capacity,
    Progress,
    depth,
    slots,
    stride_raw,
    stride_weight_c,
    stride_weight_t,
    stride_tail_b,
    stride_tail_c,
    stride_tail_t,
    stride_path_b,
    stride_path_w,
    stride_path_t,
    stride_active_b,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
    BM: tl.constexpr,
    APPEND_RAW: tl.constexpr,
):
    # Promote before multiplying by strides, including for large storage views.
    pid0 = tl.program_id(0)
    request = (pid0 // beams_per_req).to(tl.int64)
    beam_base = (pid0 % beams_per_req) * BM
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c64 = c.to(tl.int64)
    mask = c < CHANNELS

    # The standalone API passes the live path depth. Beam forward reuses
    # fixed-capacity views and reads the current depth from device storage.
    steps = depth if Progress is None else tl.load(Progress)
    limit = slots if Progress is None else tl.load(Progress + 1)
    slot = tl.load(PromptSlots + request).to(tl.int64)
    s64 = tl.cast(steps, tl.int64)
    width64 = tl.cast(width, tl.int64)
    stride_raw64 = tl.cast(stride_raw, tl.int64)
    stride_path_b64 = tl.cast(stride_path_b, tl.int64)
    stride_path_w64 = tl.cast(stride_path_w, tl.int64)
    stride_path_t64 = tl.cast(stride_path_t, tl.int64)
    stride_active_b64 = tl.cast(stride_active_b, tl.int64)
    bad_global = (steps < 0) | (steps > depth) | ((steps < 3) & ((slot <= 0) | (slot >= num_slots)))
    if bad_global:
        for m in tl.static_range(BM):
            beam = beam_base + m
            if beam < width:
                row = request * width64 + beam
                active = tl.load(Active + request * stride_active_b64 + beam)
                tl.store(Out + row * CHANNELS + c, float("nan") if active else 0.0, mask=mask)
        return

    weights = Weight + c64 * stride_weight_c
    weight_step = tl.cast(stride_weight_t, tl.int64)
    w0 = tl.load(weights, mask, other=0.0)
    w1 = tl.load(weights + weight_step, mask, other=0.0)
    w2 = tl.load(weights + 2 * weight_step, mask, other=0.0)
    w3 = tl.load(weights + 3 * weight_step, mask, other=0.0)

    if Bias is None:
        base_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    else:
        base_acc = tl.load(Bias + c, mask, other=0.0).to(tl.float32)

    # All BM sibling beams in this CTA belong to the same request and share
    # weights plus any prompt tail taps (steps < 3). Accumulate shared taps once
    # in the exact same BF16-product -> FP32-sum order as causal_conv1d_update.
    tail_c = Tail + slot * stride_tail_b + c64 * stride_tail_c
    has_t0 = s64 >= 3
    has_t1 = s64 >= 2
    has_t2 = s64 >= 1
    if not has_t0:
        base_acc += tl.load(tail_c + s64 * stride_tail_t, mask, other=0.0) * w0
    if not has_t1:
        base_acc += tl.load(tail_c + (s64 + 1) * stride_tail_t, mask, other=0.0) * w1
    if not has_t2:
        base_acc += tl.load(tail_c + (s64 + 2) * stride_tail_t, mask, other=0.0) * w2

    can_append_global = APPEND_RAW and (steps < limit) & (limit <= slots) & (slot > 0) & (
        slot < num_slots
    )
    batch64 = tl.cast(batch, tl.int64)
    cap64 = tl.cast(capacity, tl.int64)
    for m in tl.static_range(BM):
        beam = beam_base + m
        if beam < width:
            row = request * width64 + beam
            dst = Out + row * CHANNELS + c
            if not tl.load(Active + request * stride_active_b64 + beam):
                tl.store(dst, 0.0, mask=mask)
            else:
                path = Ancestors + request * stride_path_b64 + beam * stride_path_w64
                acc = base_acc
                valid_conv = tl.full((), True, tl.int1)
                # Only the last three ancestors can contribute. Earlier Decode frames
                # retain their physical capacity even when selection changes the width.
                if has_t0:
                    p0 = tl.load(path + (s64 - 3) * stride_path_t64)
                    ok0 = (p0 >= 0) & (p0 < capacity)
                    valid_conv = valid_conv & ok0
                    rec0 = ((s64 - 3) * batch64 + request) * cap64 + tl.where(ok0, p0, 0).to(
                        tl.int64
                    )
                    acc += tl.load(Log + rec0 * CHANNELS + c, mask & ok0, other=0.0) * w0
                if has_t1:
                    p1 = tl.load(path + (s64 - 2) * stride_path_t64)
                    ok1 = (p1 >= 0) & (p1 < capacity)
                    valid_conv = valid_conv & ok1
                    rec1 = ((s64 - 2) * batch64 + request) * cap64 + tl.where(ok1, p1, 0).to(
                        tl.int64
                    )
                    acc += tl.load(Log + rec1 * CHANNELS + c, mask & ok1, other=0.0) * w1
                if has_t2:
                    p2 = tl.load(path + (s64 - 1) * stride_path_t64)
                    ok2 = (p2 >= 0) & (p2 < capacity)
                    valid_conv = valid_conv & ok2
                    rec2 = ((s64 - 1) * batch64 + request) * cap64 + tl.where(ok2, p2, 0).to(
                        tl.int64
                    )
                    acc += tl.load(Log + rec2 * CHANNELS + c, mask & ok2, other=0.0) * w2
                if not valid_conv:
                    tl.store(dst, float("nan"), mask=mask)
                else:
                    current = tl.load(Raw + row * stride_raw64 + c, mask, other=0.0)
                    acc += current * w3
                    tl.store(dst, (acc / (1 + tl.exp(-acc))).to(tl.bfloat16), mask=mask)
                    if APPEND_RAW:
                        if can_append_global & (beam < capacity):
                            # Match OneLA GDN's full-path validation before appending raw history.
                            valid_all = valid_conv
                            if steps > 3:
                                for t in tl.range(steps - 3, num_stages=1):
                                    anc = tl.load(path + tl.cast(t, tl.int64) * stride_path_t64)
                                    valid_all = valid_all & (anc >= 0) & (anc < capacity)
                            if valid_all:
                                target = (s64 * batch64 + request) * cap64 + beam
                                tl.store(Log + target * CHANNELS + c, current, mask=mask)


def _select_conv_tiling(rows: int, width: int, channels: int) -> tuple[int, int]:
    """Choose channel block width and sibling beams per CTA for OneLA conv1d."""
    if rows <= 64 or width < 4 or channels < 512:
        return 256, 1
    bm = 8 if rows >= 2048 and width >= 8 else 4
    return 512, bm


def onela_conv1d(
    raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tail: torch.Tensor,
    raw_history: torch.Tensor,
    ancestors: torch.Tensor,
    active: torch.Tensor,
    *,
    prompt_slots: torch.Tensor,
) -> torch.Tensor:
    """Apply depthwise convolution and SiLU to BF16 QKV rows [B * W, C].

    The native tail pool [pages, C, 3] and previous raw inputs
    [T, B, capacity, C] are read-only. Each prompt_slots[b] selects
    a non-null page in this layer's GDN group.
    The caller owns all history writes. Each ancestors[b, w, t]
    indexes a written row of raw_history[t, b] on the current branch. For
    DynamicBeamState use parent_history[:, :, 1:num_generated_tokens], which
    excludes the Prefill root. Direct parent links must be resolved first.

    Return fresh rows in request-major order. Inactive rows return zero
    without reading ancestors. An out-of-capacity index in a live window
    yields NaN for that row without reading another request's storage.
    """
    device = tail.device
    if not tail.is_cuda or any(t.device != device for t in (raw_history, ancestors, active)):
        raise ValueError("OneLA inputs must share one CUDA device")
    if (
        tail.dtype != torch.bfloat16
        or raw_history.dtype != torch.bfloat16
        or ancestors.dtype not in (torch.int32, torch.int64)
        or active.dtype != torch.bool
    ):
        raise ValueError("OneLA expects BF16 values, integer ancestors and a bool mask dtype")
    if active.ndim != 2 or raw_history.ndim != 4:
        raise ValueError("Invalid OneLA input shape")
    batch, width = active.shape
    if (
        prompt_slots.shape != (batch,)
        or prompt_slots.dtype != torch.int32
        or prompt_slots.device != device
        or not prompt_slots.is_contiguous()
    ):
        raise ValueError("Invalid OneLA convolution prompt slots")
    steps, _, capacity, channels = raw_history.shape
    if (
        min(batch, width, channels) < 1
        or (steps > 0 and capacity < 1)
        or raw_history.size(1) != batch
        or ancestors.shape != (batch, width, steps)
        or tail.ndim != 3
        or tail.size(0) < 2
        or tail.shape[1:] != (channels, 3)
    ):
        raise ValueError("Incompatible OneLA convolution shapes")
    if active.stride(1) != 1 or not raw_history.is_contiguous():
        raise ValueError("Invalid OneLA convolution strides")

    with torch.accelerator.device_index(tail.get_device()):
        return _onela_conv1d_bound(
            raw, weight, bias, tail, raw_history, ancestors, active, prompt_slots=prompt_slots
        )


def _onela_conv1d_bound(
    raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tail: torch.Tensor,
    raw_history: torch.Tensor,
    ancestors: torch.Tensor,
    active: torch.Tensor,
    *,
    prompt_slots: torch.Tensor,
    progress: torch.Tensor | None = None,
    append_raw: bool = False,
) -> torch.Tensor:
    """Check live inputs and launch with validated storage on the current device."""
    device = tail.device
    batch, width, steps = ancestors.shape
    # Bound layers reuse the entire log. Only the resolved path prefix is readable.
    slots, capacity, channels = raw_history.size(0), raw_history.size(2), raw_history.size(3)
    if (
        raw.device != device
        or weight.device != device
        or (bias is not None and bias.device != device)
    ):
        raise ValueError("OneLA inputs must share one CUDA device")
    if (
        raw.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or (bias is not None and bias.dtype != torch.bfloat16)
    ):
        raise ValueError("Invalid OneLA convolution dtype")
    if (
        raw.shape != (batch * width, channels)
        or weight.shape != (channels, 4)
        or (bias is not None and bias.shape != (channels,))
    ):
        raise ValueError("Incompatible OneLA convolution shapes")
    if raw.stride(1) != 1 or (bias is not None and not bias.is_contiguous()):
        raise ValueError("Invalid OneLA convolution strides")

    out = raw.new_empty(raw.shape)
    rows = batch * width
    block, bm = _select_conv_tiling(rows, width, channels)
    beams_per_req = triton.cdiv(width, bm)
    _onela_conv_kernel[(batch * beams_per_req, triton.cdiv(channels, block))](
        raw,
        weight,
        bias,
        tail,
        prompt_slots,
        tail.size(0),
        raw_history,
        ancestors,
        active,
        out,
        batch,
        width,
        beams_per_req,
        capacity,
        progress,
        steps,
        slots,
        raw.stride(0),
        *weight.stride(),
        *tail.stride(),
        *ancestors.stride(),
        active.stride(0),
        CHANNELS=channels,
        BLOCK=block,
        BM=bm,
        APPEND_RAW=append_raw,
        num_warps=4,
    )
    return out
