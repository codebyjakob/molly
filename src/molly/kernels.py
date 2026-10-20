"""Int4 weight-only matmul kernels, registered as torch custom ops (compile- and graph-safe).

Packed layout of a quantized weight `W[S, N, K]` (S = steps, 1 for plain linears) with groups of
`G` input features (see `molly.quant`):

* `qweight[S, K / 2, N]` uint8, input-major so a block of outputs reads contiguous bytes and the
  tile is already in matmul orientation. Byte row `j` of a group holds input `j` in its low
  nibble and input `j + G / 2` in its high nibble: the nibbles multiply two contiguous slices
  of `x`.
* `scales`, `zeros` `[S, K / G, N]` bf16, and `W = q * scale + zero` with `q` in `0 .. 15`.

`int4_matmul` runs a fused Triton kernel for decode-sized inputs (it reads 4 bits per weight,
~4x less memory traffic than bf16) and dequantize + cuBLAS for large inputs (prefill, training),
where the GEMM is compute bound. Its backward (input gradient only; weights are frozen) is what
makes QLoRA training work.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: the torch reference path below is used
    triton = None

FUSED_MAX_M = 32  # up to this many rows the fused kernels beat dequantize + cuBLAS


def group_size(qweight: Tensor, scales: Tensor) -> int:
    return 2 * qweight.shape[-2] // scales.shape[-2]


# ------------------------------------------------------------------------------ torch reference
def dequantize_reference(qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    """Pure-torch dequantization (CPU fallback and test oracle) -> transposed weights `[S, K, N]`."""
    S, half, N = qweight.shape
    G = group_size(qweight, scales)
    q = qweight.view(S, -1, G // 2, N)
    q = torch.cat((q & 0xF, q >> 4), dim=2).float()  # [S, K/G, G, N]
    w = q * scales[:, :, None].float() + zeros[:, :, None].float()
    return w.view(S, 2 * half, N).to(scales.dtype)


# --------------------------------------------------------------------------------------- triton
if triton is not None:

    def _configs(blocks: tuple[int, ...], group_blocks: tuple[int | None, ...] = (None,)) -> list:
        return [
            triton.Config({"BN": bn} | ({"GB": gb} if gb else {}), num_warps=w, num_stages=s)
            for bn in blocks
            for gb in group_blocks
            for w in (4, 8)
            for s in (2, 3)
        ]

    # Tuned once per weight shape and GPU; `cache_results` keeps the choice on disk across runs.
    @triton.autotune(configs=_configs((32, 64), (1, 2, 4)), key=["N", "K"], cache_results=True)
    @triton.jit
    def _int4_gemv_kernel(
        x_ptr, q_ptr, s_ptr, z_ptr, y_ptr, N, K, stride_xs,
        G: tl.constexpr, BN: tl.constexpr, GB: tl.constexpr,
    ):  # fmt: skip
        """One input row (`M == 1`), `BN` outputs of step `program_id(1)` per program. Tiles of
        `GB` groups accumulate element-wise and are reduced once at the end, so the K loop is
        pure streaming (no cross-thread reductions, no split-K partial sums)."""
        pid_n, pid_s = tl.program_id(0), tl.program_id(1)
        rn = pid_n * BN + tl.arange(0, BN)
        rj = tl.arange(0, GB * (G // 2))  # half-group rows of GB consecutive groups
        grp = rj // (G // 2)
        n_ok = rn < N
        x_ptr += pid_s * stride_xs + grp * G + rj % (G // 2)
        q_ptr += pid_s * (K // 2) * N + rj[:, None] * N + rn[None, :]
        sz = pid_s * (K // G) * N + grp[:, None] * N + rn[None, :]
        acc = tl.zeros((GB * (G // 2), BN), dtype=tl.float32)
        for g0 in range(0, K // G, GB):
            g_ok = (g0 + grp) < K // G
            ok = g_ok[:, None] & n_ok[None, :]
            xl = tl.load(x_ptr + g0 * G, mask=g_ok, other=0.0).to(tl.float32)[:, None]
            xh = tl.load(x_ptr + g0 * G + G // 2, mask=g_ok, other=0.0).to(tl.float32)[:, None]
            q = tl.load(q_ptr + g0 * (G // 2) * N, mask=ok, other=0)
            scale = tl.load(s_ptr + sz + g0 * N, mask=ok, other=0.0).to(tl.float32)
            zero = tl.load(z_ptr + sz + g0 * N, mask=ok, other=0.0).to(tl.float32)
            acc += ((q & 0xF).to(tl.float32) * xl + (q >> 4).to(tl.float32) * xh) * scale + (xl + xh) * zero
        tl.store(y_ptr + pid_s * N + rn, tl.sum(acc, 0).to(y_ptr.dtype.element_ty), mask=n_ok)

    @triton.autotune(configs=_configs((32, 64, 128)), key=["N", "K", "BM"], cache_results=True)
    @triton.jit
    def _int4_gemm_kernel(
        x_ptr, q_ptr, s_ptr, z_ptr, y_ptr, M, N, K, stride_xs, stride_xm,
        G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    ):  # fmt: skip
        """A few input rows (`M <= 32`): tensor-core dots on the raw nibbles, with the group's
        scale / zero applied afterwards: sum_k x_k (q_k s + z) = s (x . q) + z sum_k x_k."""
        pid_n, pid_m, pid_s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rj = tl.arange(0, G // 2)
        m_ok, n_ok = rm < M, rn < N
        x_ptrs = x_ptr + pid_s * stride_xs + rm[:, None] * stride_xm + rj[None, :]
        q_ptrs = q_ptr + pid_s * (K // 2) * N + rj[:, None] * N + rn[None, :]
        s_ptrs = s_ptr + pid_s * (K // G) * N + rn
        z_ptrs = z_ptr + pid_s * (K // G) * N + rn
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(K // G):
            xl = tl.load(x_ptrs, mask=m_ok[:, None], other=0.0)
            xh = tl.load(x_ptrs + G // 2, mask=m_ok[:, None], other=0.0)
            q = tl.load(q_ptrs, mask=n_ok[None, :], other=0)
            dot = tl.dot(xl, (q & 0xF).to(xl.dtype))  # nibbles are exact in bf16 / fp16
            dot = tl.dot(xh, (q >> 4).to(xl.dtype), dot)
            xsum = tl.sum(xl.to(tl.float32) + xh.to(tl.float32), axis=1)
            scale = tl.load(s_ptrs, mask=n_ok, other=0.0).to(tl.float32)
            zero = tl.load(z_ptrs, mask=n_ok, other=0.0).to(tl.float32)
            acc += dot * scale[None, :] + xsum[:, None] * zero[None, :]
            x_ptrs += G
            q_ptrs += (G // 2) * N
            s_ptrs += N
            z_ptrs += N
        y_ptrs = y_ptr + (pid_s * M + rm[:, None]) * N + rn[None, :]
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])

    @triton.jit
    def _int4_dequant_kernel(q_ptr, s_ptr, z_ptr, w_ptr, N, K, G: tl.constexpr, BN: tl.constexpr):
        pid_n, g, pid_s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        rn = pid_n * BN + tl.arange(0, BN)
        rj = tl.arange(0, G // 2)
        n_ok = rn < N
        rows = pid_s * (K // 2) * N + (g * (G // 2) + rj[:, None]) * N + rn[None, :]
        q = tl.load(q_ptr + rows, mask=n_ok[None, :], other=0)
        sz = pid_s * (K // G) * N + g * N + rn
        scale = tl.load(s_ptr + sz, mask=n_ok, other=0.0).to(tl.float32)[None, :]
        zero = tl.load(z_ptr + sz, mask=n_ok, other=0.0).to(tl.float32)[None, :]
        out = w_ptr + pid_s * K * N + (g * G + rj[:, None]) * N + rn[None, :]
        dtype = w_ptr.dtype.element_ty
        lo = ((q & 0xF).to(tl.float32) * scale + zero).to(dtype)
        hi = ((q >> 4).to(tl.float32) * scale + zero).to(dtype)
        tl.store(out, lo, mask=n_ok[None, :])
        tl.store(out + (G // 2) * N, hi, mask=n_ok[None, :])


def _use_triton(t: Tensor) -> bool:
    return triton is not None and t.is_cuda


# ----------------------------------------------------------------------------------- custom ops
@torch.library.custom_op("molly::int4_dequantize", mutates_args=())
def int4_dequantize(qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    """Transposed weights `W^T[S, K, N]` in the dtype of `scales`."""
    if not _use_triton(qweight):
        return dequantize_reference(qweight, scales, zeros)
    qweight, scales, zeros = qweight.contiguous(), scales.contiguous(), zeros.contiguous()
    S, half, N = qweight.shape
    K, G = 2 * half, group_size(qweight, scales)
    w = torch.empty(S, K, N, device=qweight.device, dtype=scales.dtype)
    BN = 128
    _int4_dequant_kernel[(triton.cdiv(N, BN), K // G, S)](qweight, scales, zeros, w, N, K, G=G, BN=BN)
    return w


@int4_dequantize.register_fake
def _(qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    S, half, N = qweight.shape
    return qweight.new_empty(S, 2 * half, N, dtype=scales.dtype)


def _fused_matmul(x: Tensor, qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    S, half, N = qweight.shape
    M, K = x.shape[1], 2 * half
    G = group_size(qweight, scales)
    qweight, scales, zeros = qweight.contiguous(), scales.contiguous(), zeros.contiguous()
    x = x if x.stride(-1) == 1 else x.contiguous()
    y = x.new_empty(S, M, N)
    stride_xs = 0 if x.shape[0] == 1 else x.stride(0)
    if M == 1:
        grid = lambda meta: (triton.cdiv(N, meta["BN"]), S)
        _int4_gemv_kernel[grid](x, qweight, scales, zeros, y, N, K, stride_xs, G=G)
    else:
        BM = 16 if M <= 16 else 32
        grid = lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, BM), S)
        _int4_gemm_kernel[grid](x, qweight, scales, zeros, y, M, N, K, stride_xs, x.stride(1), G=G, BM=BM)
    return y


@torch.library.custom_op("molly::int4_matmul", mutates_args=())
def int4_matmul(x: Tensor, qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    """`x[S | 1, M, K] @ W[S, N, K]^T -> [S, M, N]`; an `x` with one leading row is shared by
    every step. `x` must have the dtype of `scales` (bf16 / fp16)."""
    S, half, N = qweight.shape
    M = x.shape[1]
    if _use_triton(x) and M <= FUSED_MAX_M:
        return _fused_matmul(x, qweight, scales, zeros)
    wt = int4_dequantize(qweight, scales, zeros)  # [S, K, N]
    if x.shape[0] == S:
        return torch.bmm(x, wt)
    # Shared input: one GEMM against all steps' weights side by side.
    return (x[0] @ wt.transpose(0, 1).reshape(2 * half, S * N)).view(M, S, N).transpose(0, 1).contiguous()


@int4_matmul.register_fake
def _(x: Tensor, qweight: Tensor, scales: Tensor, zeros: Tensor) -> Tensor:
    return x.new_empty(qweight.shape[0], x.shape[1], qweight.shape[2])


def _matmul_setup(ctx, inputs, output) -> None:
    x, qweight, scales, zeros = inputs
    ctx.save_for_backward(qweight, scales, zeros)
    ctx.shared = x.shape[0] == 1 and qweight.shape[0] > 1


def _matmul_backward(ctx, grad: Tensor):
    if not ctx.needs_input_grad[0]:
        return None, None, None, None
    qweight, scales, zeros = ctx.saved_tensors
    wt = int4_dequantize(qweight, scales, zeros)  # recomputed, never stored: [S, K, N]
    if ctx.shared:  # sum over steps of grad[s] @ W[s] as a single GEMM
        S, M, N = grad.shape
        gx = grad.transpose(0, 1).reshape(M, S * N) @ wt.transpose(0, 1).reshape(-1, S * N).T
        return gx[None], None, None, None
    return torch.bmm(grad, wt.mT), None, None, None


int4_matmul.register_autograd(_matmul_backward, setup_context=_matmul_setup)
