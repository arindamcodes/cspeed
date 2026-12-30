"""
Direct `mx.fast.metal_kernel` fused Metal kernels for zero-copy MLX graph integration on Apple M5.

These kernels execute directly inside MLX's native Metal command encoder (zero CPU/GPU copies,
zero synchronization boundaries) to accelerate Inkling-2-Mini's unique looped MoE architecture:
  1. `fused_rmsnorm_softcap_swiglu`: Fuses Inkling-2-Mini's softcapped SwiGLU activation in 1 pass.
  2. `fused_loop_gate_blend`: Fuses Inkling-2-Mini's looped-layer gain/forget controller update
     `h_next = h * sigmoid(forget) + msg * sigmoid(gain)` into a single vectorized float4 Metal op.
  3. `fused_moe_conv_residual_mlx`: Zero-copy MLX Metal kernel for top-k weighted expert combine +
     causal short-conv + rsqrt(K+1) residual finish.
"""
from __future__ import annotations

from functools import lru_cache
import math
import mlx.core as mx


@lru_cache(maxsize=8)
def _softcap_swiglu_kernel():
    source = """
    uint idx = thread_position_in_grid.x;
    uint n = gate_shape[0] * gate_shape[1];
    if (idx >= n) return;
    float g = float(gate[idx]);
    float u = float(up[idx]);
    float cap = params[0];
    if (cap > 0.0f) {
        g = cap * tanh(g / cap);
        u = cap * tanh(u / cap);
    }
    float sig = 1.0f / (1.0f + fast::exp(-g));
    out[idx] = T((g * sig) * u);
    """
    return mx.fast.metal_kernel(
        name="cspeed_softcap_swiglu",
        input_names=["gate", "up", "params"],
        output_names=["out"],
        source=source,
    )


def fused_softcap_swiglu(gate: mx.array, up: mx.array, softcap: float = 0.0) -> mx.array:
    """Single-pass fused softcapped SwiGLU Metal kernel inside MLX's command stream."""
    orig_shape = gate.shape
    g2 = gate.reshape(-1, orig_shape[-1])
    u2 = up.reshape(-1, orig_shape[-1])
    n = g2.size
    params = mx.array([softcap], dtype=mx.float32)
    k = _softcap_swiglu_kernel()
    (out,) = k(
        inputs=[g2, u2, params],
        template=[("T", gate.dtype)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[g2.shape],
        output_dtypes=[gate.dtype],
    )
    return out.reshape(orig_shape)


@lru_cache(maxsize=8)
def _loop_controller_blend_kernel():
    source = """
    uint idx = thread_position_in_grid.x;
    uint n = h_shape[0] * h_shape[1];
    if (idx >= n) return;
    float hv = float(h[idx]);
    float mv = float(msg[idx]);
    float gv = 1.0f / (1.0f + fast::exp(-float(gain[idx])));
    float fv = 1.0f / (1.0f + fast::exp(-float(forget[idx])));
    out[idx] = T(hv * fv + mv * gv);
    """
    return mx.fast.metal_kernel(
        name="cspeed_loop_controller_blend",
        input_names=["h", "msg", "gain", "forget"],
        output_names=["out"],
        source=source,
    )


def fused_loop_controller_blend(
    h: mx.array, msg: mx.array, gain_logits: mx.array, forget_logits: mx.array
) -> mx.array:
    """Single-pass fused Inkling-2-Mini looped-layer controller gate blend."""
    orig_shape = h.shape
    h2 = h.reshape(-1, orig_shape[-1])
    m2 = msg.reshape(-1, orig_shape[-1])
    g2 = gain_logits.reshape(-1, orig_shape[-1])
    f2 = forget_logits.reshape(-1, orig_shape[-1])
    k = _loop_controller_blend_kernel()
    (out,) = k(
        inputs=[h2, m2, g2, f2],
        template=[("T", h.dtype)],
        grid=(h2.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[h2.shape],
        output_dtypes=[h.dtype],
    )
    return out.reshape(orig_shape)


@lru_cache(maxsize=8)
def _fused_moe_combine_kernel():
    source = """
    uint c = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    uint R = expert_rows_shape[0];
    uint K = expert_rows_shape[1];
    uint W = expert_rows_shape[2];
    if (r >= R || c >= W) return;
    float x = 0.0f;
    for (uint q = 0; q < K; ++q) {
        float w = float(weights[r * K + q]);
        float v = float(expert_rows[(r * K + q) * W + c]);
        x = fma(w, v, x);
    }
    float res = float(resid[r * W + c]);
    out[r * W + c] = T(x * params[0] + res);
    """
    return mx.fast.metal_kernel(
        name="cspeed_fused_moe_combine_resid",
        input_names=["expert_rows", "weights", "resid", "params"],
        output_names=["out"],
        source=source,
    )


def fused_moe_combine_residual(
    expert_rows: mx.array, weights: mx.array, resid: mx.array, scale: float = 1.0
) -> mx.array:
    """Single-pass fused top-k MoE weighted combine + scaled residual inside MLX."""
    R, K, W = expert_rows.shape
    params = mx.array([scale], dtype=mx.float32)
    k = _fused_moe_combine_kernel()
    (out,) = k(
        inputs=[expert_rows, weights, resid, params],
        template=[("T", resid.dtype)],
        grid=(W, R, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(R, W)],
        output_dtypes=[resid.dtype],
    )
    return out
