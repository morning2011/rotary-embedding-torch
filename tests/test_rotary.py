import pytest
import torch

from rotary_embedding_torch import (
    RotaryEmbedding,
    apply_rotary_emb
)

from rotary_embedding_torch.rotary_embedding_torch import rotate_half
from rotary_embedding_torch.flash_attn_with_rotary import get_flash_attention_fused

# helpers

def assert_allclose(a, b, atol = 1e-3):
    assert torch.allclose(a, b, atol = atol)

def low_precision_dtypes():
    dtypes = [torch.bfloat16]
    if hasattr(torch, 'float16'):
        dtypes.append(torch.float16)
    return dtypes

def element_ulp(x, dtype):
    # per-element quantization grid step of dtype at each value's magnitude;
    # floored at the smallest normal grid step so values that round to (or
    # near) zero still get a finite, sensible noise floor
    mantissa = 7 if dtype == torch.bfloat16 else 10
    exponent = torch.floor(torch.log2(x.abs().clamp_min(2.0 ** -mantissa)))
    return 2.0 ** (exponent - mantissa)

def rotary_pair_noise(x, dtype, scale = None):
    # each rotated output mixes the two input components of its rotary pair,
    # so the input rounding noise that can reach an output is the larger grid
    # step of the pair, optionally amplified by the per-position xpos scale
    ulp = element_ulp(x, dtype)
    pair = ulp.clone()
    pair[..., 0::2] = ulp[..., 1::2]
    pair[..., 1::2] = ulp[..., 0::2]
    noise = torch.maximum(ulp, pair)
    if scale is not None:
        noise = noise * scale.unsqueeze(0).unsqueeze(0).float()
    return noise

def fp32_ideal_rotate(freqs, t_low, scale = 1., inverse = False):
    # mathematically optimal low precision result: promote the rounded input
    # to float32, rotate in float32, then round back to the caller's dtype
    x = t_low.float()
    f = -freqs.float() if inverse else freqs.float()
    s = scale.float() if torch.is_tensor(scale) else scale
    rotated = (x * f.cos() * s) + (rotate_half(x) * f.sin() * s)
    return rotated.to(t_low.dtype)

# tests

def test_basic_usage():
    rotary_emb = RotaryEmbedding(dim = 32)
    q = torch.randn(1, 8, 1024, 64)
    k = torch.randn(1, 8, 1024, 64)

    q_out = rotary_emb.rotate_queries_or_keys(q)
    k_out = rotary_emb.rotate_queries_or_keys(k)

    assert q_out.shape == q.shape
    assert k_out.shape == k.shape

def test_inverse_rotation():
    rotary_emb = RotaryEmbedding(dim = 32)
    t = torch.randn(1, 8, 1024, 64)

    rotated = rotary_emb.rotate_queries_or_keys(t)
    derotated = rotary_emb.rotate_queries_or_keys(rotated, inverse = True)

    assert_allclose(derotated, t)

    # functional api, partial rotation

    freqs = rotary_emb(torch.arange(t.shape[-2]))

    rotated = apply_rotary_emb(freqs, t, start_index = 16)
    derotated = apply_rotary_emb(freqs, rotated, start_index = 16, inverse = True)

    assert_allclose(derotated, t)

def test_inference_key_value_cache():
    rotary_emb = RotaryEmbedding(dim = 32)
    q = torch.randn(1, 8, 1, 64)
    k = torch.randn(1, 8, 1024, 64)

    q_out, k_out = rotary_emb.rotate_queries_with_cached_keys(q, k)

    assert q_out.shape == q.shape
    assert k_out.shape == k.shape

def test_axial_rotary_embeddings():
    pos_emb = RotaryEmbedding(
        dim = 16,
        freqs_for = 'pixel',
        max_freq = 256
    )

    q = torch.randn(1, 8, 64, 32, 64)
    k = torch.randn(1, 8, 64, 32, 64)

    freqs = pos_emb.get_axial_freqs(8, 64, 32)

    q_out = apply_rotary_emb(freqs, q)
    k_out = apply_rotary_emb(freqs, k)

    assert q_out.shape == q.shape
    assert k_out.shape == k.shape

def test_length_extrapolatable_rotary_embeddings():
    rotary_emb = RotaryEmbedding(
        dim = 32,
        use_xpos = True
    )

    q = torch.randn(1, 8, 1024, 64)
    k = torch.randn(1, 8, 1024, 64)

    q_out, k_out = rotary_emb.rotate_queries_and_keys(q, k)

    assert q_out.shape == q.shape
    assert k_out.shape == k.shape

def test_interpolating_sequence_positions():
    rotary_emb = RotaryEmbedding(
        dim = 32,
        interpolate_factor = 2.
    )

    freqs = rotary_emb(torch.arange(1024))
    assert freqs.shape[0] == 1024

# fused flash attention tests

@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'CUDA not available')
@pytest.mark.parametrize('seq_len', [128, 256, 1024])
@pytest.mark.parametrize('is_causal', [True, False])
@pytest.mark.parametrize('use_attn_mask', [True, False])
def test_flash_attn_with_rotary_matches_reference(seq_len, is_causal, use_attn_mask):
    flash_attn_triton = get_flash_attention_fused(force_reference = False)
    flash_attn_ref = get_flash_attention_fused(force_reference = True)

    rotary_emb = RotaryEmbedding(dim = 32)
    freqs = rotary_emb(torch.arange(seq_len)).cuda()

    q = torch.randn(1, 8, seq_len, 64).cuda()
    k = torch.randn(1, 8, seq_len, 64).cuda()
    v = torch.randn(1, 8, seq_len, 64).cuda()

    attn_mask = None
    if use_attn_mask:
        attn_mask = torch.ones(1, seq_len, dtype = torch.bool).cuda()
        # mask out the last quarter
        attn_mask[0, seq_len - (seq_len // 4):] = False

    out_triton = flash_attn_triton(
        q, k, v,
        rotary_pos_emb = freqs,
        attn_mask = attn_mask,
        is_causal = is_causal
    )
    
    out_ref = flash_attn_ref(
        q, k, v,
        rotary_pos_emb = freqs,
        attn_mask = attn_mask,
        is_causal = is_causal
    )

    assert_allclose(out_triton, out_ref)

@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'CUDA not available')
def test_mixed_position_readme():
    flash_attn_triton = get_flash_attention_fused(force_reference = False)
    flash_attn_ref = get_flash_attention_fused(force_reference = True)

    rotary_emb = RotaryEmbedding(dim = 32)
    freqs = rotary_emb(torch.arange(1024)).cuda()

    q = torch.randn(1, 8, 1026, 64).cuda()
    k = torch.randn(1, 8, 1026, 64).cuda()
    v = torch.randn(1, 8, 1026, 64).cuda()

    pos_indices = torch.arange(1024).cuda() + 2

    out_triton = flash_attn_triton(
        q, k, v,
        rotary_pos_emb = freqs,
        rotary_pos_emb_indices = pos_indices,
        is_causal = True
    )
    
    out_ref = flash_attn_ref(
        q, k, v,
        rotary_pos_emb = freqs,
        rotary_pos_emb_indices = pos_indices,
        is_causal = True
    )

    assert_allclose(out_triton, out_ref)

@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'CUDA not available')
def test_interspersed_register_tokens():
    flash_attn_triton = get_flash_attention_fused(force_reference = False)
    flash_attn_ref = get_flash_attention_fused(force_reference = True)

    seq_len = 256
    num_rotary_tokens = seq_len // 2

    rotary_emb = RotaryEmbedding(dim = 32)
    freqs = rotary_emb(torch.arange(num_rotary_tokens)).cuda()

    q = torch.randn(1, 8, seq_len, 64).cuda()
    k = torch.randn(1, 8, seq_len, 64).cuda()
    v = torch.randn(1, 8, seq_len, 64).cuda()

    # even tokens have rotary positions, odd tokens are register tokens
    pos_indices = torch.arange(0, seq_len, 2).cuda()

    out_triton = flash_attn_triton(
        q, k, v,
        rotary_pos_emb = freqs,
        rotary_pos_emb_indices = pos_indices,
        is_causal = True
    )
    
    out_ref = flash_attn_ref(
        q, k, v,
        rotary_pos_emb = freqs,
        rotary_pos_emb_indices = pos_indices,
        is_causal = True
    )

    assert_allclose(out_triton, out_ref)

@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'CUDA not available')
@pytest.mark.parametrize('seq_len', [128, 256])
@pytest.mark.parametrize('is_causal', [True, False])
def test_flash_attn_with_rotary_gqa(seq_len, is_causal):
    flash_attn_triton = get_flash_attention_fused(force_reference = False)
    flash_attn_ref = get_flash_attention_fused(force_reference = True)

    rotary_emb = RotaryEmbedding(dim = 32)
    freqs = rotary_emb(torch.arange(seq_len)).cuda()

    q_heads = 8
    kv_heads = 2

    q = torch.randn(1, q_heads, seq_len, 64).cuda()
    k = torch.randn(1, kv_heads, seq_len, 64).cuda()
    v = torch.randn(1, kv_heads, seq_len, 64).cuda()

    out_triton = flash_attn_triton(
        q, k, v,
        rotary_pos_emb = freqs,
        is_causal = is_causal
    )
    
    out_ref = flash_attn_ref(
        q, k, v,
        rotary_pos_emb = freqs,
        is_causal = is_causal
    )

    assert_allclose(out_triton, out_ref)

# low precision rotary embedding tests

@pytest.mark.parametrize('dtype', low_precision_dtypes())
def test_low_precision_positions_remain_distinguishable(dtype):
    # adjacent long-sequence positions must not collapse onto one rotation
    seq_len = 4096
    rotary_emb = RotaryEmbedding(dim = 32)

    seq = rotary_emb.get_seq_pos(seq_len, dtype = dtype)
    freqs = rotary_emb.forward(seq, seq_len = seq_len)

    assert seq.dtype == torch.float32
    assert freqs.dtype == torch.float32

    # no two adjacent positions share a full frequency vector
    assert not torch.any(torch.all(freqs[1:] == freqs[:-1], dim = -1))

    # the tail positions specifically stay unique through the whole sequence
    tail = freqs[-64:]
    assert len(torch.unique(tail, dim = 0)) == 64

@pytest.mark.parametrize('dtype', low_precision_dtypes())
def test_low_precision_rotation_matches_float32_reference(dtype):
    seq_len, dim = 4096, 32
    torch.manual_seed(0)

    rotary_emb = RotaryEmbedding(dim = dim)
    q = torch.randn(1, 4, seq_len, dim)
    q_low = q.to(dtype)

    out_low = rotary_emb.rotate_queries_or_keys(q_low)

    # reference: rotate the float32 input, then round back to the same precision
    out_ref = rotary_emb.rotate_queries_or_keys(q).to(dtype)

    # output keeps the caller's low precision type and batch layout
    assert out_low.dtype == dtype
    assert out_low.shape == q_low.shape

    # achievable optimum: float32 rotation of the already-rounded input
    freqs = rotary_emb.forward(
        rotary_emb.get_seq_pos(seq_len, dtype = dtype), seq_len = seq_len
    )
    ideal = fp32_ideal_rotate(freqs, q_low)
    assert torch.equal(out_low, ideal)

    # deviation from the float32 reference must not exceed twice the input
    # rounding noise. each output mixes the two components of its rotary pair,
    # and the final cast lands on the output grid step; the bound takes the
    # larger of the two so near-zero outputs keep a finite floor
    diff = (out_low.float() - out_ref.float()).abs()
    noise_floor = torch.maximum(rotary_pair_noise(q, dtype), element_ulp(out_ref.float(), dtype))
    assert torch.all(diff <= 2 * noise_floor)

@pytest.mark.parametrize('dtype', low_precision_dtypes())
def test_low_precision_interpolation_precision(dtype):
    seq_len, dim = 4096, 32
    torch.manual_seed(0)

    rotary_emb = RotaryEmbedding(dim = dim, interpolate_factor = 8.)
    q = torch.randn(1, 4, seq_len, dim)
    q_low = q.to(dtype)

    out_low = rotary_emb.rotate_queries_or_keys(q_low)
    out_ref = rotary_emb.rotate_queries_or_keys(q).to(dtype)

    assert out_low.dtype == dtype

    freqs = rotary_emb.forward(
        rotary_emb.get_seq_pos(seq_len, dtype = dtype), seq_len = seq_len
    )
    ideal = fp32_ideal_rotate(freqs, q_low)
    assert torch.equal(out_low, ideal)

    diff = (out_low.float() - out_ref.float()).abs()
    noise_floor = torch.maximum(rotary_pair_noise(q, dtype), element_ulp(out_ref.float(), dtype))
    assert torch.all(diff <= 2 * noise_floor)

@pytest.mark.parametrize('dtype', low_precision_dtypes())
def test_low_precision_xpos_precision(dtype):
    seq_len, dim = 4096, 32
    torch.manual_seed(0)

    rotary_emb = RotaryEmbedding(dim = dim, use_xpos = True)
    q = torch.randn(1, 4, seq_len, dim)
    k = torch.randn(1, 4, seq_len, dim)
    q_low, k_low = q.to(dtype), k.to(dtype)

    out_q, out_k = rotary_emb.rotate_queries_and_keys(q_low, k_low)
    ref_q, ref_k = rotary_emb.rotate_queries_and_keys(q, k)
    ref_q, ref_k = ref_q.to(dtype), ref_k.to(dtype)

    # callers keep their low precision type and layout
    assert out_q.dtype == dtype and out_k.dtype == dtype
    assert out_q.shape == q_low.shape and out_k.shape == k_low.shape

    seq = rotary_emb.get_seq_pos(seq_len, dtype = dtype)
    freqs = rotary_emb.forward(seq, seq_len = seq_len)
    scale = rotary_emb.get_scale(seq, seq_len = seq_len)

    assert torch.equal(out_q, fp32_ideal_rotate(freqs, q_low, scale = scale))
    assert torch.equal(out_k, fp32_ideal_rotate(freqs, k_low, scale = scale ** -1))

    # the xpos scale amplifies the input rounding noise per position; the
    # noise floor is the scale-amplified pair noise, floored at the output
    # grid step for the final cast
    for out, ref, src, sc in ((out_q, ref_q, q, scale), (out_k, ref_k, k, scale ** -1)):
        diff = (out.float() - ref.float()).abs()
        noise_floor = torch.maximum(
            rotary_pair_noise(src, dtype, scale = sc),
            element_ulp(ref.float(), dtype)
        )
        assert torch.all(diff <= 2 * noise_floor)

def test_low_precision_call_does_not_poison_float32_cache():
    seq_len, dim = 4096, 32

    # a low precision caller populates the shared cache first
    emb = RotaryEmbedding(dim = dim)
    emb.rotate_queries_or_keys(torch.randn(1, 4, seq_len, dim).to(torch.bfloat16))

    cached = emb.forward(torch.arange(seq_len), seq_len = seq_len)

    clean = RotaryEmbedding(dim = dim).forward(torch.arange(seq_len), seq_len = seq_len)

    assert torch.allclose(cached, clean, atol = 1e-6)
    # tail positions must be exact integers rather than collapsed
    assert torch.equal(cached[-4:, 0], torch.tensor([4092., 4093., 4094., 4095.]))
