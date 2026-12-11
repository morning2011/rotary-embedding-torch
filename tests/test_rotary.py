import pytest
import torch

from rotary_embedding_torch import (
    RotaryEmbedding,
    apply_rotary_emb
)

from rotary_embedding_torch.flash_attn_with_rotary import get_flash_attention_fused

# helpers

def assert_allclose(a, b, atol = 1e-3):
    assert torch.allclose(a, b, atol = atol)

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

# position cache reuse / isolation

def test_axial_offset_does_not_pollute_sequence_freqs():
    # axial frequencies with an offset used to be written into the 1d frequency cache
    # subsequent plain sequences would then silently use shifted positions

    rotary_emb = RotaryEmbedding(dim = 16)

    rotary_emb.get_axial_freqs(16, offsets = (5,))

    after = rotary_emb(torch.arange(8), seq_len = 8)
    fresh = RotaryEmbedding(dim = 16)(torch.arange(8), seq_len = 8)

    assert torch.equal(after, fresh)

def test_axial_offset_ignores_warm_sequence_cache():
    # if a plain sequence warmed the cache first, the offset axial request used to return cached
    # (unshifted) frequencies instead of the offset ones

    rotary_emb = RotaryEmbedding(dim = 16)
    rotary_emb(torch.arange(16), seq_len = 16)

    freqs = rotary_emb.get_axial_freqs(8, offsets = (5,))
    fresh = RotaryEmbedding(dim = 16).get_axial_freqs(8, offsets = (5,))

    assert torch.equal(freqs, fresh)

def test_sequence_freqs_ignore_previous_arbitrary_positions():
    rotary_emb = RotaryEmbedding(dim = 16)
    rotary_emb(torch.arange(16), seq_len = 16)

    freqs = rotary_emb(torch.arange(8) + 100)
    fresh = RotaryEmbedding(dim = 16)(torch.arange(8) + 100)

    assert torch.equal(freqs, fresh)

def test_axial_respects_offsets_and_interpolation():
    # each axis offset and the interpolation factor must independently take effect

    plain = RotaryEmbedding(dim = 16)
    shifted = RotaryEmbedding(dim = 16)
    interpolated = RotaryEmbedding(dim = 16, interpolate_factor = 2.)

    base = plain.get_axial_freqs(8)
    offset_a = plain.get_axial_freqs(8, offsets = (3,))
    interp = interpolated.get_axial_freqs(8)

    assert not torch.equal(base, offset_a)
    assert not torch.equal(base, interp)

    # offset on one axis is equivalent to explicitly rotating that axis's positions
    expected = plain(torch.arange(8) + 3, seq_len = 8)
    assert torch.equal(offset_a, expected)

def test_repeated_calls_are_stable_across_modes():
    rotary_emb = RotaryEmbedding(dim = 16)
    t = torch.randn(1, 4, 8, 32)

    first = rotary_emb.rotate_queries_or_keys(t)

    rotary_emb.get_axial_freqs(8, offsets = (4,))
    rotary_emb(torch.arange(8) + 2)

    second = rotary_emb.rotate_queries_or_keys(t)

    fresh = RotaryEmbedding(dim = 16).rotate_queries_or_keys(t)

    assert torch.equal(first, fresh)
    assert torch.equal(second, fresh)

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
