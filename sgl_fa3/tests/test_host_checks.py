# Adapted from test_flash_attn_kvcache_empty_page_table (#3161) and
# test_flash_attn_kvcache_cache_batch_idx_length (#3153) in Dao-AILab/flash-attention hopper/test_flash_attn.py
import pytest
import torch


def is_hopper():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@pytest.mark.skipif(not is_hopper(), reason="SM90 only")
@pytest.mark.parametrize("page_size", [176, 256])
@pytest.mark.parametrize("page_table_view", [False, True], ids=["empty", "view"])
@pytest.mark.parametrize("cache_seqlens", [None, 0])
@pytest.mark.parametrize("num_splits", [0, 1, 3])
@pytest.mark.parametrize("causal", [False, True])
def test_empty_page_table(page_size, page_table_view, cache_seqlens, num_splits, causal):
    # A page table with no columns means no keys, even though the paged cache it indexes is allocated.
    from sgl_fa3 import flash_attn_with_kvcache

    torch.random.manual_seed(0)
    device = "cuda"
    dtype = torch.bfloat16
    batch_size, seqlen_q, nheads, d = 2, 256, 2, 128
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(4, page_size, nheads, d, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    if page_table_view:
        page_table = torch.zeros(batch_size, 4, dtype=torch.int32, device=device)[:, :0]
    else:
        page_table = torch.empty(batch_size, 0, dtype=torch.int32, device=device)
    if cache_seqlens is not None:
        cache_seqlens = torch.full((batch_size,), cache_seqlens, dtype=torch.int32, device=device)

    out, lse, *_ = flash_attn_with_kvcache(
        q, k_cache, v_cache, page_table=page_table, cache_seqlens=cache_seqlens,
        num_splits=num_splits, causal=causal, return_softmax_lse=True,
    )
    torch.cuda.synchronize()
    assert out.shape == q.shape
    assert lse.shape == (batch_size, nheads, seqlen_q)
    assert (out == 0).all().item()
    assert torch.isposinf(lse).all().item()


@pytest.mark.skipif(not is_hopper(), reason="SM90 only")
def test_cache_batch_idx_length():
    # The forward mainloops read kv_batch_idx[b] for every b < batch_size, so mha_fwd must reject a
    # cache_batch_idx whose length is not batch_size instead of reading past its end.
    from sgl_fa3 import flash_attn_with_kvcache

    device = "cuda"
    dtype = torch.bfloat16
    batch_size, seqlen_k, nheads, d = 4, 256, 2, 128
    q = torch.randn(batch_size, 1, nheads, d, device=device, dtype=dtype)
    k_cache = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    buf = torch.tensor([1, 0, 3, 2, 3], device=device, dtype=torch.int32)
    for cache_batch_idx in (buf[:2], buf):
        with pytest.raises(RuntimeError, match=r"kv_batch_idx (must have shape|dimension 0 must have size)"):
            flash_attn_with_kvcache(q, k_cache, v_cache, cache_batch_idx=cache_batch_idx)
    out = flash_attn_with_kvcache(q, k_cache, v_cache, cache_batch_idx=buf[:4])
    out = out[0] if isinstance(out, tuple) else out
    assert not out.isnan().any()
