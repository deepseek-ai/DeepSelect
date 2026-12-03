import os
import sys
import types
from typing import List, Optional, Tuple

import pytest
import torch


def _import_deep_select():
    """Import ``deep_select``, installing a stub backend module on hosts without a built extension."""
    try:
        import deep_select

        return deep_select
    except ImportError:
        backend_name = (
            "deep_select.deep_select_npu"
            if os.path.exists("/dev/davinci_manager")
            else "deep_select.deep_select_cuda"
        )
        stub = types.ModuleType(backend_name)
        stub.get_alignment_requirement = lambda: (1024, 32)
        stub.topk = lambda *args, **kwargs: None
        sys.modules[backend_name] = stub
        import deep_select

        return deep_select


deep_select = _import_deep_select()
from deep_select import interface as ds_interface  # noqa: E402


class FakeBackend:
    """CPU reference backend recording every call and writing in-place into outputs."""

    def __init__(self, alignment: Tuple[int, int] = (1024, 32)):
        self.alignment = alignment
        self.calls: List[tuple] = []

    def get_alignment_requirement(self) -> Tuple[int, int]:
        return self.alignment

    def topk(
        self,
        input: torch.Tensor,
        topk: int,
        begin: Optional[torch.Tensor],
        end: Optional[torch.Tensor],
        sorted_value: bool,
        sorted_index: bool,
        output_val: Optional[torch.Tensor],
        output_idx: torch.Tensor,
        output_idx_offset: Optional[torch.Tensor],
        idx_oob_fill_value: int,
        value_oob_fill_value: float,
        return_value: bool,
        abort_when_nan_found: bool,
    ) -> None:
        self.calls.append(
            (
                input,
                topk,
                begin,
                end,
                sorted_value,
                sorted_index,
                output_val,
                output_idx,
                output_idx_offset,
                idx_oob_fill_value,
                value_oob_fill_value,
                return_value,
                abort_when_nan_found,
            )
        )
        batch_size, vocab_size = input.shape
        for row in range(batch_size):
            row_len = int(end[row].item()) if end is not None else vocab_size
            valid = min(row_len, topk)
            offset = (
                int(output_idx_offset[row].item())
                if output_idx_offset is not None
                else 0
            )
            if valid > 0:
                vals, idxs = torch.topk(
                    input[row, :row_len].float(), k=valid, sorted=True
                )
                if sorted_index:
                    order = torch.argsort(idxs)
                    vals = vals[order]
                    idxs = idxs[order]
                output_idx[row, :valid] = (idxs + offset).to(output_idx.dtype)
                if return_value and output_val is not None:
                    output_val[row, :valid] = vals.to(output_val.dtype)
            if valid < topk:
                output_idx[row, valid:] = idx_oob_fill_value
                if return_value and output_val is not None:
                    output_val[row, valid:] = value_oob_fill_value


@pytest.fixture
def fake_backend(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(ds_interface, "_backend", backend)
    deep_select.get_stride_requirement.cache_clear()
    try:
        yield backend
    finally:
        deep_select.get_stride_requirement.cache_clear()


def _make_input(
    batch_size: int,
    vocab_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randn((batch_size, vocab_size), dtype=dtype)


# ---------------------------------------------------------------------------
# Exported alignment helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32, torch.int32, torch.int64]
)
@pytest.mark.parametrize("dim1", [1, 3, 4, 5, 8, 17, 64])
def test_empty_aligned_tensor_alignment(fake_backend, dtype, dim1):
    t = deep_select.empty_aligned_tensor(4, dim1, device="cpu", dtype=dtype)
    assert t.shape == (4, dim1)
    assert t.dtype == dtype
    assert t.device == torch.device("cpu")
    assert t.stride(1) == 1
    assert t.stride(0) >= dim1
    assert (t.stride(0) * t.element_size()) % 32 == 0
    assert t.data_ptr() % 32 == 0


def test_empty_aligned_tensor_zero_dims_and_errors(fake_backend):
    t0 = deep_select.empty_aligned_tensor(0, 5, device=torch.device("cpu"), dtype=torch.int32)
    assert t0.shape == (0, 5)
    assert t0.stride() == (8, 1)

    # dim1 == 0 must still produce a positive 32B-aligned stride(0) for both dim0 == 0 and dim0 > 0
    for dim0 in (0, 3):
        for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
            t_zero_cols = deep_select.empty_aligned_tensor(
                dim0, 0, device="cpu", dtype=dtype
            )
            assert t_zero_cols.shape == (dim0, 0)
            assert t_zero_cols.stride(0) > 0
            assert (t_zero_cols.stride(0) * t_zero_cols.element_size()) % 32 == 0
            assert t_zero_cols.stride(1) == 1

    with pytest.raises(ValueError, match="non-negative"):
        deep_select.empty_aligned_tensor(-1, 4, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="non-negative"):
        deep_select.empty_aligned_tensor(2, -4, device="cpu", dtype=torch.float32)

    with pytest.raises(ValueError, match="positive"):
        ds_interface._aligned_row_bytes(4, 4, 0)
    with pytest.raises(ValueError, match="positive"):
        ds_interface._aligned_row_bytes(4, 4, -32)


def test_alignment_not_multiple_of_itemsize_rejected(monkeypatch):
    bad_backend = FakeBackend(alignment=(1024, 30))
    monkeypatch.setattr(ds_interface, "_backend", bad_backend)
    deep_select.get_stride_requirement.cache_clear()
    try:
        with pytest.raises(ValueError, match="multiple of dtype.itemsize"):
            deep_select.empty_aligned_tensor(2, 4, device="cpu", dtype=torch.float32)

        x = _make_input(2, 64, dtype=torch.float32)
        out_val = torch.empty((2, 8), dtype=torch.float32)
        with pytest.raises(ValueError, match="multiple of dtype.itemsize"):
            deep_select.topk(x, 8, indices_type=torch.int32, output_val=out_val)
        assert len(bad_backend.calls) == 0
    finally:
        deep_select.get_stride_requirement.cache_clear()


# ---------------------------------------------------------------------------
# Happy paths & repeated buffer reuse with boundary canaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("val_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("k", [1, 5, 8, 17])
def test_preallocated_output_val_and_idx_identity(fake_backend, val_dtype, idx_dtype, k):
    x = _make_input(4, 128, dtype=val_dtype)
    out_val = deep_select.empty_aligned_tensor(4, k, device=x.device, dtype=val_dtype)
    out_idx = deep_select.empty_aligned_tensor(4, k, device=x.device, dtype=idx_dtype)

    ret_val, ret_idx = deep_select.topk(
        x, k, indices_type=idx_dtype, output_idx=out_idx, output_val=out_val
    )

    assert ret_val is out_val
    assert ret_idx is out_idx
    assert len(fake_backend.calls) == 1
    ref_val, ref_idx = torch.topk(x.float(), k=k, sorted=True)
    assert torch.equal(ret_val, ref_val.to(val_dtype))
    assert torch.equal(ret_idx, ref_idx.to(idx_dtype))


def test_reused_buffers_across_calls_preserve_ptr_and_canaries(fake_backend):
    batch_size, vocab_size, k = 3, 128, 5
    # Allocate oversized buffers with extra guard rows above/below and guard cols after aligned row width.
    val_backing = torch.full((batch_size + 2, 16), -999.0, dtype=torch.float32)
    idx_backing = torch.full((batch_size + 2, 16), -777, dtype=torch.int32)

    out_val = val_backing[1 : batch_size + 1, :k]
    out_idx = idx_backing[1 : batch_size + 1, :k]
    orig_val_ptr = out_val.data_ptr()
    orig_idx_ptr = out_idx.data_ptr()

    x = torch.arange(batch_size * vocab_size, dtype=torch.float32).reshape(
        batch_size, vocab_size
    )

    # Capture + 2 mutated-input replays
    for step in range(3):
        if step == 1:
            x.copy_(torch.flip(x, dims=[1]))
        elif step == 2:
            x.mul_(-1.0)

        ret_val, ret_idx = deep_select.topk(
            x,
            k,
            sorted=True,
            indices_type=torch.int32,
            output_idx=out_idx,
            output_val=out_val,
        )
        assert ret_val is out_val
        assert ret_idx is out_idx
        assert ret_val.data_ptr() == orig_val_ptr
        assert ret_idx.data_ptr() == orig_idx_ptr

        ref_val, ref_idx = torch.topk(x, k=k, sorted=True)
        assert torch.equal(ret_val, ref_val)
        assert torch.equal(ret_idx, ref_idx.to(torch.int32))

        # Guard rows and columns outside the aligned 8-element slice remain untouched.
        assert torch.all(val_backing[0] == -999.0)
        assert torch.all(val_backing[batch_size + 1] == -999.0)
        assert torch.all(val_backing[1 : batch_size + 1, 8:] == -999.0)
        assert torch.all(idx_backing[0] == -777)
        assert torch.all(idx_backing[batch_size + 1] == -777)
        assert torch.all(idx_backing[1 : batch_size + 1, 8:] == -777)

    assert len(fake_backend.calls) == 3


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


def test_backward_compat_omitted_outputs_and_positional_args(fake_backend):
    x = _make_input(3, 64, dtype=torch.float32)

    # Default omitted outputs
    vals, idxs = deep_select.topk(x, 5, indices_type=torch.int32)
    assert vals is not None and vals.shape == (3, 5)
    assert idxs.shape == (3, 5) and idxs.dtype == torch.int32
    assert (vals.stride(0) * vals.element_size()) % 32 == 0
    assert (idxs.stride(0) * idxs.element_size()) % 32 == 0

    # Only output_idx provided
    out_idx = deep_select.empty_aligned_tensor(3, 5, device=x.device, dtype=torch.int32)
    vals2, idxs2 = deep_select.topk(x, 5, indices_type=torch.int32, output_idx=out_idx)
    assert idxs2 is out_idx
    assert vals2 is not None and vals2.shape == (3, 5)

    # Only output_val provided
    out_val = deep_select.empty_aligned_tensor(3, 5, device=x.device, dtype=torch.float32)
    vals3, idxs3 = deep_select.topk(x, 5, indices_type=torch.int32, output_val=out_val)
    assert vals3 is out_val
    assert idxs3.shape == (3, 5)

    # return_value=False with output_val=None
    vals4, idxs4 = deep_select.topk(
        x, 5, indices_type=torch.int32, return_value=False
    )
    assert vals4 is None
    assert idxs4.shape == (3, 5)

    # All 14 legacy positional arguments remain intact
    vals5, idxs5 = deep_select.topk(
        x,
        5,
        False,
        None,
        None,
        torch.int32,
        False,
        None,
        out_idx,
        None,
        2147483647,
        float("-inf"),
        False,
        True,
    )
    assert vals5 is None
    assert idxs5 is out_idx

    # output_val is strictly keyword-only
    with pytest.raises(TypeError):
        deep_select.topk(
            x,
            5,
            False,
            None,
            None,
            torch.int32,
            False,
            None,
            out_idx,
            None,
            2147483647,
            float("-inf"),
            True,
            True,
            out_val,  # type: ignore[misc]
        )


# ---------------------------------------------------------------------------
# Validation errors & K == 1 / N == 1 edge cases
# ---------------------------------------------------------------------------


def test_output_val_with_return_value_false_raises(fake_backend):
    x = _make_input(2, 64)
    out_val = deep_select.empty_aligned_tensor(2, 4, device=x.device, dtype=x.dtype)
    with pytest.raises(ValueError, match="return_value"):
        deep_select.topk(x, 4, return_value=False, output_val=out_val)
    assert len(fake_backend.calls) == 0


@pytest.mark.parametrize("which", ["output_val", "output_idx"])
def test_validation_shape_dtype_device(fake_backend, which):
    x = _make_input(2, 64, dtype=torch.float32)
    expected_dtype = torch.float32 if which == "output_val" else torch.int32
    wrong_dtype = torch.bfloat16 if which == "output_val" else torch.int64

    # Wrong ndim / shape
    for bad in [
        torch.empty((8,), dtype=expected_dtype),
        torch.empty((2, 8, 1), dtype=expected_dtype),
        deep_select.empty_aligned_tensor(3, 8, device="cpu", dtype=expected_dtype),
        deep_select.empty_aligned_tensor(2, 4, device="cpu", dtype=expected_dtype),
    ]:
        with pytest.raises(ValueError, match="shape"):
            deep_select.topk(x, 8, indices_type=torch.int32, **{which: bad})

    # Wrong dtype
    bad_dtype_tensor = deep_select.empty_aligned_tensor(
        2, 8, device="cpu", dtype=wrong_dtype
    )
    with pytest.raises(ValueError, match="dtype"):
        deep_select.topk(x, 8, indices_type=torch.int32, **{which: bad_dtype_tensor})

    # Wrong device
    meta_tensor = torch.empty((2, 8), device="meta", dtype=expected_dtype)
    with pytest.raises(ValueError, match="device"):
        deep_select.topk(x, 8, indices_type=torch.int32, **{which: meta_tensor})

    assert len(fake_backend.calls) == 0


@pytest.mark.parametrize("which", ["output_val", "output_idx"])
def test_validation_alignment_strides_and_capacity(fake_backend, which):
    x = _make_input(2, 64, dtype=torch.float32)
    dtype = torch.float32 if which == "output_val" else torch.int32

    # Misaligned data_ptr (shifted by 1 element = 4 bytes, not 32B aligned)
    buf = torch.empty((2, 16), dtype=dtype)
    misaligned_ptr = buf[:, 1:9]
    with pytest.raises(ValueError, match="data_ptr"):
        deep_select.topk(x, 8, indices_type=torch.int32, **{which: misaligned_ptr})

    # Misaligned stride(0) when N > 1 (4 * 4 = 16 bytes, not multiple of 32)
    misaligned_stride = torch.empty((2, 4), dtype=dtype)
    with pytest.raises(ValueError, match="stride\\(0\\)"):
        deep_select.topk(x, 4, indices_type=torch.int32, **{which: misaligned_stride})

    # Misaligned stride(0) when N == 1 (matches csrc/api.cpp unconditional check_dim0_stride)
    x1 = _make_input(1, 64, dtype=torch.float32)
    misaligned_stride_n1 = torch.empty((1, 4), dtype=dtype)
    with pytest.raises(ValueError, match="stride\\(0\\)"):
        deep_select.topk(
            x1, 4, indices_type=torch.int32, **{which: misaligned_stride_n1}
        )

    # Overlapping rows when N > 1: stride(0) == 0 (broadcasted)
    expanded = torch.empty((1, 8), dtype=dtype)[:, :4].expand(2, 4)
    with pytest.raises(ValueError, match="overlapping rows"):
        deep_select.topk(x, 4, indices_type=torch.int32, **{which: expanded})

    # Overlapping rows when N > 1: 0 < stride(0) < topk even though stride(0) is 32B-aligned
    overlapping = torch.empty((24,), dtype=dtype).as_strided((2, 10), (8, 1))
    with pytest.raises(ValueError, match="overlapping rows"):
        deep_select.topk(x, 10, indices_type=torch.int32, **{which: overlapping})

    # stride(1) != 1 when topk > 1
    strided_last = torch.empty((2, 16), dtype=dtype)[:, ::2][:, :4]
    with pytest.raises(ValueError, match="stride\\(1\\)"):
        deep_select.topk(x, 4, indices_type=torch.int32, **{which: strided_last})

    # Backing storage too small for aligned tail write on last row
    short_storage = torch.empty((12,), dtype=dtype).as_strided((2, 4), (8, 1))
    with pytest.raises(ValueError, match="backing storage"):
        deep_select.topk(x, 4, indices_type=torch.int32, **{which: short_storage})

    short_n1_storage = torch.empty((4,), dtype=dtype).as_strided((1, 4), (0, 1))
    with pytest.raises(ValueError, match="backing storage"):
        deep_select.topk(x1, 4, indices_type=torch.int32, **{which: short_n1_storage})

    assert len(fake_backend.calls) == 0


def test_k_equals_1_allows_non_unit_stride1(fake_backend):
    x = _make_input(4, 64, dtype=torch.float32)
    val_backing = torch.empty((4, 16), dtype=torch.float32)
    idx_backing = torch.empty((4, 16), dtype=torch.int32)

    # stride(1) == 4 != 1, allowed because topk == 1 (matches KU_CHECK_LAST_DIM_CONTIGUOUS)
    out_val = val_backing.as_strided((4, 1), (16, 4))
    out_idx = idx_backing[:, ::4][:, :1]
    assert out_val.stride() == (16, 4)
    assert out_idx.stride() == (16, 4)

    ret_val, ret_idx = deep_select.topk(
        x, 1, indices_type=torch.int32, output_idx=out_idx, output_val=out_val
    )
    assert ret_val is out_val
    assert ret_idx is out_idx
    assert len(fake_backend.calls) == 1
    ref_val, ref_idx = torch.topk(x, k=1, sorted=True)
    assert torch.equal(ret_val, ref_val)
    assert torch.equal(ret_idx, ref_idx.to(torch.int32))


def test_n_equals_1_with_zero_stride0_and_aligned_storage_allowed(fake_backend):
    x = _make_input(1, 64, dtype=torch.float32)
    out_val = torch.empty((8,), dtype=torch.float32).as_strided((1, 4), (0, 1))
    out_idx = torch.empty((8,), dtype=torch.int32).as_strided((1, 4), (0, 1))

    ret_val, ret_idx = deep_select.topk(
        x, 4, indices_type=torch.int32, output_idx=out_idx, output_val=out_val
    )
    assert ret_val is out_val
    assert ret_idx is out_idx
    assert len(fake_backend.calls) == 1


# ---------------------------------------------------------------------------
# Empty batch (N == 0)
# ---------------------------------------------------------------------------


def test_empty_batch_no_backend_launch_and_preserves_identity(fake_backend):
    x = torch.empty((0, 128), dtype=torch.float32)

    # Omitted outputs with non-32B-multiple k=4
    vals, idxs = deep_select.topk(x, 4, indices_type=torch.int32)
    assert vals is not None and vals.shape == (0, 4) and vals.dtype == torch.float32
    assert idxs.shape == (0, 4) and idxs.dtype == torch.int32
    assert len(fake_backend.calls) == 0

    # Caller-supplied buffers with stride(0) == 4 (not 32B-aligned): must NOT fail for N == 0
    out_val = torch.empty((0, 4), dtype=torch.float32)
    out_idx = torch.empty((0, 4), dtype=torch.int32)
    assert (out_val.stride(0) * out_val.element_size()) % 32 != 0
    ret_val, ret_idx = deep_select.topk(
        x, 4, indices_type=torch.int32, output_idx=out_idx, output_val=out_val
    )
    assert ret_val is out_val
    assert ret_idx is out_idx
    assert len(fake_backend.calls) == 0

    # return_value=False with N == 0
    ret_val_none, ret_idx2 = deep_select.topk(
        x, 4, indices_type=torch.int32, output_idx=out_idx, return_value=False
    )
    assert ret_val_none is None
    assert ret_idx2 is out_idx
    assert len(fake_backend.calls) == 0


def test_empty_batch_still_validates_conflicts_and_metadata(fake_backend):
    x = torch.empty((0, 128), dtype=torch.float32)
    out_val = torch.empty((0, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="return_value"):
        deep_select.topk(x, 4, return_value=False, output_val=out_val)

    with pytest.raises(ValueError, match="begin"):
        deep_select.topk(x, 4, begin=torch.empty((0,), dtype=torch.int32))

    with pytest.raises(ValueError, match="hint"):
        deep_select.topk(x, 4, hint=torch.empty((0,), dtype=torch.int32))

    with pytest.raises(ValueError, match="indices_type"):
        deep_select.topk(x, 4, indices_type=torch.float32)

    with pytest.raises(ValueError, match="dtype"):
        deep_select.topk(
            x, 4, output_val=torch.empty((0, 4), dtype=torch.bfloat16)
        )

    with pytest.raises(ValueError, match="shape"):
        deep_select.topk(
            x, 4, output_val=torch.empty((0, 5), dtype=torch.float32)
        )

    with pytest.raises(ValueError, match="shape"):
        deep_select.topk(
            x, 4, end=torch.empty((1,), dtype=torch.int32)
        )

    # Invalid input dtype
    with pytest.raises(ValueError, match="dtype"):
        deep_select.topk(torch.empty((0, 128), dtype=torch.float16), 4)

    # bfloat16 + sorted=True rejected even for N == 0
    with pytest.raises(ValueError, match="float32"):
        deep_select.topk(torch.empty((0, 128), dtype=torch.bfloat16), 4, sorted=True)

    # Non-contiguous end rejected for N == 0
    non_contig_end_0 = torch.zeros((4,), dtype=torch.int32)[::2][:0]
    assert non_contig_end_0.stride() == (2,)
    with pytest.raises(ValueError, match="contiguous"):
        deep_select.topk(x, 4, end=non_contig_end_0)

    # Out-of-int32 idx_oob_fill_value & invalid value_oob_fill_value rejected for N == 0
    with pytest.raises(ValueError, match="int32"):
        deep_select.topk(x, 4, idx_oob_fill_value=1 << 31)
    with pytest.raises(ValueError, match="int32"):
        deep_select.topk(x, 4, idx_oob_fill_value=-(1 << 31) - 1)
    with pytest.raises(TypeError, match="idx_oob_fill_value"):
        deep_select.topk(x, 4, idx_oob_fill_value=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="value_oob_fill_value"):
        deep_select.topk(x, 4, value_oob_fill_value=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="value_oob_fill_value"):
        deep_select.topk(x, 4, value_oob_fill_value="nan")  # type: ignore[arg-type]

    # Oversized vocab_size rejected for N == 0
    max_vocab_size = (2 * 1024 * 1024) if ds_interface._IS_ASCEND else (1 << 23)
    with pytest.raises(ValueError, match="vocab_size"):
        deep_select.topk(torch.empty((0, max_vocab_size), dtype=torch.float32), 4)

    assert len(fake_backend.calls) == 0


# ---------------------------------------------------------------------------
# Storage overlap (aliasing) checks
# ---------------------------------------------------------------------------


def test_overlap_output_val_vs_output_idx_rejected(fake_backend):
    x = _make_input(2, 64, dtype=torch.float32)

    # Identical storage via dtype view
    shared = deep_select.empty_aligned_tensor(2, 8, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x,
            8,
            indices_type=torch.int32,
            output_val=shared,
            output_idx=shared.view(torch.int32),
        )

    # Partially overlapping views from a shared byte pool (both 32B aligned)
    pool = torch.empty((256,), dtype=torch.uint8)
    out_val = pool[0:64].view(torch.float32).view(2, 8)[:, :4]
    out_idx = pool[32:96].view(torch.int32).view(2, 8)[:, :4]
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x, 4, indices_type=torch.int32, output_val=out_val, output_idx=out_idx
        )

    # Cross-dtype overlap (bfloat16 output_val vs int32 output_idx)
    x_bf16 = _make_input(2, 64, dtype=torch.bfloat16)
    out_val_bf16 = pool[0:64].view(torch.bfloat16).view(2, 16)[:, :4]
    out_idx_i32 = pool[32:96].view(torch.int32).view(2, 8)[:, :4]
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x_bf16,
            4,
            indices_type=torch.int32,
            output_val=out_val_bf16,
            output_idx=out_idx_i32,
        )

    # Cross-dtype overlap (bfloat16 output_val vs int64 output_idx)
    out_idx_i64 = pool[32:96].view(torch.int64).view(2, 4)[:, :4]
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x_bf16,
            4,
            indices_type=torch.int64,
            output_val=out_val_bf16,
            output_idx=out_idx_i64,
        )

    # Interleaved 2D rows with partial within-row overlap rejected:
    # row stride = 96B; A writes [0,64) U [96,160), B writes [32,64) U [128,160)
    interleaved_bad = torch.empty((2, 24), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x,
            10,
            indices_type=torch.int32,
            output_val=interleaved_bad[:, :10],
            output_idx=interleaved_bad[:, 8:18].view(torch.int32),
        )

    # Interleaved 2D rows shifted by 1 row (A row 1 == B row 0) rejected
    shifted_bad = torch.empty((3, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        deep_select.topk(
            x,
            4,
            indices_type=torch.int32,
            output_val=shifted_bad[0:2, :4],
            output_idx=shifted_bad[1:3, :4].view(torch.int32),
        )

    assert len(fake_backend.calls) == 0


def test_overlap_outputs_vs_inputs_rejected(fake_backend):
    # output_val overlapping input
    pool_f32 = torch.randn((2, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="input"):
        deep_select.topk(
            pool_f32, 8, indices_type=torch.int32, output_val=pool_f32[:, :8]
        )

    # output_idx overlapping input (cross-dtype view)
    with pytest.raises(ValueError, match="input"):
        deep_select.topk(
            pool_f32,
            8,
            indices_type=torch.int32,
            output_idx=pool_f32[:, :8].view(torch.int32),
        )

    # output_val overlapping end (including inside last row's 32B aligned tail)
    x = _make_input(2, 64, dtype=torch.float32)
    buf = torch.empty((2, 8), dtype=torch.float32)
    out_val = buf[:, :4]  # row 1 writes aligned [32, 64)
    end_in_tail = buf.view(torch.int32)[1, 5:7]  # bytes [52, 60) inside row 1's 32B tail
    with pytest.raises(ValueError, match="end"):
        deep_select.topk(
            x, 4, end=end_in_tail, indices_type=torch.int32, output_val=out_val
        )

    # output_idx overlapping end
    idx_buf = torch.empty((2, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="end"):
        deep_select.topk(
            x, 4, end=idx_buf[0, :2], indices_type=torch.int32, output_idx=idx_buf[:, :4]
        )

    # output_val overlapping output_idx_offset
    with pytest.raises(ValueError, match="output_idx_offset"):
        deep_select.topk(
            x,
            4,
            indices_type=torch.int32,
            output_idx_offset=buf.view(torch.int32)[0, :2],
            output_val=out_val,
        )

    # output_idx overlapping output_idx_offset
    with pytest.raises(ValueError, match="output_idx_offset"):
        deep_select.topk(
            x,
            4,
            indices_type=torch.int32,
            output_idx_offset=idx_buf[1, :2],
            output_idx=idx_buf[:, :4],
        )

    assert len(fake_backend.calls) == 0


def test_disjoint_slices_of_same_shared_pool_allowed(fake_backend):
    batch_size, k = 3, 5
    # Single flat byte pool holding output_val, output_idx, end, and output_idx_offset
    # in non-overlapping 32B-aligned slabs.
    row_stride = 8  # 32B for float32/int32
    slab_bytes = batch_size * row_stride * 4  # 96 bytes
    pool = torch.zeros((slab_bytes * 2 + 64,), dtype=torch.uint8)

    out_val = pool[0:slab_bytes].view(torch.float32).view(batch_size, row_stride)[:, :k]
    out_idx = (
        pool[slab_bytes : 2 * slab_bytes]
        .view(torch.int32)
        .view(batch_size, row_stride)[:, :k]
    )
    end = pool[2 * slab_bytes : 2 * slab_bytes + batch_size * 4].view(torch.int32)
    end.fill_(64)
    offset = pool[
        2 * slab_bytes + 32 : 2 * slab_bytes + 32 + batch_size * 4
    ].view(torch.int32)
    offset.fill_(10)

    x = _make_input(batch_size, 64, dtype=torch.float32)
    ret_val, ret_idx = deep_select.topk(
        x,
        k,
        end=end,
        indices_type=torch.int32,
        output_idx=out_idx,
        output_idx_offset=offset,
        output_val=out_val,
    )
    assert ret_val is out_val
    assert ret_idx is out_idx
    assert len(fake_backend.calls) == 1

    # Also test 2D row-slab disjoint views from the same 2D buffer
    buf2d = torch.empty((2 * batch_size, row_stride), dtype=torch.float32)
    v_slice = buf2d[:batch_size, :k]
    i_slice = buf2d[batch_size:, :k].view(torch.int32)
    ret_v2, ret_i2 = deep_select.topk(
        x, k, indices_type=torch.int32, output_idx=i_slice, output_val=v_slice
    )
    assert ret_v2 is v_slice
    assert ret_i2 is i_slice

    # Also test N == 1 horizontal disjoint slices of the same 2D buffer
    x1 = _make_input(1, 64, dtype=torch.float32)
    row_buf = torch.empty((1, 16), dtype=torch.float32)
    v1 = row_buf[:, :4]
    i1 = row_buf[:, 8:12].view(torch.int32)
    ret_v1, ret_i1 = deep_select.topk(
        x1, 4, indices_type=torch.int32, output_idx=i1, output_val=v1
    )
    assert ret_v1 is v1
    assert ret_i1 is i1

    # Also test disjoint interleaved N > 1 2D rows:
    # row stride = 64B; out_val = [0,32) U [64,96), out_idx = [32,64) U [96,128)
    x2 = _make_input(2, 64, dtype=torch.float32)
    interleaved_buf = torch.empty((2, 16), dtype=torch.float32)
    v_interleaved = interleaved_buf[:, :4]
    i_interleaved = interleaved_buf[:, 8:12].view(torch.int32)
    ret_vi, ret_ii = deep_select.topk(
        x2,
        4,
        indices_type=torch.int32,
        output_idx=i_interleaved,
        output_val=v_interleaved,
    )
    assert ret_vi is v_interleaved
    assert ret_ii is i_interleaved
    ref_v2, ref_i2 = torch.topk(x2, k=4, sorted=True)
    assert torch.equal(ret_vi, ref_v2)
    assert torch.equal(ret_ii, ref_i2.to(torch.int32))
    assert len(fake_backend.calls) == 4


def test_cuda_128b_tma_input_tail_overlap_check():
    class _CudaInputProxy:
        """Thin wrapper simulating input.is_cuda == True on a CPU-backed tensor."""

        is_cuda = True

        def __init__(self, inner: torch.Tensor):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

    # Shared 512B pool: 1-row input of 16 float32s (64B logical, 128B CUDA TMA tail [0, 128))
    pool = torch.empty((512,), dtype=torch.uint8)
    inp1 = pool[0:64].view(torch.float32).view(1, 16)
    out_in_tma_tail = pool[64:96].view(torch.float32).view(1, 8)[:, :4]  # [64, 96)
    out_after_tma_tail = pool[128:160].view(torch.float32).view(1, 8)[:, :4]  # [128, 160)

    # Without CUDA 128B rounding, [0, 64) and [64, 96) are disjoint
    ds_interface._check_no_storage_overlap(
        out_in_tma_tail, None, inp1, None, None, alignment_bytes=32
    )

    # With explicit 128B CUDA TMA alignment, [0, 128) overlaps [64, 96)
    with pytest.raises(ValueError, match="input"):
        ds_interface._check_no_storage_overlap(
            out_in_tma_tail,
            None,
            inp1,
            None,
            None,
            alignment_bytes=32,
            input_row_alignment_bytes=128,
        )

    # Same via automatic input.is_cuda branch
    with pytest.raises(ValueError, match="input"):
        ds_interface._check_no_storage_overlap(
            out_in_tma_tail,
            None,
            _CudaInputProxy(inp1),  # type: ignore[arg-type]
            None,
            None,
            alignment_bytes=32,
        )

    # Output starting at byte 128 is disjoint from the 128B TMA footprint
    ds_interface._check_no_storage_overlap(
        out_after_tma_tail,
        None,
        _CudaInputProxy(inp1),  # type: ignore[arg-type]
        None,
        None,
        alignment_bytes=32,
    )

    # Multi-row (N = 2, stride = 256B): input reads [0, 128) U [256, 384)
    inp2 = pool[0:512].view(torch.float32).view(2, 64)[:, :16]
    # Output hitting row 1's 128B TMA tail at [320, 352) is rejected
    out2_hit = pool[64:384].view(torch.float32).as_strided((2, 4), (64, 1))
    with pytest.raises(ValueError, match="input"):
        ds_interface._check_no_storage_overlap(
            out2_hit,
            None,
            _CudaInputProxy(inp2),  # type: ignore[arg-type]
            None,
            None,
            alignment_bytes=32,
        )
    # Interleaved output at [128, 160) U [384, 416) stays outside both 128B TMA rows
    out2_clean = pool[128:448].view(torch.float32).as_strided((2, 4), (64, 1))
    ds_interface._check_no_storage_overlap(
        out2_clean,
        None,
        _CudaInputProxy(inp2),  # type: ignore[arg-type]
        None,
        None,
        alignment_bytes=32,
    )

    # Standalone 64B input storage must cap TMA tail at storage_end (no cross-allocation bleed)
    standalone_inp = torch.empty((1, 16), dtype=torch.float32)
    spec = ds_interface._tensor_interval_spec(standalone_inp, row_alignment_bytes=128)
    assert spec is not None
    base, count, _, width, cap = spec
    assert count == 1
    assert width == 64
    assert cap == base + 64


def test_tensor_byte_range_handles_negative_strides():
    class _FakeStorage:
        def data_ptr(self) -> int:
            return 1000

    class _NegStrideTensor:
        ndim = 2
        shape = (3, 4)

        def numel(self) -> int:
            return 12

        def element_size(self) -> int:
            return 4

        def untyped_storage(self):
            return _FakeStorage()

        def storage_offset(self) -> int:
            return 20

        def stride(self):
            return (-8, 1)

    # base = 1000 + 20*4 = 1080; min_elem = 2 * (-8) = -16 => 1016; max_elem = 3 => 1096
    assert ds_interface._tensor_byte_range(_NegStrideTensor()) == (1016, 1096)  # type: ignore[arg-type]


def test_input_and_scalar_argument_validation(fake_backend):
    # Non-2D input
    with pytest.raises(ValueError, match="2D"):
        deep_select.topk(torch.randn((16,)), 4)

    x = _make_input(2, 64)
    # Invalid topk
    with pytest.raises(ValueError, match="topk"):
        deep_select.topk(x, 0)
    with pytest.raises(ValueError, match="topk"):
        deep_select.topk(x, 4097)
    with pytest.raises(TypeError, match="topk"):
        deep_select.topk(x, True)  # type: ignore[arg-type]

    # Conflicting sort flags
    with pytest.raises(ValueError, match="return_value"):
        deep_select.topk(x, 4, sorted=True, return_value=False)
    with pytest.raises(ValueError, match="sorted_index"):
        deep_select.topk(x, 4, sorted=True, sorted_index=True)

    # Wrong end / output_idx_offset dtype, device, or contiguity
    with pytest.raises(ValueError, match="dtype"):
        deep_select.topk(x, 4, end=torch.zeros((2,), dtype=torch.int64))
    with pytest.raises(ValueError, match="device"):
        deep_select.topk(
            x, 4, output_idx_offset=torch.empty((2,), device="meta", dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="contiguous"):
        deep_select.topk(x, 4, end=torch.zeros((4,), dtype=torch.int32)[::2])
    with pytest.raises(ValueError, match="contiguous"):
        deep_select.topk(
            x, 4, output_idx_offset=torch.zeros((4,), dtype=torch.int32)[::2]
        )

    assert len(fake_backend.calls) == 0
