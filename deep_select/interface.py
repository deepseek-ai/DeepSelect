import functools
import importlib
import numbers
import operator
import os
from typing import Optional, Tuple, Union

import torch

# Platform probe
_IS_ASCEND = os.path.exists("/dev/davinci_manager")


def _import_backend():
    name = "deep_select_npu" if _IS_ASCEND else "deep_select_cuda"
    try:
        return importlib.import_module(f".{name}", __package__)
    except ImportError as e:
        target = "ASCEND" if _IS_ASCEND else "CUDA"
        raise ImportError(
            f"DeepSelect: failed to load the backend `{__package__}.{name}`. "
            f"Build it with DEEP_SELECT_BUILD_TARGET_PLATFORM={target}."
        ) from e


_backend = _import_backend()


@functools.lru_cache(maxsize=1)
def get_stride_requirement() -> Tuple[int, int]:
    """
    Returns the stride requirement for input / output tensors, in bytes
    """
    return _backend.get_alignment_requirement()


def empty_aligned_tensor(
    dim0: int,
    dim1: int,
    device: Union[torch.device, str],
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Allocate an uninitialized 2D tensor with shape ``(dim0, dim1)``,
    ``stride(1) == 1``, and ``stride(0) * dtype.itemsize`` aligned to
    ``get_stride_requirement()[1]`` bytes.
    """
    if dim0 < 0 or dim1 < 0:
        raise ValueError(
            f"`empty_aligned_tensor` dimensions must be non-negative, got ({dim0}, {dim1})"
        )
    output_stride_requirement_bytes = get_stride_requirement()[1]
    if (
        output_stride_requirement_bytes <= 0
        or output_stride_requirement_bytes % dtype.itemsize != 0
    ):
        raise ValueError(
            f"Output stride alignment ({output_stride_requirement_bytes} bytes) "
            f"must be a positive multiple of dtype.itemsize ({dtype.itemsize})"
        )
    output_stride_requirement = output_stride_requirement_bytes // dtype.itemsize
    if dim1 == 0:
        dim1_rounded = output_stride_requirement
    else:
        dim1_rounded = (
            (dim1 + output_stride_requirement - 1)
            // output_stride_requirement
            * output_stride_requirement
        )
    return torch.empty((dim0, dim1_rounded), device=device, dtype=dtype)[:, :dim1]


def _aligned_row_bytes(num_cols: int, itemsize: int, alignment_bytes: int) -> int:
    if alignment_bytes <= 0:
        raise ValueError(f"Row alignment must be positive, got {alignment_bytes}")
    row_bytes = num_cols * itemsize
    return ((row_bytes + alignment_bytes - 1) // alignment_bytes) * alignment_bytes


def _validate_optional_1d_int32_tensor(
    tensor: Optional[torch.Tensor],
    name: str,
    batch_size: int,
    expected_device: torch.device,
) -> None:
    if tensor is None:
        return
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"`{name}` must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 1 or tensor.shape != (batch_size,):
        raise ValueError(
            f"`{name}` must have shape ({batch_size},), got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.int32:
        raise ValueError(f"`{name}` must have dtype torch.int32, got {tensor.dtype}")
    if tensor.device != expected_device:
        raise ValueError(
            f"`{name}` must be on device {expected_device}, got {tensor.device}"
        )
    if not tensor.is_contiguous() or (batch_size == 0 and tensor.stride(0) != 1):
        raise ValueError(
            f"`{name}` must be contiguous, got stride {tensor.stride()}"
        )


def _validate_output_tensor(
    tensor: torch.Tensor,
    name: str,
    batch_size: int,
    topk: int,
    expected_dtype: torch.dtype,
    expected_device: torch.device,
    alignment_bytes: Optional[int],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"`{name}` must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 2 or tensor.shape != (batch_size, topk):
        raise ValueError(
            f"`{name}` must have shape ({batch_size}, {topk}), got {tuple(tensor.shape)}"
        )
    if tensor.dtype != expected_dtype:
        raise ValueError(
            f"`{name}` must have dtype {expected_dtype}, got {tensor.dtype}"
        )
    if tensor.device != expected_device:
        raise ValueError(
            f"`{name}` must be on device {expected_device}, got {tensor.device}"
        )
    # Matches KU_CHECK_LAST_DIM_CONTIGUOUS: single-column outputs (topk == 1)
    # do not step along dim 1, so stride(1) != 1 is valid.
    if topk > 1 and tensor.stride(1) != 1:
        raise ValueError(
            f"`{name}` must have stride(1) == 1 when topk > 1, got stride {tensor.stride()}"
        )

    if batch_size == 0:
        return

    assert alignment_bytes is not None
    itemsize = tensor.element_size()
    if alignment_bytes <= 0 or alignment_bytes % itemsize != 0:
        raise ValueError(
            f"Output stride alignment ({alignment_bytes} bytes) "
            f"must be a positive multiple of dtype.itemsize ({itemsize})"
        )
    data_ptr = tensor.data_ptr()
    if data_ptr % alignment_bytes != 0:
        raise ValueError(
            f"`{name}`.data_ptr() ({hex(data_ptr)}) must be a multiple of "
            f"{alignment_bytes} bytes"
        )

    stride0 = tensor.stride(0)
    if stride0 < 0:
        raise ValueError(f"`{name}`.stride(0) must be non-negative, got {stride0}")
    # Matches csrc/api.cpp check_dim0_stride, which requires dim-0 byte stride
    # alignment unconditionally for any non-empty launch (including batch_size == 1).
    if (stride0 * itemsize) % alignment_bytes != 0:
        raise ValueError(
            f"`{name}`.stride(0) (currently {stride0} elements) must be a multiple of "
            f"{alignment_bytes} bytes ({alignment_bytes // itemsize} elements)"
        )
    if batch_size > 1 and stride0 < topk:
        raise ValueError(
            f"`{name}`.stride(0) ({stride0}) must be >= topk ({topk}) when "
            f"batch_size > 1 to avoid overlapping rows"
        )

    # Verify backing storage covers the last row's aligned store footprint.
    # CUDA sm100+ kernels issue 32-byte (STG256) vectorized stores per row, so
    # the last row requires ceil(topk * itemsize / alignment) * alignment bytes
    # rather than only topk * itemsize logical bytes.
    storage_nbytes = tensor.untyped_storage().nbytes()
    required_end_bytes = (
        (tensor.storage_offset() + (batch_size - 1) * stride0) * itemsize
        + _aligned_row_bytes(topk, itemsize, alignment_bytes)
    )
    if required_end_bytes > storage_nbytes:
        raise ValueError(
            f"`{name}` backing storage ({storage_nbytes} bytes) is too small for "
            f"aligned output writes (requires at least {required_end_bytes} bytes "
            f"from storage base)"
        )


def _tensor_byte_range(
    tensor: torch.Tensor,
    row_alignment_bytes: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    """
    Return the half-open bounding byte interval ``[start_byte, end_byte)``
    touched by ``tensor`` in its device address space, or ``None`` if
    ``tensor.numel() == 0``.
    """
    if tensor.numel() == 0:
        return None
    itemsize = tensor.element_size()
    storage = tensor.untyped_storage()
    storage_base = storage.data_ptr()
    base = storage_base + tensor.storage_offset() * itemsize

    if row_alignment_bytes is not None and tensor.ndim == 2:
        n_rows, n_cols = tensor.shape
        stride0 = tensor.stride(0)
        row_bytes = _aligned_row_bytes(n_cols, itemsize, row_alignment_bytes)
        storage_end = storage_base + storage.nbytes()
        end_byte = min(base + (n_rows - 1) * stride0 * itemsize + row_bytes, storage_end)
        return (base, end_byte)

    min_elem = 0
    max_elem = 0
    for dim_size, dim_stride in zip(tensor.shape, tensor.stride()):
        if dim_size <= 1:
            continue
        span = (dim_size - 1) * dim_stride
        if span < 0:
            min_elem += span
        else:
            max_elem += span
    return (base + min_elem * itemsize, base + (max_elem + 1) * itemsize)


def _tensor_interval_spec(
    tensor: torch.Tensor,
    row_alignment_bytes: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Return ``(base, count, stride_bytes, width_bytes, end_cap)`` describing the
    sorted, disjoint half-open byte intervals touched by ``tensor``:

        [base + i * stride_bytes, min(base + i * stride_bytes + width_bytes, end_cap))
        for i in range(count)

    Returns ``None`` if ``tensor.numel() == 0``.
    """
    if tensor.numel() == 0:
        return None

    itemsize = tensor.element_size()
    storage = tensor.untyped_storage()
    storage_base = storage.data_ptr()
    storage_end = storage_base + storage.nbytes()
    base = storage_base + tensor.storage_offset() * itemsize

    if tensor.ndim == 2:
        n_rows, n_cols = tensor.shape
        stride0 = tensor.stride(0)
        if stride0 >= 0 and (n_cols <= 1 or tensor.stride(1) == 1):
            stride0_bytes = stride0 * itemsize
            row_bytes = (
                _aligned_row_bytes(n_cols, itemsize, row_alignment_bytes)
                if row_alignment_bytes is not None
                else n_cols * itemsize
            )
            if n_rows > 1 and stride0_bytes > row_bytes:
                return (base, n_rows, stride0_bytes, row_bytes, storage_end)
            end_byte = min(
                base + (n_rows - 1) * stride0_bytes + row_bytes,
                storage_end,
            )
            return (base, 1, 0, end_byte - base, end_byte)

    byte_range = _tensor_byte_range(tensor)
    assert byte_range is not None
    lo, hi = byte_range
    return (lo, 1, 0, hi - lo, hi)


def _row_intervals_overlap(
    spec_a: Tuple[int, int, int, int, int],
    spec_b: Tuple[int, int, int, int, int],
) -> bool:
    base_a, count_a, stride_a, width_a, cap_a = spec_a
    base_b, count_b, stride_b, width_b, cap_b = spec_b
    i = 0
    j = 0
    while i < count_a and j < count_b:
        a_start = base_a + i * stride_a
        a_end = min(a_start + width_a, cap_a)
        b_start = base_b + j * stride_b
        b_end = min(b_start + width_b, cap_b)
        if a_start < b_end and b_start < a_end:
            return True
        if a_end <= b_start:
            if stride_a > 0:
                i += (b_start - a_end) // stride_a + 1
            else:
                i += 1
        else:
            if stride_b > 0:
                j += (a_start - b_end) // stride_b + 1
            else:
                j += 1
    return False


def _specs_overlap(
    spec_a: Optional[Tuple[int, int, int, int, int]],
    spec_b: Optional[Tuple[int, int, int, int, int]],
) -> bool:
    if spec_a is None or spec_b is None:
        return False
    base_a, count_a, stride_a, width_a, cap_a = spec_a
    base_b, count_b, stride_b, width_b, cap_b = spec_b
    env_a_end = min(base_a + (count_a - 1) * stride_a + width_a, cap_a)
    env_b_end = min(base_b + (count_b - 1) * stride_b + width_b, cap_b)
    if env_a_end <= base_b or env_b_end <= base_a:
        return False
    if count_a == 1 and count_b == 1:
        return True
    return _row_intervals_overlap(spec_a, spec_b)


def _check_no_storage_overlap(
    output_val: Optional[torch.Tensor],
    output_idx: Optional[torch.Tensor],
    input: torch.Tensor,
    end: Optional[torch.Tensor],
    output_idx_offset: Optional[torch.Tensor],
    alignment_bytes: int,
    input_row_alignment_bytes: Optional[int] = None,
) -> None:
    outputs = []
    if output_val is not None:
        outputs.append(
            ("output_val", output_val, _tensor_interval_spec(output_val, alignment_bytes))
        )
    if output_idx is not None:
        outputs.append(
            ("output_idx", output_idx, _tensor_interval_spec(output_idx, alignment_bytes))
        )

    if len(outputs) == 2:
        (name_a, tensor_a, spec_a), (name_b, tensor_b, spec_b) = outputs
        if tensor_a.device == tensor_b.device and _specs_overlap(spec_a, spec_b):
            raise ValueError(f"`{name_a}` and `{name_b}` must not overlap in storage")

    # On CUDA, 3D TMA input loads can read up to 128B-aligned chunks per row
    # (clamped to the backing storage end inside _tensor_interval_spec).
    if (
        input_row_alignment_bytes is None
        and input.is_cuda
        and input.ndim == 2
        and input.shape[0] > 0
        and input.shape[1] > 0
    ):
        input_row_alignment_bytes = 128

    inputs = [("input", input, input_row_alignment_bytes)]
    if end is not None:
        inputs.append(("end", end, None))
    if output_idx_offset is not None:
        inputs.append(("output_idx_offset", output_idx_offset, None))

    for in_name, in_tensor, in_row_align in inputs:
        in_spec = _tensor_interval_spec(in_tensor, in_row_align)
        for out_name, out_tensor, out_spec in outputs:
            if out_tensor.device == in_tensor.device and _specs_overlap(
                out_spec, in_spec
            ):
                raise ValueError(
                    f"`{out_name}` must not overlap `{in_name}` in storage"
                )


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
    *,
    output_val: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """
    Arguments:
        input: (b, vocab_size), dtype=torch.bfloat16/torch.float. stride(0) must be a multiple of `deep_select.get_stride_requirement()[0]` bytes, and stride(1) must be 1.
        topk: int. Select topk elements for each row.
        sorted: bool. Whether to return sorted **output_val**, in descending order. Only supported for float32 input, on both platforms. Cannot be combined with `sorted_index`.
        begin(optional): (b,), dtype=int32. CURRENTLY NOT SUPPORTED. The left(inclusive) range for input row, default is 0.
        end(optional): (b,), dtype=int32. The right(exclusive) range for input row, default is vocab_size. The stride of this tensor must be 1.
                       Note when end[i] <= topk, valid elements will be gathered at the beginning of values and indices returned. The rest of `values` will be filled with `value_oob_fill_value`, while the rest of `indices` will be filled with `idx_oob_fill_value` (won't be plused by `output_idx_offset`).
                       `end` <= `vocab_size` must be held
        indices_type: torch.dtype. The output indices dtype, only support torch.int32 and torch.int64.
                       On Ascend, bfloat16 input only supports torch.int32 while float32 input
                       supports both.
        sorted_index: bool. Whether to return sorted **output_idx**.
        hint(optional): CURRENTLY NOT SUPPORTED
        output_idx(optional): (b, topk), dtype=indices_type. Pre-allocated buffer to store output indices.
                       Its data_ptr() and stride(0) in bytes must be multiples of `deep_select.get_stride_requirement()[1]`,
                       with stride(1) == 1 when topk > 1 and no storage overlap with inputs or `output_val`.
                       Can be allocated via `deep_select.empty_aligned_tensor`.
        output_idx_offset(optional): (b,), dtype=int32. If provided, all output_idx (`idx_oob_fill_value` not included) will += output_idx_offset.
        idx_oob_fill_value: int. See comments above when end[i]-begin[i]<topk.
        value_oob_fill_value: float. Fill value for out-of-bounds value slots when end[i]-begin[i]<topk.
        return_value: bool. If False, only return indices without values to accelerate the kernel. The return value is still a Tuple, but the first element will be None.
        abort_when_nan_found: bool. When a NaN is found, if True, aborts the whole kernel; if False, writes 0x3F3F3F3F into the output. The NaN check itself is always enabled.
                The exact fallback differs by backend: on CUDA only `output_idx[batch_idx][0]` is set, and rows whose length <= topk skip the check entirely;
                on Ascend the whole `output_idx[batch_idx]` row is filled with 0x3F3F3F3F, and short rows are checked as well.
        output_val(optional, keyword-only): (b, topk), dtype=input.dtype. Pre-allocated buffer to store output values.
                Must be None when `return_value=False`. Subject to the same alignment, stride, and non-overlap requirements as `output_idx`.
                Can be allocated via `deep_select.empty_aligned_tensor`.

    Return:
        output_val: (b, topk), dtype=input.dtype (or None when `return_value=False`).
        output_idx: (b, topk), dtype=indices_type.
                    When allocated internally, the output tensors may not be contiguous if topk * sizeof(dtype) is not a multiple of `deep_select.get_stride_requirement()[1]` bytes.
                    When pre-allocated buffers are supplied, the same tensor objects are returned in place.
    """
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"`input` must be a torch.Tensor, got {type(input).__name__}")
    if input.ndim != 2:
        raise ValueError(f"`input` must be 2D, got shape {tuple(input.shape)}")
    if input.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"`input` dtype must be torch.bfloat16 or torch.float32, got {input.dtype}"
        )
    if input.shape[0] > 0xFFFFFFFF:
        raise ValueError(
            f"`input` batch size exceeds uint32 capacity, got {input.shape[0]}"
        )
    max_vocab_size = (2 * 1024 * 1024) if _IS_ASCEND else (1 << 23)
    if input.shape[1] >= max_vocab_size:
        raise ValueError(
            f"`input` vocab_size must be < {max_vocab_size}, got {input.shape[1]}"
        )
    if isinstance(topk, bool):
        raise TypeError(f"`topk` must be an int, got {type(topk).__name__}")
    try:
        topk = operator.index(topk)
    except TypeError as exc:
        raise TypeError(f"`topk` must be an int, got {type(topk).__name__}") from exc
    if topk <= 0 or topk > 4096:
        raise ValueError(f"`topk` must be in [1, 4096], got {topk}")
    if sorted and not return_value:
        raise ValueError("`return_value` must be True when `sorted` is True")
    if sorted and input.dtype == torch.bfloat16:
        raise ValueError("`sorted` is only supported for float32 input")
    if sorted and sorted_index:
        raise ValueError("`sorted` and `sorted_index` cannot be used at the same time")
    if begin is not None:
        raise ValueError("`begin` is not supported now")
    if hint is not None:
        raise ValueError("`hint` is not supported now")
    if output_val is not None and not return_value:
        raise ValueError("`output_val` must be None when `return_value` is False")
    if indices_type not in (torch.int32, torch.int64):
        raise ValueError(
            f"`indices_type` must be torch.int32 or torch.int64, got {indices_type}"
        )
    if isinstance(idx_oob_fill_value, bool):
        raise TypeError(
            f"`idx_oob_fill_value` must be an int, got {type(idx_oob_fill_value).__name__}"
        )
    try:
        idx_oob_fill_value = operator.index(idx_oob_fill_value)
    except TypeError as exc:
        raise TypeError(
            f"`idx_oob_fill_value` must be an int, got {type(idx_oob_fill_value).__name__}"
        ) from exc
    if not (-(1 << 31) <= idx_oob_fill_value < (1 << 31)):
        raise ValueError(
            f"`idx_oob_fill_value` must fit in int32, got {idx_oob_fill_value}"
        )
    if isinstance(value_oob_fill_value, bool) or not isinstance(
        value_oob_fill_value, numbers.Real
    ):
        raise TypeError(
            "`value_oob_fill_value` must be a real number, "
            f"got {type(value_oob_fill_value).__name__}"
        )
    value_oob_fill_value = float(value_oob_fill_value)

    N = input.shape[0]
    _validate_optional_1d_int32_tensor(end, "end", N, input.device)
    _validate_optional_1d_int32_tensor(
        output_idx_offset, "output_idx_offset", N, input.device
    )

    alignment_bytes = get_stride_requirement()[1] if N > 0 else None
    if output_val is not None:
        _validate_output_tensor(
            output_val,
            "output_val",
            N,
            topk,
            input.dtype,
            input.device,
            alignment_bytes,
        )
    if output_idx is not None:
        _validate_output_tensor(
            output_idx,
            "output_idx",
            N,
            topk,
            indices_type,
            input.device,
            alignment_bytes,
        )

    if N == 0:
        if output_val is None and return_value:
            output_val = empty_aligned_tensor(
                0, topk, device=input.device, dtype=input.dtype
            )
        if output_idx is None:
            output_idx = empty_aligned_tensor(
                0, topk, device=input.device, dtype=indices_type
            )
        return output_val, output_idx

    assert alignment_bytes is not None
    if output_val is not None or output_idx is not None:
        _check_no_storage_overlap(
            output_val,
            output_idx,
            input,
            end,
            output_idx_offset,
            alignment_bytes,
        )

    if output_val is None and return_value:
        output_val = empty_aligned_tensor(
            N, topk, device=input.device, dtype=input.dtype
        )
    if output_idx is None:
        output_idx = empty_aligned_tensor(
            N, topk, device=input.device, dtype=indices_type
        )

    backend_args = (
        input,
        topk,
        begin,
        end,
        sorted,
        sorted_index,
        output_val,
        output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
    )
    _backend.topk(*backend_args)
    return output_val, output_idx
