import torch

from kernelkit.compare import check_is_bitwise_equal, check_is_bitwise_equal_comparator


def check_both(ans, ref, expected):
    result = torch.tensor(not expected)
    check_is_bitwise_equal_comparator(ans, ref, result)
    assert result.item() == expected
    assert check_is_bitwise_equal("values", ans, ref, quiet=True) == expected


def test_bitwise_float_comparisons():
    for dtype, bits in [(torch.float32, torch.int32), (torch.bfloat16, torch.int16)]:
        values = torch.tensor([[0., 1.], [2., 3.]], dtype=dtype).T
        other = values.clone()
        other[0, 0] = -0.
        check_both(values, other, False)

        nan = torch.tensor([float('nan')], dtype=dtype)
        check_both(nan, nan.clone(), True)
        other_nan = nan.clone()
        other_nan.view(bits)[0] ^= 1
        assert other_nan.isnan().all()
        check_both(nan, other_nan, False)


def test_bitwise_masks_and_indices():
    check_both(torch.tensor([True, False]), torch.tensor([True, False]), True)
    check_both(torch.tensor([0, 2]), torch.tensor([0, 3]), False)
    check_both(torch.empty(0), torch.empty(0), True)


if __name__ == '__main__':
    test_bitwise_float_comparisons()
    test_bitwise_masks_and_indices()
