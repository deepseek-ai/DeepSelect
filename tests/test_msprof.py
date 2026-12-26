from io import StringIO
from math import isclose

from kernelkit.bench import _parse_msprof_csv


def test_msprof_large_timestamps_preserve_kernel_times_and_gaps():
    rows = StringIO(
        'Name,Start Time(us),Duration(us)\n'
        'topk_main,1734567890123456.789,1.250\n'
        'topk_tail,1734567890123458.912,0.675\n'
        'topk_main,1734567890123556.789,1.250\n'
        'topk_tail,1734567890123558.912,0.675\n'
    )
    result = _parse_msprof_csv(rows, num_tests=2)
    assert isclose(result.get_kernel_time('topk_main'), 1.250e-6)
    assert isclose(result.get_kernel_time('topk_tail'), 0.675e-6)
    assert isclose(result.get_e2e_time(['topk']), 2.798e-6)


def test_msprof_empty_trace():
    result = _parse_msprof_csv(StringIO('Name,Start Time(us),Duration(us)\n'), num_tests=2)
    assert result.get_kernel_names() == []
