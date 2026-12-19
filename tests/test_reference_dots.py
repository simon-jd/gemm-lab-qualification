"""Verify independent sampled dots and failure locations against scalar indexing."""

import math
from unittest.mock import patch

import pytest
import torch

from qualification import crosscheck_reference, inputs


@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("pattern", ["random", "zeros", "cancellation"])
def test_scalar_products_match_including_tail_and_nan_padding(layout, pattern):
    shape = dict(m=5, n=19, k=1025)
    a, b = inputs(shape, pattern=pattern, layout=layout)
    reference = a.double() @ b.double()
    expected = []
    for index in range(64):
        row, column = divmod(index * 94 // 63, 19)
        expected.append([float(a[row, k]) * float(b[k, column]) for k in range(1025)])
    actual = []
    fsum = math.fsum

    def collect(values):
        actual.append(list(values))
        return fsum(actual[-1])

    with patch("qualification.math.fsum", collect):
        crosscheck_reference(a, b, reference)
    assert actual == expected
    reference[-1, -1] += 1
    with pytest.raises(AssertionError, match=r"scalar reference mismatch at \(4,18\)"):
        crosscheck_reference(a, b, reference)


def test_one_sample_and_empty_inner_dimension():
    a = torch.empty(8, 0, dtype=torch.float16)
    b = torch.empty(0, 9, dtype=torch.float16)
    expected = torch.zeros(8, 9, dtype=torch.float64)
    crosscheck_reference(a, b, expected, samples=1)
    expected[0, 0] = 1
    with pytest.raises(AssertionError, match="scalar reference mismatch"):
        crosscheck_reference(a, b, expected, samples=1)
