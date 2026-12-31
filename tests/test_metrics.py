# Test cases for the functions in "metrics".

import pytest
from rlvr_mini_lab.metrics.calibrations import *

def test_pass_at_k():
    """
    Test the pass@k metric.
    """

    # pass_at_k(n, c, k) = 1 - (n-c choose k) / (n choose k)
    # and n >= k, 0 <= c <= n.
    assert pass_at_k(1, 1, 1) == 1.0
    assert pass_at_k(1, 0, 1) == 0.0
    assert pass_at_k(2, 2, 1) == 1.0
    assert pass_at_k(2, 2, 2) == 1.0
    assert pass_at_k(2, 1, 2) == 1.0
    assert pass_at_k(2, 0, 2) == 0.0
    assert pass_at_k(10, 1, 3) == pytest.approx(0.3)
    assert pass_at_k(10, 2, 2) == pytest.approx(17.0/45.0)
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)