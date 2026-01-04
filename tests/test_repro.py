import numpy as np

from rlrs.repro import set_global_seed


def test_set_global_seed_reproducible_numpy():
    set_global_seed(123)
    first = np.random.rand(3)

    set_global_seed(123)
    second = np.random.rand(3)

    assert np.allclose(first, second)
