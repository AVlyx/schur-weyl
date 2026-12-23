"""The thread setting, and the compiled kernels under threads.

The kernels split their work so that every output is computed in the same order whatever the
number of threads, so the results must be identical, not just close. The inputs are large
enough for the kernels to actually split them.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import schur_weyl
from schur_weyl import (
    _backend,
    apply_isotypic_proj,
    apply_inverse_schur_transform,
    apply_schur_transform,
    get_num_threads,
    set_num_threads,
)
from schur_weyl.schur_transform import _schur_transform_dense
from schur_weyl.young_orthonormal import young_orthogonal

compiled = pytest.mark.skipif(_backend.core is None, reason="compiled extension not loaded")


@pytest.fixture(autouse=True)
def restore_threads():
    previous = get_num_threads()
    yield
    set_num_threads(previous)


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_get_and_set():
    assert get_num_threads() >= 1
    set_num_threads(3)
    assert get_num_threads() == (3 if _backend.core is not None else 1)
    set_num_threads(1)
    assert get_num_threads() == 1


@pytest.mark.parametrize("bad", [0, -2, 1.5, "4", True, None])
def test_set_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        set_num_threads(bad)


def test_exported_from_the_package():
    assert schur_weyl.set_num_threads is set_num_threads
    assert schur_weyl.get_num_threads is get_num_threads


def _run(code, **env):
    result = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True, timeout=120, check=True
    )
    return result.stdout.strip(), result.stderr


@compiled
def test_environment_variable():
    code = "import schur_weyl; print(schur_weyl.get_num_threads())"
    assert _run(code, SCHUR_WEYL_NUM_THREADS="3")[0] == "3"
    out, err = _run(code, SCHUR_WEYL_NUM_THREADS="lots")
    assert int(out) >= 1 and "ignoring SCHUR_WEYL_NUM_THREADS" in err


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    return np.array_equal(a, b)


def _identical_across_threads(run):
    results = []
    for threads in (1, 2, 4, 7):
        set_num_threads(threads)
        results.append(run())
    return all(_same(results[0], other) for other in results[1:])


@compiled
def test_young_orthogonal_identical_across_threads():
    sigma = tuple(_rng().permutation(10))
    assert _identical_across_threads(lambda: young_orthogonal((4, 3, 2, 1), sigma))


@compiled
@pytest.mark.parametrize("complex_input", [False, True])
def test_isotypic_identical_across_threads(complex_input):
    tensor = _rng().normal(size=(2,) * 18)
    if complex_input:
        tensor = tensor + 1j * _rng(1).normal(size=tensor.shape)
    assert _identical_across_threads(lambda: apply_isotypic_proj(tensor, (10, 8)))
    batched = _rng(2).normal(size=(3,) * 9 + (6,))
    assert _identical_across_threads(lambda: apply_isotypic_proj(batched, (5, 3, 1)))


@compiled
@pytest.mark.parametrize("batch", [(), (5,)])
def test_schur_transform_identical_across_threads(batch):
    tensor = _rng().normal(size=(2,) * 14 + batch)
    assert _identical_across_threads(lambda: apply_schur_transform(tensor, axes=tuple(range(14))))
    assert _identical_across_threads(lambda: _schur_transform_dense.__wrapped__(3, 7))


@compiled
@pytest.mark.parametrize("d, n, batch", [(2, 14, ()), (3, 8, ()), (2, 11, (5,))])
def test_inverse_schur_transform_identical_across_threads(d, n, batch):
    blocks = apply_schur_transform(_rng().normal(size=(d,) * n + batch), axes=tuple(range(n)))
    assert _identical_across_threads(lambda: apply_inverse_schur_transform(blocks, d))


@compiled
def test_concurrent_calls_from_python_threads():
    # Calls that find the pool busy run on their own thread: all must still be right.
    set_num_threads(4)
    tensors = [_rng(seed).normal(size=(2,) * 16) for seed in range(8)]
    expected = [apply_isotypic_proj(t, (9, 7)) for t in tensors]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda t: apply_isotypic_proj(t, (9, 7)), tensors))
    assert all(np.array_equal(a, b) for a, b in zip(expected, got))


@compiled
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork() with threads is only safe to test on Linux")
def test_kernels_work_after_fork():
    # A forked child inherits a pool whose workers do not exist in it; it must build a new one
    # instead of waiting for them forever.
    code = """
import multiprocessing as mp
import numpy as np
import schur_weyl as sw

def child(queue):
    t = np.random.default_rng(0).normal(size=(2,) * 18)
    queue.put(float(np.abs(sw.apply_isotypic_proj(t, (10, 8))).sum()))

sw.set_num_threads(4)
t = np.random.default_rng(0).normal(size=(2,) * 18)
expected = float(np.abs(sw.apply_isotypic_proj(t, (10, 8))).sum())  # the pool now has workers
ctx = mp.get_context("fork")
queue = ctx.Queue()
process = ctx.Process(target=child, args=(queue,))
process.start()
got = queue.get(timeout=60)
process.join(60)
print(got == expected)
"""
    assert _run(code)[0] == "True"
