"""Tests for the Lattice component."""

# pylint: disable=missing-function-docstring
# pylint: disable=wrong-import-position
# For most tests, it's quicker and cleaner to lock JAX to CPU.
import os

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import pytest

import pareto_curve_trainer.component_lattice as cl
import pareto_curve_trainer.component_utils as cu


def test_interpolate():
    z00, z01, z10, z11 = jax.random.uniform(shape=(4, 10), key=jax.random.key(495231))
    assert jnp.array_equal(cl._interpolate(0, 0, z00, z01, z10, z11), z00)
    assert jnp.array_equal(cl._interpolate(0, 1, z00, z01, z10, z11), z01)
    assert jnp.array_equal(cl._interpolate(1, 0, z00, z01, z10, z11), z10)
    assert jnp.array_equal(cl._interpolate(1, 1, z00, z01, z10, z11), z11)
    assert jnp.allclose(cl._interpolate(0.0, 0.5, z00, z01, z10, z11), (z00 + z01) / 2)
    assert jnp.allclose(cl._interpolate(1.0, 0.5, z00, z01, z10, z11), (z10 + z11) / 2)
    assert jnp.allclose(cl._interpolate(0.5, 1.0, z00, z01, z10, z11), (z01 + z11) / 2)
    assert jnp.allclose(cl._interpolate(0.5, 0.0, z00, z01, z10, z11), (z00 + z10) / 2)
    assert jnp.allclose(cl._interpolate(0.5, 0.5, z00, z01, z10, z11), (z00 + z01 + z10 + z11) / 4)


def test_monotonize_simple():
    z00, z01, z10, z11 = 1.0, 0.5, 0.6, 0.0
    up_z00, up_z01, up_z10, up_z11 = cl._monotonize_2x2(z00, z01, z10, z11, cu.Mono.UP, cu.Mono.UP)
    assert up_z00 == 0.0
    assert up_z11 == 1.0
    # The ul and lr corners should keep their existing order.
    assert up_z01 == 0.5 == z01
    assert up_z10 == 0.6 == z10


def test_monotonize_obeys_xorder():
    z00, z01, z10, z11 = jax.random.uniform(shape=(4, 10), key=jax.random.key(495230))
    for mono_y in [cu.Mono.NON_MONO, cu.Mono.UP, cu.Mono.DOWN]:
        # Mono.UP x
        xup_z00, xup_z01, xup_z10, xup_z11 = cl._monotonize_2x2(
            z00, z01, z10, z11, cu.Mono.UP, mono_y
        )
        assert jnp.all(xup_z10 >= xup_z00)
        assert jnp.all(xup_z11 >= xup_z01)
        # Mono.DOWN x
        xd_z00, xd_z01, xd_z10, xd_z11 = cl._monotonize_2x2(
            z00, z01, z10, z11, cu.Mono.DOWN, mono_y
        )
        assert jnp.all(xd_z10 <= xd_z00)
        assert jnp.all(xd_z11 <= xd_z01)


def test_monotonize_obeys_yorder():
    z00, z01, z10, z11 = jax.random.uniform(shape=(4, 10), key=jax.random.key(495230))
    for mono_x in [cu.Mono.NON_MONO, cu.Mono.UP, cu.Mono.DOWN]:
        # Mono.UP y
        yup_z00, yup_z01, yup_z10, yup_z11 = cl._monotonize_2x2(
            z00, z01, z10, z11, mono_x, cu.Mono.UP
        )
        assert jnp.all(yup_z01 >= yup_z00)
        assert jnp.all(yup_z11 >= yup_z10)
        # Mono.DOWN y
        yd_z00, yd_z01, yd_z10, yd_z11 = cl._monotonize_2x2(
            z00, z01, z10, z11, mono_x, cu.Mono.DOWN
        )
        assert jnp.all(yd_z01 <= yd_z00)
        assert jnp.all(yd_z11 <= yd_z10)


def test_merge():
    z00, z01, z10, z11 = jnp.array([[1.0, 2.0], [0.0, 2.0], [3.0, 3.0], [6.0, -1]])
    test_lattice_1 = cl.Lattice2x2(z00, z01, z10, z11)
    z00_2, z01_2, z10_2, z11_2 = jnp.array([[5.0], [-2.0], [2.0], [12]])
    test_lattice_2 = cl.Lattice2x2(z00_2, z01_2, z10_2, z11_2)
    test_lattice_merged = test_lattice_1.merge(test_lattice_2)
    z00_merged = jnp.concatenate([z00, z00_2])
    z01_merged = jnp.concatenate([z01, z01_2])
    z10_merged = jnp.concatenate([z10, z10_2])
    z11_merged = jnp.concatenate([z11, z11_2])
    expected_lattice = cl.Lattice2x2(z00_merged, z01_merged, z10_merged, z11_merged)

    assert test_lattice_merged == expected_lattice
    assert jnp.array_equal(test_lattice_merged.z00, z00_merged)
    assert jnp.array_equal(test_lattice_merged.z01, z01_merged)
    assert jnp.array_equal(test_lattice_merged.z10, z10_merged)
    assert jnp.array_equal(test_lattice_merged.z11, z11_merged)
    assert test_lattice_merged.mono_x == cu.Mono.NON_MONO
    assert test_lattice_merged.mono_y == cu.Mono.NON_MONO


def test_merge_raises():
    z00, z01, z10, z11 = jnp.array([[1.0, 2.0], [0.0, 2.0], [3.0, 3.0], [6.0, -1]])
    zs = (z00, z01, z10, z11)

    # Merge works if constraints match.
    cl.Lattice2x2(*zs, zmin=5.0).merge(cl.Lattice2x2(*zs, zmin=5.0))
    # Merge fails if a constraint doesn't match.
    with pytest.raises(AssertionError):
        cl.Lattice2x2(*zs, zmin=5.0).merge(cl.Lattice2x2(*zs, zmin=2.0))
    with pytest.raises(AssertionError):
        cl.Lattice2x2(*zs, zmax=5.0).merge(cl.Lattice2x2(*zs, zmax=2.0))
    with pytest.raises(AssertionError):
        cl.Lattice2x2(*zs, mono_x=cu.Mono.UP).merge(cl.Lattice2x2(*zs, mono_x=cu.Mono.DOWN))
    with pytest.raises(AssertionError):
        cl.Lattice2x2(*zs, mono_y=cu.Mono.UP).merge(cl.Lattice2x2(*zs, mono_y=cu.Mono.DOWN))


def test_num_rows():
    z00, z01, z10, z11 = jax.random.uniform(shape=(4, 10), key=jax.random.key(495230))
    test_lattice = cl.Lattice2x2(z00, z01, z10, z11)
    assert test_lattice.num_rows() == 10


def test_eval():
    z00, z01, z10, z11 = jax.random.uniform(shape=(4, 10), key=jax.random.key(495230))
    test_lattice = cl.Lattice2x2(z00, z01, z10, z11)
    test_lattice_2 = cl.Lattice2x2(
        z00, z01, z10, z11, zmin=-1.0, zmax=4.0, mono_x=cu.Mono.UP, mono_y=cu.Mono.DOWN
    )
    xs, ys = jax.random.uniform(shape=(2, 6), key=jax.random.key(6594))
    assert not test_lattice.constraints_equal(test_lattice_2)
    assert jnp.array_equal(test_lattice.eval(xs, ys), test_lattice_2.eval(xs, ys))

    xs = jnp.array([0, 0, 1, 1.0])
    ys = jnp.array([0, 1, 0, 1.0])
    assert jnp.array_equal(test_lattice.eval(xs, ys), jnp.stack([z00, z01, z10, z11], axis=-1))

    assert jnp.array_equal(test_lattice.eval(0.0, 0.5), (z00 + z01) / 2)
    assert jnp.array_equal(test_lattice.eval(1.0, 0.5), (z10 + z11) / 2)
    assert jnp.array_equal(test_lattice.eval(0.5, 1.0), (z01 + z11) / 2)
    assert jnp.array_equal(test_lattice.eval(0.5, 0.0), (z00 + z10) / 2)
    assert jnp.array_equal(test_lattice.eval(0.5, 0.5), (z00 + z01 + z10 + z11) / 4)


def test_perturbed():
    zmin, zmax = -1.0, 4.0
    z00, z01, z10, z11 = jax.random.uniform(
        shape=(4, 10), minval=zmin, maxval=zmax, key=jax.random.key(495230)
    )
    test_lattice = cl.Lattice2x2(z00, z01, z10, z11, zmin=-1.0, zmax=4.0, mono_x=cu.Mono.UP)
    perturbed_lattice_1 = test_lattice.perturbed(scale=0.1, key=jax.random.key(12345))
    perturbed_lattice_2 = test_lattice.perturbed(scale=0.01, key=jax.random.key(12345))
    # Perturbing doesn't change the constraints.
    assert perturbed_lattice_1.constraints_equal(test_lattice)
    assert perturbed_lattice_2.constraints_equal(test_lattice)

    # Perturbing changes the lattice.
    assert perturbed_lattice_1 != test_lattice
    assert perturbed_lattice_2 != test_lattice

    # Perturbing by a different scale results in a different lattice, even with the same key.
    assert perturbed_lattice_1 != perturbed_lattice_2


def test_randomized():
    zmin, zmax = -1.0, 4.0
    z00, z01, z10, z11 = jax.random.uniform(
        shape=(4, 10), minval=zmin, maxval=zmax, key=jax.random.key(495230)
    )
    test_lattice = cl.Lattice2x2(z00, z01, z10, z11, zmin=-1.0, zmax=4.0, mono_x=cu.Mono.UP)
    randomized_lattice = test_lattice.randomized(key=jax.random.key(12345))
    # Randomization preserves constraints.
    assert randomized_lattice.constraints_equal(test_lattice)
    # Randomization changes the lattice.
    assert randomized_lattice != test_lattice
