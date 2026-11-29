"""A trainable vectorized lattice grid for 2D feature interaction inspired by Glassbox.

See https://www.tensorflow.org/lattice/overview for the inspiration.

A Glassbox-style lattice is a multidimensional interpolated lookup table: an N^D grid of floats
(for N,D >= 2) combining N input features into a single output by using (x_1, x_2, ..., x_N) as
coordinates into the grid, identifying which grid square those coordinates land in, and then
interpolating the output value based on the floats at the corners of the grid.
This is an interpretable way to capture interactions between a small number of features, with
bounded output and with the option to enforce a monotone relationship between features
(all features or a subset) and the output.

This file only implements a 2x2 lattice. A lattice can use a finer-grained grid such as 3x3 or
4x4, or could incorporate more features (2^D) to support wider interactions. Both N and D must be
kept small to be useful for pareto_curve_trainer, because pareto_curve_trainer scales poorly with
the number of parameters and a lattice has N^D parameters, which grows quickly in both N and D.
To reduce the need for larger N, lattices often operate on the output of curves or catmaps instead
of on raw features. This is much more parameter-efficient, especially on a feature with a very
non-uniform distribution that would've required large N to reasonably capture.

We might implement a general lattice eventually. (2^3 or 2^4 lattices might be valuable for
features with important interactions, and 2^5, 3^2, 3^3, 4^2, or 5^2 are small enough to train.)
The current blocker is implementing monotonicity enforcement that doesn't skew the lattice.
For any given lattice and set of grid floats, there are multiple monotone ways those grid floats
could be arranged. Of those arrangements, I prefer the arrangement that mimics the
pre-monotonization order as much as possible. For example:
|.5 .2|
|.9 .6|
when monotonized mono-up from left-->right and bottom-->top should become:
|.5 .9|               |.6 .9|
|.2 .6|  rather than  |.2 .5|
because the first solution avoids unnecessarily swapping the upper-left and lower-right corners.
A simple approach such as "sort each dimension one by one" would instead swap those corners.
In other cases, the outcome might also differ depending on which dimension we sort first.
I've solved this problem for the 2x2 case but not for higher N or D.

Note that a 2x2 lattice with inputs x,y is equivalent to axy + bx + cy + d.
(a,b,c,d are not the corners of the lattice, but they can be computed from those corners.)
Intuitively, we could just learn those multipliers instead of fussing with lattices, or we could
even just learn curve1(x) * curve2(y) and trust the curves to learn any necessary linear shifts to
mimic that format. So... why use a lattice? The reason is that the lattice formulation supports
bounded outputs and monotonicity. Imposing those constraints is much more challenging in a linear
model or a product of curves.
(Intuitively we could enforce monotonicity on the curve-product format by forcing both curves to be
nonnegative and monotone in the desired direction, but that's actually overly restrictive.
A product of two positive mono-up curves can capture a synergistic relationship, where the output
grows faster as the curves increase together, but can't capture a diminishing-returns relationship
where d/dx decreases with y and d/dy decreases with x. It's possible to capture that relationship
with a product of curves, but it requires making one of the curves negative and mono-up and the
other curve positive and mono-down. This makes it very hard to choose constraint parameters ahead
of time, because you need different constraints to enable a saturating vs synergistic relationship.
A lattice solves this problem.)
"""

from dataclasses import dataclass
from typing import Self

import jax
import jax.numpy as jnp

import pareto_curve_trainer.component_utils as cu
from pareto_curve_trainer.component_utils import Mono


def _interpolate(x, y, z00, z01, z10, z11) -> jnp.ndarray:
    x_inv = 1 - x
    y_inv = 1 - y
    ll = x_inv * y_inv * z00
    ul = x_inv * y * z01
    lr = x * y_inv * z10
    ur = x * y * z11
    return ll + ul + lr + ur


def _upmonotonize_2x2_x(z00, z01, z10, z11):
    return (
        jnp.minimum(z00, z10),
        jnp.minimum(z01, z11),
        jnp.maximum(z00, z10),
        jnp.maximum(z01, z11),
    )


def _upmonotonize_2x2_y(z00, z01, z10, z11):
    return (
        jnp.minimum(z00, z01),
        jnp.maximum(z00, z01),
        jnp.minimum(z10, z11),
        jnp.maximum(z10, z10),
    )


def _upmonotonize_2x2(z00, z01, z10, z11):
    # Sort each row's z's against each other.
    sorted_zs = jnp.sort(jnp.stack([z00, z01, z10, z11], axis=-1))
    sorted_z00, sorted_zmidlow, sorted_zmidhigh, sorted_z11 = jnp.unstack(sorted_zs, axis=-1)
    # The lowest always goes in the lower left and the highest always goes in the upper right.
    # The middle two should be ordered in the same order as z01 and z10 are.
    ul_higher = z01 >= z10
    sorted_z01 = jnp.where(ul_higher, sorted_zmidhigh, sorted_zmidlow)
    sorted_z10 = jnp.where(ul_higher, sorted_zmidlow, sorted_zmidhigh)
    return sorted_z00, sorted_z01, sorted_z10, sorted_z11


# Can we treat mono down as a twist on mono up?
def _monotonize_2x2(
    z00: jnp.ndarray,
    z01: jnp.ndarray,
    z10: jnp.ndarray,
    z11: jnp.ndarray,
    mono_x: Mono,
    mono_y: Mono,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Enforce the slated monotonicity. Keep any order that doesn't violate monotonicity.

    Monotonicity doesn't fully order lattice z's. Even if we impose monotonicity on both axes,
    there's always a pair of opposite corners that are valid in either order. In that case, this
    function preserves the pre-monotonization order of those corners."""
    if mono_x is Mono.NON_MONO and mono_y is Mono.NON_MONO:
        return z00, z01, z10, z11

    if mono_x is Mono.NON_MONO:
        # Order along y.
        if mono_y is Mono.UP:
            return _upmonotonize_2x2_y(z00, z01, z10, z11)
        if mono_y is Mono.DOWN:
            return tuple(-z for z in _upmonotonize_2x2_y(-z00, -z01, -z10, -z11))

    if mono_y is Mono.NON_MONO:
        # Order along x.
        if mono_x is Mono.UP:
            return _upmonotonize_2x2_x(z00, z01, z10, z11)
        # X must be Mono.DOWN.
        return tuple(-z for z in _upmonotonize_2x2_x(-z00, -z01, -z10, -z11))

    # Both mono.
    if mono_x is Mono.UP:
        if mono_y is Mono.UP:
            return _upmonotonize_2x2(z00, z01, z10, z11)
        # else mono_y is Mono.DOWN, so swap the verticals and then unswap them.
        z01, z00, z11, z10 = _upmonotonize_2x2(z01, z00, z11, z10)
        return z00, z01, z10, z11

    # x is Mono.DOWN.
    if mono_y is Mono.UP:
        # Swap the horizontals and then unswap them.
        z10, z11, z00, z01 = _upmonotonize_2x2(z10, z11, z00, z01)
        return z00, z01, z10, z11

    # Both are mono.DOWN.
    return tuple(-z for z in _upmonotonize_2x2(-z00, -z01, -z10, -z11))


@jax.tree_util.register_dataclass
@dataclass
class Lattice2x2:
    """A vectorized, trainable component representing variants of a 2D lattice."""

    z00: float  # 1D floats
    z01: float  # 1D floats
    z10: float  # 1D floats
    z11: float  # 1D floats

    # Consider allowing different zmin & zmax for each row? We do that for pwlcurve and catmap,
    # but it's unclear whether there's ever an actual reason to.
    # Consider allowing different xmin, xmax, ymin, ymax instead of always 0-to-1?
    # That would be useful if we ingested raw features into a lattice, but I'm not convinced that's
    # ever best practice.
    xmin: float = jax.tree.static(default=0.0)  # Same for all rows.
    xmax: float = jax.tree.static(default=1.0)  # Same for all rows.
    ymin: float = jax.tree.static(default=0.0)  # Same for all rows.
    ymax: float = jax.tree.static(default=1.0)  # Same for all rows.
    zmin: float = jax.tree.static(default=0.0)  # Same for all rows.
    zmax: float = jax.tree.static(default=1.0)  # Same for all rows.
    mono_x: Mono = jax.tree.static(default=cu.Mono.NON_MONO)  # Same for all rows.
    mono_y: Mono = jax.tree.static(default=cu.Mono.NON_MONO)  # Same for all rows.

    def eval(self, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Interpolates the lattice on its two inputs."""
        # jax.jit optimizes this check away since the boundaries are all static.
        if self.xmin != 0 or self.xmax != 1:
            x = (x - self.xmin) / (self.xmax - self.xmin)
        if self.ymin != 0 or self.ymax != 1:
            y = (y - self.ymin) / (self.ymax - self.ymin)
        x = jnp.clip(x, min=0, max=1)
        y = jnp.clip(y, min=0, max=1)
        if jnp.ndim(x) == 0 or jnp.ndim(self.z00) == 0 or jnp.shape(self.z00) == (1,):
            # Return 1D output.
            return _interpolate(x, y, self.z00, self.z01, self.z10, self.z11)
        # Return 2D output
        return _interpolate(
            x,
            y,
            self.z00.reshape((-1, 1)),
            self.z01.reshape((-1, 1)),
            self.z10.reshape((-1, 1)),
            self.z11.reshape((-1, 1)),
        )

    def perturbed(self, scale: float, key: jax.Array) -> Self:
        """Randomly shifts each lattice corner by up to a scaled fraction of its range."""
        key_00, key_01, key_10, key_11 = jax.random.split(key, num=4)
        z00 = cu.perturb_array(self.z00, self.zmin, self.zmax, scale, key_00)
        z01 = cu.perturb_array(self.z01, self.zmin, self.zmax, scale, key_01)
        z10 = cu.perturb_array(self.z10, self.zmin, self.zmax, scale, key_10)
        z11 = cu.perturb_array(self.z11, self.zmin, self.zmax, scale, key_11)
        z00, z01, z10, z11 = _monotonize_2x2(z00, z01, z10, z11, self.mono_x, self.mono_y)
        return self.__replace__(z00=z00, z01=z01, z10=z10, z11=z11)

    def randomized(self, key: jax.Array) -> Self:
        """Returns itself with randomized corner params."""
        key_00, key_01, key_10, key_11 = jax.random.split(key, num=4)
        z00 = cu.randomize_array(self.z00, self.zmin, self.zmax, key_00)
        z01 = cu.randomize_array(self.z01, self.zmin, self.zmax, key_01)
        z10 = cu.randomize_array(self.z10, self.zmin, self.zmax, key_10)
        z11 = cu.randomize_array(self.z11, self.zmin, self.zmax, key_11)
        z00, z01, z10, z11 = _monotonize_2x2(z00, z01, z10, z11, self.mono_x, self.mono_y)
        return self.__replace__(z00=z00, z01=z01, z10=z10, z11=z11)

    def merge(self, other: Self) -> Self:
        """Concatenate this vector of lattices with another."""
        assert self.constraints_equal(other)
        return self.__replace__(
            z00=jnp.concatenate([self.z00, other.z00]),
            z01=jnp.concatenate([self.z01, other.z01]),
            z10=jnp.concatenate([self.z10, other.z10]),
            z11=jnp.concatenate([self.z11, other.z11]),
        )

    def num_rows(self) -> int:
        """Returns the number of lattices represented by this component."""
        return len(self.z00)

    def constraints_equal(self, other):
        """Check if this component's constraints match another component's."""
        return (
            self.zmin == other.zmin
            and self.zmax == other.zmax
            and self.mono_x == other.mono_x
            and self.mono_y == other.mono_y
        )

    def __eq__(self, other):
        return (
            jnp.all(self.z00 == other.z00)
            and jnp.all(self.z01 == other.z01)
            and jnp.all(self.z10 == other.z10)
            and jnp.all(self.z11 == other.z11)
            and self.constraints_equal(other)
        )
