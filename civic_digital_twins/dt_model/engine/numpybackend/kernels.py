"""Shared numpy kernels for operations with no single built-in numpy equivalent.

Every other node kind the numpy backend evaluates maps onto one existing
numpy function (``np.sum``, ``np.roll``, ``np.quantile``, ...), so
``executor.py`` and ``numpy_ast.py`` each just name that function — there is
nothing to share. ``shift`` (fill-padded, unlike the single-call ``np.roll``),
``gradient``, and ``laplacian`` (finite-difference stencils honoring a
:class:`~..axes.BoundaryCondition`, sharing the ghost-padding logic in
``_ghost_pad``) are the first operations whose actual numeric logic does not
reduce to one numpy call, so that logic needs to live *somewhere* both the
interpreter (``executor.py``) and the debug codegen (``numpy_ast.py``) can
reach without duplicating it — two independent copies would drift the first
time either one got a bugfix or optimization the other didn't. This module is
that one place.

``expand_to_extent``, ``replace_axes``, ``take``, ``group_sum``,
``positions``, ``evaluation_axis``, ``to_signature`` and ``from_signature``
are shared for the same reason: the executor applies them
(the first to the operand of every axis-aware operator, the last two around
a function with a declared axis signature), and the debug codegen must
render those calls for the printed code to reproduce the evaluation.

``executor.py`` already imports ``numpy_ast`` (for trace printing), so
``numpy_ast`` importing back from ``executor`` would cycle; both instead
import from here.
"""

# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import numpy as np

from ...axes import (
    Axis,
    BoundaryCondition,
    Constant,
    Linear,
    Nearest,
    Neumann,
    Wrap,
    declared_labels,
    declared_length,
    refine_axis,
)
from ..frontend.graph import take_positions


def _align_to_domain(arr: np.ndarray, n_domain: int) -> np.ndarray:
    """Return *arr* with size-1 dimensions prepended up to *n_domain* dimensions, as a view."""
    if arr.ndim >= n_domain:
        return arr
    return arr.reshape((1,) * (n_domain - arr.ndim) + arr.shape)


def expand_to_extent(x: np.ndarray, axes: tuple[int, ...], domain_extents: tuple[int, ...]) -> np.ndarray:
    """Return *x* at full extent along the DOMAIN dimensions *axes*.

    A value stores size 1 along an axis it does not vary on. An operator that
    works along an axis (a reduction, ``shift``, ``cumulative``, ``gradient``,
    ...) needs every position of it, so such a dimension is broadcast to the
    axis's extent first, as a read-only view.

    Args:
        x: The operand. Its trailing dimensions are matched to the trailing
            DOMAIN axes, as in NumPy broadcasting: a value with fewer
            dimensions than the DOMAIN block (a 0-d constant, or a function
            output over the last axes only) is given size 1 along the axes
            it lacks first.
        axes: The dimensions to expand, as negative offsets from the end
            (as returned by :func:`~...axes.domain_axis_position`).
        domain_extents: The extent of every DOMAIN axis, in DOMAIN order.

    Returns
    -------
        *x* itself if already at full extent along *axes* and of full DOMAIN
        rank, else a read-only view of it.
    """
    n_domain = len(domain_extents)
    arr = _align_to_domain(np.asarray(x), n_domain)
    shape = list(arr.shape)
    for axis in axes:
        if shape[axis] == 1:
            shape[axis] = domain_extents[axis]
    if tuple(shape) == arr.shape:
        return arr
    return np.broadcast_to(arr, tuple(shape))


def to_signature(x: np.ndarray, axes: tuple[int, ...], n_domain: int) -> np.ndarray:
    """Return *x* with the DOMAIN dimensions *axes* last, in the order given, and its other DOMAIN dimensions removed.

    This is how a function with a declared axis signature receives an
    argument: the dimensions before the DOMAIN block (parameters, ensemble)
    stay first, followed by the axes the function declares for the argument,
    in its order.

    Args:
        x: The argument. Its trailing dimensions are matched to the trailing
            DOMAIN axes, as in :func:`expand_to_extent`.
        axes: The DOMAIN dimensions to keep, as negative offsets from the end
            (as returned by :func:`~...axes.domain_axis_position`).
        n_domain: The number of DOMAIN axes.

    Raises
    ------
    ValueError
        If a removed dimension has a size other than 1: the argument varies
        along an axis it is not declared over.
    """
    arr = _align_to_domain(np.asarray(x), n_domain)
    k = len(axes)
    arr = np.moveaxis(arr, [arr.ndim + a for a in axes], list(range(arr.ndim - k, arr.ndim)))
    lead = arr.ndim - n_domain
    removed = arr.shape[lead : arr.ndim - k]
    if any(size != 1 for size in removed):
        raise ValueError(f"the value has shape {np.shape(x)}: it varies along an axis it is not declared over")
    return arr.reshape(arr.shape[:lead] + arr.shape[arr.ndim - k :])


def from_signature(y: np.ndarray, axes: tuple[int, ...], n_domain: int) -> np.ndarray:
    """Return a function result *y* laid out on the DOMAIN block: the inverse of :func:`to_signature`.

    Args:
        y: The result: leading dimensions (parameters, ensemble), then one
            dimension per declared output axis, in the declared order.
        axes: The DOMAIN dimension of each declared output axis, as negative
            offsets from the end.
        n_domain: The number of DOMAIN axes.

    Returns
    -------
        *y* with its declared dimensions moved to their DOMAIN positions and
        size 1 along the other DOMAIN axes.

    Raises
    ------
    ValueError
        If *y* has fewer dimensions than declared output axes.
    """
    arr = np.asarray(y)
    k = len(axes)
    if arr.ndim < k:
        raise ValueError(f"the result has shape {arr.shape}, with fewer dimensions than the {k} declared output axes")
    lead = arr.ndim - k
    order = sorted(range(k), key=lambda i: axes[i])
    arr = np.moveaxis(arr, [lead + i for i in order], list(range(lead, arr.ndim)))
    shape = list(arr.shape[:lead]) + [1] * n_domain
    for j, i in enumerate(order):
        shape[lead + n_domain + axes[i]] = arr.shape[lead + j]
    return arr.reshape(shape)


def replace_axes(x: np.ndarray, sources: tuple[int, ...], targets: tuple[int, ...], n_domain: int) -> np.ndarray:
    """Move the data of *x* from the DOMAIN dimensions *sources* to *targets*, as a view.

    The dimension at ``targets[i]`` of the result is the dimension at
    ``sources[i]`` of *x*; all pairs apply at once, so a target may also be
    a source (a swap). A source that is not also a target receives a
    dimension of *x* at a target that is not also a source: *x* does not
    vary along such an axis, so that dimension has size 1.

    Args:
        x: The operand. A 0-d value is returned unchanged; a value with
            fewer dimensions than the DOMAIN block is matched to the
            trailing DOMAIN axes, as in NumPy broadcasting.
        sources: The DOMAIN dimensions to move from, as negative offsets
            from the end (as returned by :func:`~...axes.domain_axis_position`).
        targets: The DOMAIN dimensions to move to, in the same order.
        n_domain: The number of DOMAIN dimensions.
    """
    arr = np.asarray(x)
    if arr.ndim == 0:
        return arr
    arr = _align_to_domain(arr, n_domain)
    src = [n_domain + p for p in sources]
    tgt = [n_domain + p for p in targets]
    order = list(range(n_domain))
    for s, t in zip(src, tgt, strict=True):
        order[t] = s
    vacated = [s for s in src if s not in tgt]
    unused = [t for t in tgt if t not in src]
    for s, t in zip(vacated, unused, strict=True):
        order[s] = t
    lead = arr.ndim - n_domain
    return np.transpose(arr, [*range(lead), *(lead + d for d in order)])


def take(
    x: np.ndarray, codes: np.ndarray, *, axis: int, name: str, labels: tuple[str, ...] | None, n_domain: int
) -> np.ndarray:
    """Read *x* along the DOMAIN dimension *axis* at the positions *codes* name.

    The result does not vary along *axis* (size 1 there); along every other
    dimension, *x* and *codes* broadcast. A code is one of *labels* if the
    axis declares labels, an integer position otherwise
    (:func:`~..frontend.graph.take_positions`).

    Args:
        x: The table, at full extent along *axis*. Its trailing dimensions
            are matched to the trailing DOMAIN axes.
        codes: The positions to read, of size 1 along *axis*.
        axis: The DOMAIN dimension to read along, as a negative offset from
            the end (as returned by :func:`~...axes.domain_axis_position`).
        name: The name of the axis, for error messages.
        labels: The labels the axis declares, or ``None``.
        n_domain: The number of DOMAIN dimensions.

    Raises
    ------
    ValueError
        If a code is invalid for the axis or outside the table's extent.
    """
    arr = _align_to_domain(np.asarray(x), n_domain)
    positions = _align_to_domain(take_positions(codes, name, labels, arr.shape[axis]), n_domain)
    ndim = max(arr.ndim, positions.ndim)
    arr = arr.reshape((1,) * (ndim - arr.ndim) + arr.shape)
    positions = positions.reshape((1,) * (ndim - positions.ndim) + positions.shape)
    return np.take_along_axis(arr, positions, axis=ndim + axis)


def evaluation_axis(
    axis: Axis, position: int, domain_axes: Sequence[Axis], domain_extents: Sequence[int], *, operation: str
) -> tuple[int, tuple[str, ...] | None]:
    """Return the length and the labels of *axis* in an evaluation.

    The declaration of *axis* is merged with the evaluation's axis at
    *position* (a negative offset into *domain_axes*); the length is the
    evaluation's resolved one (*domain_extents*), or else the merged
    declaration's.

    Raises
    ------
    ValueError
        If the axis has no length: neither the evaluation nor a declaration
        gives one.
    """
    merged = refine_axis(domain_axes[position], axis)
    length = domain_extents[position] if domain_extents else declared_length(merged)
    if length is None:
        raise ValueError(
            f"{operation}: axis {axis.name!r} has no length in this evaluation; declare it on the axis passed "
            f"to {operation}, or on a value over the axis (e.g. type=SetType(labels=...))."
        )
    return length, declared_labels(merged)


def positions(*, axis: int, length: int, n_domain: int) -> np.ndarray:
    """Return the positions 0 to *length* - 1 along the DOMAIN dimension *axis*, size 1 along the others."""
    shape = [1] * n_domain
    shape[axis] = length
    return np.arange(length).reshape(shape)


def group_sum(
    x: np.ndarray,
    codes: np.ndarray,
    *,
    axis: int,
    over: tuple[int, ...],
    length: int,
    name: str,
    labels: tuple[str, ...] | None,
    n_domain: int,
) -> np.ndarray:
    """Add up *x* into the positions along the DOMAIN dimension *axis* that *codes* name.

    The result has size *length* along *axis* and size 1 along the
    dimensions in *over*, which are added up along; along every other
    dimension, *x* and *codes* broadcast. A position no code names gets 0.
    A code is one of *labels* if the axis declares labels, an integer
    position otherwise (:func:`~..frontend.graph.take_positions`). The sum
    has the dtype of ``numpy.sum`` over *x*.

    Args:
        x: The values, of size 1 along *axis*. Its trailing dimensions are
            matched to the trailing DOMAIN axes.
        codes: The position along *axis* of each value, of size 1 along
            *axis*.
        axis: The DOMAIN dimension receiving the sums, as a negative offset
            from the end (as returned by :func:`~...axes.domain_axis_position`).
        over: The DOMAIN dimensions to add up along, as negative offsets.
        length: The length of *axis*.
        name: The name of *axis*, for error messages.
        labels: The labels *axis* declares, or ``None``.
        n_domain: The number of DOMAIN dimensions.

    Raises
    ------
    ValueError
        If a code is invalid for the axis, or if *x* or *codes* varies
        along *axis*.
    """
    arr = _align_to_domain(np.asarray(x), n_domain)
    positions = _align_to_domain(take_positions(codes, name, labels, length, operation="group_sum"), n_domain)
    arr, positions = np.broadcast_arrays(arr, positions)
    ndim = arr.ndim
    target = ndim + axis
    if arr.shape[target] != 1:
        raise ValueError(
            f"group_sum: the values or the codes have size {arr.shape[target]} along axis {name!r}, "
            f"which they are added up into; they must not vary along it."
        )
    summed = {ndim + d for d in over}
    out_shape = tuple(length if d == target else 1 if d in summed else size for d, size in enumerate(arr.shape))
    strides = np.cumprod((1, *out_shape[:0:-1]))[::-1]
    flat = positions * strides[target]
    for d, size in enumerate(arr.shape):
        if d != target and d not in summed and size > 1:
            flat = flat + np.arange(size).reshape((size,) + (1,) * (ndim - d - 1)) * strides[d]
    out = np.zeros(int(np.prod(out_shape)), dtype=np.zeros(0, dtype=arr.dtype).sum(keepdims=True).dtype)
    np.add.at(out, np.broadcast_to(flat, arr.shape).ravel(), arr.ravel())
    return out.reshape(out_shape)


def shift(x: np.ndarray, periods: int, *, axis: int, fill_value: float) -> np.ndarray:
    """Shift *x* along *axis* by *periods*, filling exposed positions with *fill_value*.

    Args:
        x: The input array to shift.
        periods: Number of positions to shift by (may be negative).
        axis: The axis along which to shift.
        fill_value: Value used for positions exposed at the boundary.

    Returns
    -------
        Array of the same shape as *x*, with values moved by *periods*
        positions along *axis* and the exposed boundary filled.
    """
    if periods == 0:
        return x.copy()
    result = np.roll(x, periods, axis=axis)
    idx: list[slice] = [slice(None)] * x.ndim
    idx[axis] = slice(0, periods) if periods > 0 else slice(periods, None)
    result[tuple(idx)] = fill_value
    return result


def _neumann_pad(x: np.ndarray, axis: int, value: float, spacing: float) -> np.ndarray:
    """Pad *x* by one ghost cell on each side of *axis*, per a ``Neumann(value)`` boundary.

    The ghost value on each side is chosen so the central-difference
    derivative *at the border node* — ``(f[1] - ghost_left) / (2*spacing)``
    on the left, ``(ghost_right - f[-2]) / (2*spacing)`` on the right —
    equals *value* exactly, with the sign convention that *value* is the
    derivative in the direction of increasing index (so it has the *same*
    sign on both borders for a field with a genuinely constant slope):

        ghost_left  = neighbor_of_neighbor - 2 * spacing * value
        ghost_right = neighbor_of_neighbor + 2 * spacing * value

    ``value=0.0`` is the classical "reflecting" boundary on both sides
    (``ghost = neighbor_of_neighbor``, sign is irrelevant when it's zero).

    Raises
    ------
    IndexError
        If *x* has fewer than 2 points along *axis* (there is no
        "neighbor of neighbor" to anchor the ghost value to).
    """
    left_neighbor = np.take(x, [1], axis=axis)
    right_neighbor = np.take(x, [-2], axis=axis)
    offset = 2.0 * spacing * value
    return np.concatenate([left_neighbor - offset, x, right_neighbor + offset], axis=axis)


def _ghost_pad(x: np.ndarray, axis: int, spacing: float, boundary: BoundaryCondition) -> np.ndarray:
    """Pad *x* with one ghost cell on each side of *axis*, per *boundary*.

    Both :func:`gradient` and :func:`laplacian` read from this same
    ghost-padded array with a central-difference stencil, including at the
    two boundary positions — a boundary condition is really just a rule for
    filling in one value past each edge.

    Args:
        x: The input array to pad.
        axis: The axis to pad.
        spacing: Grid spacing along *axis* (only used by ``Neumann``).
        boundary: The boundary-condition policy.

    Returns
    -------
        Array shaped like *x* except *axis*, which grows by 2.
    """
    if isinstance(boundary, Neumann):
        return _neumann_pad(x, axis, boundary.value, spacing)
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (1, 1)
    if isinstance(boundary, Nearest):
        return np.pad(x, pad_width, mode="edge")
    if isinstance(boundary, Wrap):
        return np.pad(x, pad_width, mode="wrap")
    if isinstance(boundary, Linear):
        if x.shape[axis] < 2:
            # Unlike Neumann's manual indexing, np.pad's odd-reflect mode
            # doesn't error here on its own — it silently degrades to a
            # flat extrapolation instead, which would hide a genuine
            # "not enough points" mistake rather than surface it.
            raise IndexError(f"kernels: Linear boundary needs at least 2 points along axis {axis}, got {x.shape[axis]}")
        return np.pad(x, pad_width, mode="reflect", reflect_type="odd")
    if isinstance(boundary, Constant):
        return np.pad(x, pad_width, mode="constant", constant_values=boundary.value)
    raise TypeError(f"kernels: unsupported boundary condition: {boundary!r}")


def gradient(x: np.ndarray, axis: int, spacing: float, boundary: BoundaryCondition) -> np.ndarray:
    """First derivative of *x* along *axis* via central differences, respecting *boundary*.

    Args:
        x: The input array to differentiate.
        axis: The axis along which to differentiate.
        spacing: Grid spacing between samples along *axis*.
        boundary: How values just outside the array are extrapolated for
            the central-difference stencil at the boundary.

    Returns
    -------
        Array of the same shape as *x*: the discrete first derivative
        ``(x[i+1] - x[i-1]) / (2 * spacing)`` along *axis*, including at the
        two boundary positions (unlike ``np.gradient``, which falls back to
        a one-sided formula there instead of honoring *boundary*). An empty
        *x* (e.g. along an axis of length 0) gives an empty result.
    """
    if x.size == 0:
        return np.zeros(x.shape, dtype=float)
    padded = _ghost_pad(x, axis, spacing, boundary)
    n = x.shape[axis]
    left = np.take(padded, range(0, n), axis=axis)
    right = np.take(padded, range(2, n + 2), axis=axis)
    return (right - left) / (2.0 * spacing)


def _laplacian_1axis(x: np.ndarray, axis: int, spacing: float, boundary: BoundaryCondition) -> np.ndarray:
    """Second derivative of *x* along *axis* via central differences, respecting *boundary*.

    Args:
        x: The input array to differentiate.
        axis: The axis along which to compute the second derivative.
        spacing: Grid spacing between samples along *axis*.
        boundary: How values just outside the array are extrapolated for
            the central-difference stencil at the boundary.

    Returns
    -------
        Array of the same shape as *x*: the discrete second derivative
        ``(x[i-1] - 2*x[i] + x[i+1]) / spacing**2`` along *axis*. An empty
        *x* (e.g. along an axis of length 0) gives an empty result.
    """
    if x.size == 0:
        return np.zeros(x.shape, dtype=float)
    padded = _ghost_pad(x, axis, spacing, boundary)
    n = x.shape[axis]
    left = np.take(padded, range(0, n), axis=axis)
    right = np.take(padded, range(2, n + 2), axis=axis)
    return (left - 2.0 * x + right) / spacing**2


def laplacian(
    x: np.ndarray,
    axes: tuple[int, ...],
    spacings: tuple[float, ...],
    boundaries: tuple[BoundaryCondition, ...],
) -> np.ndarray:
    """Sum of second partial derivatives of *x* over *axes* (an isotropic Laplacian).

    Args:
        x: The input array to differentiate.
        axes: The axes to sum the second derivative over.
        spacings: Grid spacing for each axis in *axes*, same length and order.
        boundaries: Boundary policy for each axis in *axes*, same length and order.
    """
    result = np.zeros_like(x, dtype=float)
    for axis, spacing, boundary in zip(axes, spacings, boundaries, strict=True):
        result = result + _laplacian_1axis(x, axis, spacing, boundary)
    return result
