"""Generic model evaluation."""
# SPDX-License-Identifier: Apache-2.0

import functools
import inspect
import itertools
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from ..axes import (
    DOMAIN,
    ENSEMBLE,
    PARAMETER,
    Axis,
    DomainAxis,
    SetType,
    declared_length,
    filter_by_role,
    refine_axis,
    union_axes,
)
from ..engine.frontend import graph, linearize
from ..engine.numpybackend import executor
from ..model.index import CategoricalIndex, ConditionalCategoricalIndex, GenericIndex
from ..model.model import Model
from ..model.model_variant import ModelVariant
from .axis_layout import AxisLayout
from .ensemble import AxisEnsemble
from .labeled_array import LabeledArray
from .plan import EvaluationPlan, Region, RegionGuard
from .region_execution import RegionArrayOps
from .scenario import Scenario

__all__ = ["EvaluationResult", "Evaluation"]


def _canonical_domain_order(axes: Iterable[Axis]) -> tuple[Axis, ...]:
    """Order DOMAIN axes canonically for the evaluation layout: by axis name.

    Same-name axes are merged with :func:`~..axes.refine_axis` first, so the
    layout carries every compatible type declaration (length, labels)
    whichever node declared it, and conflicting declarations raise.

    The order has to come from somewhere stable, because callers read result
    dimensions through this layout.  Deriving it from graph traversal would tie
    it to the order operands happen to appear in a formula, so commuting a
    multiplication would silently reshuffle a result's dimensions.  Axis names
    are stable identifiers the model author chose, so they order the layout.
    """
    return tuple(sorted(union_axes(tuple(axes)), key=lambda ax: ax.name))


def _resolve_domain_extents(
    domain_axes: tuple[Axis, ...],
    leaves: Iterable[tuple[graph.Node, np.ndarray]],
    links: Iterable[tuple[Axis, Axis]] = (),
) -> tuple[int, ...]:
    """Return the length of each DOMAIN axis for one evaluation, before any node runs.

    *leaves* are the array leaves of the evaluation (``array_constant`` and
    ``array_placeholder`` nodes) with their values, aligned so that their
    trailing dimensions follow *domain_axes*. *links* are the axis pairs of
    the evaluation's ``replace_axes`` nodes: the data along one axis of a
    pair becomes the data along the other, so they have one length. Linked
    axes form groups (links chain), each resolved as one axis. A value has
    size 1 along an axis it does not vary on, so the extent of each group
    is, in order of precedence:

    1. the length its axes declare (``length=``, or the number of
       ``labels=``); every leaf must agree with it;
    2. otherwise the common size other than 1 among the leaves carrying one
       of its axes (0 included: an axis may be empty);
    3. otherwise 1, if some leaf carries one of its axes.

    Raises
    ------
    ValueError
        If the leaves of a group disagree on its size or with its declared length,
        or a group has no extent: no declared length and no leaf carrying it
        (it is reached only through ``.broadcast()``, a function's declared
        output axes, ``group_sum`` or ``positions``).
    """
    n_domain = len(domain_axes)
    group = list(range(n_domain))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for src, tgt in links:
        group[root(domain_axes.index(src))] = root(domain_axes.index(tgt))
    members: dict[int, list[int]] = {}
    for i in range(n_domain):
        members.setdefault(root(i), []).append(i)

    sizes: list[dict[int, str]] = [{} for _ in domain_axes]
    carried = [False] * n_domain
    for node, value in leaves:
        own = set(node.output_axes)
        block = value.shape[value.ndim - n_domain :]
        for i, (ax, size) in enumerate(zip(domain_axes, block, strict=True)):
            if ax in own:
                carried[i] = True
            if size != 1:
                sizes[i].setdefault(size, node.name or f"n{node.id}")

    extents = [0] * n_domain
    for indices in members.values():
        axes = [domain_axes[i] for i in indices]
        linked = len(axes) > 1
        subject = (
            f"DOMAIN axes {[ax.name for ax in axes]} (linked by replace_axes, so they have one length)"
            if linked
            else f"DOMAIN axis {axes[0].name!r}"
        )
        found: dict[int, list[str]] = {}
        for i in indices:
            for size, name in sizes[i].items():
                found.setdefault(size, []).append(
                    f"{name!r} has {size} along {domain_axes[i].name!r}" if linked else f"{name!r} has {size}"
                )
        declared = {length: ax.name for ax in axes if (length := declared_length(ax)) is not None}
        if len(declared) > 1:
            # A link refines its target with the source as the operand carries
            # it, so another value may declare a different length for the source.
            listed = ", ".join(f"{name!r} declares length {length}" for length, name in declared.items())
            raise ValueError(f"{subject}: {listed}. Declare one length for all of them.")
        if declared:
            ((extent, declarer),) = declared.items()
            disagreeing = [entry for size, entries in found.items() if size != extent for entry in entries]
            if disagreeing:
                raise ValueError(f"{subject}: {declarer!r} declares length {extent}, but {', '.join(disagreeing)}.")
        elif len(found) > 1:
            listed = ", ".join(entry for entries in found.values() for entry in entries)
            raise ValueError(
                f"{subject} has different sizes in different values ({listed}). "
                f"An axis has one length per evaluation; fix the values, or use different axes."
            )
        elif found:
            extent = next(iter(found))
        elif any(carried[i] for i in indices):
            extent = 1
        else:
            name = axes[0].name
            raise ValueError(
                f"{subject} has no length: no value carries it (it is reached only "
                f"through .broadcast(), a function's declared output axes, group_sum or positions) and its "
                f"type declares none. Declare one on the axis or on the axis passed to the operator (e.g. "
                f"DomainAxis({name!r}, type=SetType(labels=...)) or SequenceType(length=...)), or provide a "
                f"value that carries it."
            )
        for i in indices:
            extents[i] = extent
    return tuple(extents)


def _align_leaf(name: str, value: np.ndarray, axes: tuple[Axis, ...], domain_axes: tuple[Axis, ...]) -> np.ndarray:
    """Align a leaf value to the DOMAIN block, naming the value if it disagrees with a declared length.

    A length may be declared by another node of the evaluation (e.g. an
    operator's axis argument), so the value's own construction-time check
    cannot catch the disagreement.
    """
    try:
        return executor.align_to_domain_block(value, axes, domain_axes)
    except ValueError as exc:
        raise ValueError(f"{name!r}: {exc}") from None


def _domain_axes_of(nodes: Iterable[graph.Node]) -> tuple[Axis, ...]:
    """Return the canonical DOMAIN axes carried by, or given as axis arguments to, any of *nodes*.

    An operator's axis argument may declare more than the operand carries
    (e.g. ``sum(axis=DomainAxis("time", type=TimeType(length=3)))``); its
    declaration is merged into the evaluation's axis like any other.
    """
    return _canonical_domain_order(
        ax for n in nodes for ax in filter_by_role((*n.output_axes, *n.axis_arguments), DOMAIN)
    )


def _with_model_declarations(domain_axes: tuple[Axis, ...], model: Model | ModelVariant) -> tuple[Axis, ...]:
    """Return *domain_axes* with every declaration *model* makes of each merged in.

    An evaluation of some of a model's outputs evaluates only those and their
    dependencies, but an axis is one axis across the model: its labels and
    length may be declared by a value the outputs do not depend on. Merging
    the model's declarations gives such an evaluation the same axis types as
    an evaluation of the whole model. Only the types change; the axes
    evaluated are *domain_axes*.
    """
    declared = {ax.name: ax for ax in _domain_axes_of(linearize.forest(*dict.fromkeys(i.node for i in model.indexes)))}
    return tuple(refine_axis(ax, declared[ax.name]) if ax.name in declared else ax for ax in domain_axes)


class EvaluationResult:
    """Result of :meth:`Evaluation.evaluate`.

    Wraps the executor :class:`~executor.State` and provides typed access to
    node values and weighted marginalization over ENSEMBLE and PARAMETER axes.

    Parameters
    ----------
    state:
        The executor state after evaluation.
    axis_layout:
        The :class:`~simulation.axis_layout.AxisLayout` of result arrays.
    parameter_arrays:
        Anonymous PARAMETER-axis arrays from ``parameters=`` (array-valued
        entries only; callable-backed indexes are not included).  Used by
        :meth:`parameter_values_for`.  Empty dict when no anonymous PARAMETER
        axes.
    factorized_weights:
        Per-ENSEMBLE-axis weight vectors.
    named_axis_values:
        Raw 1-D arrays for named axes declared via ``parameter_axes=``, keyed
        by axis name.  Empty dict when ``parameter_axes=`` was not used.
    """

    def __init__(
        self,
        state: executor.State,
        axis_layout: AxisLayout,
        parameter_arrays: dict[GenericIndex, np.ndarray],
        factorized_weights: dict[Axis, np.ndarray] | None = None,
        named_axis_values: dict[str, np.ndarray] | None = None,
    ) -> None:
        self._state = state
        self._layout = axis_layout
        self._parameter_arrays = parameter_arrays
        self._factorized_weights: dict[Axis, np.ndarray] = factorized_weights or {}
        self._named_axis_values: dict[str, np.ndarray] = named_axis_values or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def layout(self) -> AxisLayout:
        """The :class:`~simulation.axis_layout.AxisLayout` of result arrays."""
        return self._layout

    @property
    def weights(self) -> np.ndarray:
        """Scenario weight array.

        Returns the joint weight array (outer product of factorized per-axis
        weights).  Returns an empty array when there are no ENSEMBLE axes.
        """
        if not self._factorized_weights:
            return np.empty(0)
        joint: np.ndarray = next(iter(self._factorized_weights.values()))
        for w in list(self._factorized_weights.values())[1:]:
            joint = np.multiply.outer(joint, w)
        return joint

    @property
    def factorized_weights(self) -> dict[Axis, np.ndarray]:
        """Per-ENSEMBLE-axis weight vectors, keyed by axis.

        The joint scenario weight array (outer product of these vectors) is
        available via :attr:`weights`.
        """
        return self._factorized_weights

    @property
    def parameter_values(self) -> dict[GenericIndex, np.ndarray]:
        """Parameter value arrays, keyed by the index passed in ``parameters=``."""
        return self._parameter_arrays

    @property
    def named_axis_values(self) -> dict[str, np.ndarray]:
        """Raw 1-D arrays for axes declared via ``parameter_axes=``, keyed by name."""
        return self._named_axis_values

    def parameter_values_for(self, index: GenericIndex) -> np.ndarray:
        """Return the value array for a specific PARAMETER index.

        Parameters
        ----------
        index:
            An index that was passed in ``parameters=`` to
            :meth:`Evaluation.evaluate`.

        Raises
        ------
        KeyError
            If *index* was not a PARAMETER axis in this result.
        """
        return self._parameter_arrays[index]

    @property
    def full_shape(self) -> tuple[int, ...]:
        """Shape of a fully-broadcast result array in axis-layout order."""
        return self._layout.full_shape

    def __getitem__(self, index: GenericIndex) -> np.ndarray:
        """Return the result array for *index*."""
        return np.asarray(self._state.values[index.node])

    def _contract_ensemble(self, index: GenericIndex) -> np.ndarray:
        """Contract all ENSEMBLE axes and return the ``(*P, *D)`` array.

        Delegates to :meth:`~simulation.axis_layout.AxisLayout.contract_ensemble`
        with this result's factorized weights.  The result shape is
        ``(*PARAMETER, *DOMAIN)`` — all DOMAIN dimensions are preserved
        regardless of size.
        """
        arr = np.asarray(self._state.values[index.node])
        return self._layout.contract_ensemble(arr, self._factorized_weights)

    def expected(
        self,
        index: GenericIndex,
        *,
        by: Sequence[CategoricalIndex | ConditionalCategoricalIndex] | None = None,
        axes: Sequence[Axis | str] | None = None,
    ) -> LabeledArray:
        """Return the expected value of *index* over the ensemble, as a :class:`LabeledArray`.

        ENSEMBLE axes are contracted (weighted average over the ensemble's
        samples). The result has the PARAMETER axes and the DOMAIN axes
        *index* carries in its :attr:`~model.index.GenericIndex.output_axes`
        (:meth:`layout_of`), each at the full size of the result's layout:
        a value constant along an axis is repeated along it. ``.values`` is
        the array, a read-only view.

        With *by*, the result is the expected value given the outcomes of
        those categoricals: one DOMAIN axis per categorical, named after it
        and labelled with its support, after the PARAMETER axes and before
        *index*'s DOMAIN axes. Each entry is the weighted average over the
        samples with those outcomes, its weights renormalised; categoricals
        not in *by* are marginalised. ``expected(y, by=[c]).sel(c="b")`` is
        ``E[y | c = b]``. An outcome without samples, or whose samples have
        zero weight, gives NaN (:meth:`probabilities` gives 0). The values
        are exact for an ensemble that enumerates the categoricals
        (:class:`~simulation.ensemble.CrossProductEnsemble`), estimates for
        one that samples them.

        Parameters
        ----------
        index:
            The index to read.
        by:
            Categoricals to condition on (index objects, each once). Without
            it, or empty, the unconditional expected value.
        axes:
            The axes of the result, in the order wanted (axis objects or
            names); all of them, each once. Without it, the layout order.

        Raises
        ------
        ValueError
            If *axes* misses, repeats or adds an axis; if the value varies
            along a DOMAIN axis *index* does not carry; or if *by* is invalid
            (see :meth:`probabilities`).
        """
        if not by:
            arr = self._layout.drop_stray_domain(self._contract_ensemble(index), index.output_axes)
            return self._labeled(self.layout_of(index), arr, axes, "expected")
        by_entries, masks = self._branch_masks(by, "expected")
        base = self.layout_of(index)
        self._check_by_names(by_entries, list(base.entries), "expected")
        y = self._full_rank(index, "expected")
        weights = self._weight_array()
        ensemble_pos = tuple(pos for _, pos in self._layout.axes_by_role(ENSEMBLE))
        branch_values = []
        with np.errstate(invalid="ignore", divide="ignore"):
            for mask in masks:
                masked = weights * mask
                mean = np.sum(masked * y, axis=ensemble_pos) / np.sum(masked, axis=ensemble_pos)
                mean = self._layout.drop_stray_domain(mean, index.output_axes)
                branch_values.append(np.broadcast_to(mean, base.full_shape))
        n_params = base.n_params
        params = list(base.entries[:n_params])
        domain = list(base.entries[n_params:])
        arr = np.stack(branch_values, axis=n_params).reshape(
            tuple(size for _, size in params)
            + tuple(size for _, size in by_entries)
            + tuple(size for _, size in domain)
        )
        return self._labeled(AxisLayout(params + by_entries + domain), arr, axes, "expected")

    def probabilities(
        self,
        *,
        by: Sequence[CategoricalIndex | ConditionalCategoricalIndex],
        axes: Sequence[Axis | str] | None = None,
    ) -> LabeledArray:
        """Return the joint probabilities of the outcomes of the categoricals in *by*, as a :class:`LabeledArray`.

        One DOMAIN axis per categorical, named after it and labelled with its
        support; the entries sum to 1. Each is the total weight of the
        samples with those outcomes: exact for an ensemble that enumerates
        the categoricals (:class:`~simulation.ensemble.CrossProductEnsemble`),
        an estimate for one that samples them. An outcome without samples
        gives 0.

        Parameters
        ----------
        by:
            Categoricals (index objects, each once, at least one).
        axes:
            The axes of the result, in the order wanted (axis objects or
            names); all of them, each once. Without it, the order of *by*.

        Raises
        ------
        ValueError
            If *by* is empty, repeats an index, contains an index that is
            not a :class:`~model.index.CategoricalIndex` or
            :class:`~model.index.ConditionalCategoricalIndex`, or a
            categorical whose value varies along a PARAMETER or DOMAIN axis
            (e.g. one swept as a parameter: select on that axis instead); or
            if two categoricals in *by* share a name, or one is named after
            an axis of the result.
        """
        if not by:
            raise ValueError("EvaluationResult.probabilities: by= needs at least one categorical.")
        by_entries, masks = self._branch_masks(by, "probabilities")
        weights = self._weight_array()
        total = float(np.sum(weights))
        arr = np.array([float(np.sum(weights * mask)) / total for mask in masks]).reshape(
            tuple(size for _, size in by_entries)
        )
        return self._labeled(AxisLayout(by_entries), arr, axes, "probabilities")

    def _full_rank(self, index: GenericIndex, reader: str) -> np.ndarray:
        """Return the stored array of *index* with one dimension per axis of the layout."""
        try:
            arr = np.asarray(self._state.values[index.node])
        except KeyError:
            raise ValueError(f"EvaluationResult.{reader}: {index.name!r} is not part of this result.") from None
        if arr.ndim == 0:
            arr = arr.reshape((1,) * len(self._layout.entries))
        if not self._layout.compatible_with(arr.shape):  # pragma: no cover — the executor stores layout-shaped arrays
            raise ValueError(
                f"EvaluationResult.{reader}: shape {arr.shape} of {index.name!r} is incompatible with "
                f"layout {self._layout!r}."
            )
        return arr

    def _weight_array(self) -> np.ndarray:
        """Return the joint ENSEMBLE weights with one dimension per axis of the layout (1 off the ENSEMBLE axes)."""
        n = len(self._layout.entries)
        weights = np.ones((1,) * n)
        for ax, pos in self._layout.axes_by_role(ENSEMBLE):
            shape = [1] * n
            shape[pos] = -1
            weights = weights * self._factorized_weights[ax].reshape(shape)
        return weights

    def _branch_masks(
        self, by: Sequence[CategoricalIndex | ConditionalCategoricalIndex], reader: str
    ) -> tuple[list[tuple[Axis, int]], list[np.ndarray]]:
        """Return the axes of the categoricals in *by* and one sample mask per combination of their outcomes.

        The masks are in the row-major order of the axes; each has one
        dimension per axis of the layout.
        """
        seen: set[int] = set()
        entries: list[tuple[Axis, int]] = []
        per_index: list[list[np.ndarray]] = []
        for cat in by:
            if not isinstance(cat, CategoricalIndex | ConditionalCategoricalIndex):
                raise ValueError(
                    f"EvaluationResult.{reader}: by= takes categoricals (CategoricalIndex or "
                    f"ConditionalCategoricalIndex); got {type(cat).__name__} {getattr(cat, 'name', cat)!r}."
                )
            if id(cat) in seen:
                raise ValueError(f"EvaluationResult.{reader}: by= repeats {cat.name!r}.")
            seen.add(id(cat))
            values = self._full_rank(cat, reader)
            for ax, pos in self._layout.axes_by_role(PARAMETER) + self._layout.axes_by_role(DOMAIN):
                if values.shape[pos] != 1:
                    raise ValueError(
                        f"EvaluationResult.{reader}: {cat.name!r} varies along the {ax.role} axis {ax.name!r}, "
                        f"so it has no outcome per sample; select on {ax.name!r} instead."
                    )
            support = list(cat.support)
            entries.append((DomainAxis(cat.name, type=SetType(labels=support)), len(support)))
            per_index.append([values == outcome for outcome in support])
        self._check_by_names(entries, [], reader)
        masks = [functools.reduce(np.logical_and, combo) for combo in itertools.product(*per_index)]
        return entries, masks

    def _check_by_names(
        self, by_entries: list[tuple[Axis, int]], other_entries: list[tuple[Axis, int]], reader: str
    ) -> None:
        """Raise if two *by* axes share a name, or one is named after another axis of the result."""
        names = [ax.name for ax, _ in by_entries]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"EvaluationResult.{reader}: by= has several categoricals named {repeated}.")
        clashes = sorted(set(names) & {ax.name for ax, _ in other_entries})
        if clashes:
            raise ValueError(
                f"EvaluationResult.{reader}: by= categoricals {clashes} are named after axes of the result."
            )

    def samples(self, index: GenericIndex, *, axes: Sequence[Axis | str] | None = None) -> LabeledArray:
        """Return the samples of *index* across the ensemble, as a :class:`LabeledArray`.

        The result has the PARAMETER axes, the ENSEMBLE axes and the DOMAIN
        axes *index* carries in its :attr:`~model.index.GenericIndex.output_axes`,
        each at the full size of the result's layout: a deterministic index
        is repeated along the ENSEMBLE axes, and a value constant along an
        axis is repeated along it. ``.values`` is the array, a read-only view.

        The samples of a weighted ensemble are not interchangeable: their
        weights are :attr:`factorized_weights` (one vector per ENSEMBLE
        axis). These are the samples this evaluation computed;
        :func:`~simulation.ensemble.sample_across` draws new samples from
        conditional distributions instead, in proportion to the weights.

        Parameters
        ----------
        index:
            The index to read.
        axes:
            The axes of the result, in the order wanted (axis objects or
            names); all of them, each once. Without it, the layout order.

        Raises
        ------
        ValueError
            If *axes* misses, repeats or adds an axis; or if the value varies
            along a DOMAIN axis *index* does not carry.
        """
        arr = np.asarray(self._state.values[index.node])
        if not self._layout.compatible_with(arr.shape):
            raise ValueError(
                f"EvaluationResult.samples: shape {arr.shape} is incompatible with layout {self._layout!r}."
            )
        stray: list[int] = []
        entries: list[tuple[Axis, int]] = []
        for pos, (ax, size) in enumerate(self._layout.entries):
            if ax.role == DOMAIN and ax not in index.output_axes:
                if arr.shape[pos] != 1:
                    raise ValueError(
                        f"EvaluationResult.samples: DOMAIN axis {ax.name!r} is not carried by the node's "
                        f"output_axes, but the value varies along it (size {arr.shape[pos]}); declared and "
                        f"actual axes disagree."
                    )
                stray.append(pos)
            else:
                entries.append((ax, size))
        arr = np.squeeze(arr, axis=tuple(stray)) if stray else arr
        return self._labeled(AxisLayout(entries), arr, axes, "samples")

    def _labeled(
        self, layout: AxisLayout, arr: np.ndarray, axes: Sequence[Axis | str] | None, reader: str
    ) -> LabeledArray:
        """Expand *arr* to *layout*'s full shape (read-only view) and order it by *axes*."""
        result = LabeledArray(np.broadcast_to(arr, layout.full_shape), layout)
        if axes is None:
            return result
        try:
            return result._reorder(list(axes))
        except ValueError as exc:
            raise ValueError(f"EvaluationResult.{reader}: axes=: {exc}") from None

    def expected_value(self, index: GenericIndex) -> np.ndarray:
        """Return the expected value of *index* as a plain array, at the size it is stored.

        Deprecated, and staged for removal in a future milestone: use
        ``expected(index).values`` instead. Emits a :class:`DeprecationWarning`.
        """
        warnings.warn(
            "EvaluationResult.expected_value() is deprecated and will be removed in a future milestone. "
            "Use expected(index).values instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        arr = self._contract_ensemble(index)
        return self._layout.drop_stray_domain(arr, index.output_axes)

    def layout_of(self, index: GenericIndex) -> AxisLayout:
        """Return the :class:`~simulation.axis_layout.AxisLayout` of :meth:`expected` for *index*.

        Mirrors :attr:`layout`, which describes the *raw* ``result[index]``
        array: PARAMETER axes unchanged, no ENSEMBLE axes, and only the
        DOMAIN axes present in *index*'s
        :attr:`~model.index.GenericIndex.output_axes`, each at the full size
        of :attr:`layout`.
        """
        entries = tuple(
            (ax, size)
            for ax, size in self._layout.entries
            if ax.role == PARAMETER or (ax.role == DOMAIN and ax in index.output_axes)
        )
        return AxisLayout(entries)

    def labeled(self, index: GenericIndex) -> LabeledArray:
        """Return the expected value of *index* as a :class:`LabeledArray`.

        Deprecated, and staged for removal in a future milestone: use
        :meth:`expected` instead. Emits a :class:`DeprecationWarning`.
        """
        warnings.warn(
            "EvaluationResult.labeled() is deprecated and will be removed in a future milestone. "
            "Use expected(index) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.expected(index)


class Evaluation:
    """Bridge between a :class:`~simulation.scenario.Scenario` and the engine.

    Given a scenario, :meth:`build_plan` encodes the
    DAG navigation strategy as an :class:`~simulation.plan.EvaluationPlan`, and
    :meth:`execute_plan` runs it against a given ensemble and parameter grid,
    returning an :class:`EvaluationResult`.  :meth:`evaluate` is a thin
    convenience wrapper that calls both in sequence.

    This class knows nothing about grids, presence variables, sustainability,
    or constraints — all domain-specific logic lives in subclasses or
    vertical-specific wrappers.

    Parameters
    ----------
    scenario:
        The :class:`~simulation.scenario.Scenario` to evaluate.
    """

    def __init__(self, scenario: Scenario) -> None:
        if not isinstance(scenario, Scenario):
            raise TypeError(f"{type(self).__name__} expects a Scenario, got {type(scenario).__name__}")
        self._scenario = scenario
        self.model: Model | ModelVariant = scenario.model

    # ------------------------------------------------------------------
    # Plan construction
    # ------------------------------------------------------------------

    def build_plan(
        self,
        nodes_of_interest: list[GenericIndex] | None = None,
        *,
        strategy: str = "monolithic",
    ) -> EvaluationPlan:
        """Build an :class:`~simulation.plan.EvaluationPlan` for this model.

        Encodes the DAG partitioning strategy — how the computation graph
        is split into :class:`~simulation.plan.Region` instances and in what order
        they execute — independently of the execution inputs (ensemble,
        parameters).  The returned plan can be reused across multiple
        :meth:`execute_plan` calls with different ensembles or parameter grids.

        Parameters
        ----------
        nodes_of_interest:
            Indexes to evaluate.  Transitive dependencies are resolved
            automatically via :func:`~engine.frontend.linearize.forest`.
            Defaults to all indexes in the model when ``None``.
        strategy:
            DAG partitioning strategy.

            ``"monolithic"`` (default)
                One region containing all linearised nodes.  Always available.
            ``"regional"``
                Recursively split at
                :class:`~engine.frontend.graph.variant_selector` boundaries.
                At each nesting level: one shared region (pre-selector nodes,
                guarded by all ancestor branch keys), one guarded region per
                variant branch, and one merge region.  Both flat and nested
                :class:`~model.model_variant.ModelVariant` graphs are
                supported.

        Returns
        -------
        EvaluationPlan
            An :class:`~simulation.plan.EvaluationPlan` ready for
            :meth:`execute_plan`.

        Raises
        ------
        ValueError
            If *strategy* is not a recognised value.
        ValueError
            If *strategy* is ``"regional"`` and no
            :class:`~engine.frontend.graph.variant_selector` node exists
            (use ``strategy='monolithic'`` for plain models).
        """
        if nodes_of_interest is None:
            nodes_of_interest = list(self.model.indexes)

        # Dedupe by node identity: distinct Index wrappers can legitimately
        # share one underlying node, and downstream processing assumes one
        # entry per distinct node.
        actual_nodes = list(dict.fromkeys(idx.node for idx in nodes_of_interest))
        linearized_nodes = linearize.forest(*actual_nodes)
        region_domain_axes = _domain_axes_of(linearized_nodes)

        if strategy == "monolithic":
            return EvaluationPlan(
                model=self.model,
                nodes_of_interest=tuple(nodes_of_interest),
                regions=(Region(nodes=tuple(linearized_nodes), domain_axes=region_domain_axes),),
                dependencies=(frozenset(),),
            )
        if strategy == "regional":
            # ---------------------------------------------------------------
            # Regional partitioning — recursive algorithm
            #
            # Single-level example (used in inline comments):
            #   mode  = CategoricalIndex("mode", {"bike": 0.3, "train": 0.7})
            #   mv    = ModelVariant("Transport",
            #               {"bike": BikeModel(cap_bike),
            #                "train": TrainModel(cap_train)},
            #               selector=mode)
            #
            # ModelVariant.__init__ builds one variant_selector node (vs) and
            # one exclusive_multi_clause_where node per output field (mcw).
            #
            # vs carries:
            #   vs.selector_node  = mode.node
            #   vs.branch_map     = {"bike":  [tp_bike.node,  em_bike.node],
            #                        "train": [tp_train.node, em_train.node]}
            #   vs.merge_nodes    = [mcw_tp, mcw_em]
            #
            # For nested ModelVariants, the "car" branch in the example above
            # could itself be a ModelVariant("Policy", {"strict": ..., "loose":
            # ...}, selector=policy).  In that case, linearize.forest produces
            # inner_vs before outer_vs in topological order (outer_vs depends
            # on inner_mcw which depends on inner_vs), so choosing the LAST
            # variant_selector in topological order always picks the outermost.
            # ---------------------------------------------------------------

            if not any(isinstance(n, graph.variant_selector) for n in linearized_nodes):
                raise ValueError(
                    "build_plan(strategy='regional') requires a ModelVariant with a "
                    "runtime selector. No variant_selector found — use strategy='monolithic'."
                )

            collected_regions: list[Region] = []
            collected_deps: list[frozenset[int]] = []

            def _partition(
                scope: set[graph.Node],
                inherited_guards: tuple[RegionGuard, ...],
                scope_entry: frozenset[int],
            ) -> frozenset[int]:
                """Recursively partition *scope* into regions.

                Parameters
                ----------
                scope:
                    Set of computation-graph nodes to partition at this level.
                inherited_guards:
                    Guard chain accumulated from outer nesting levels.  Every
                    region emitted in this scope carries these guards.
                scope_entry:
                    Region indices that must complete before the first region
                    in this scope can execute (i.e., the "input frontier").

                Returns
                -------
                frozenset[int]
                    The "output frontier" of this scope: the index of the merge
                    region (or the single flat region in the base case).  Used
                    by the caller to wire the parent merge's dependencies.
                """
                # Find all variant_selectors within this scope.
                # Topological order is preserved because linearized_nodes was
                # produced by linearize.forest; the last vs is the outermost.
                vs_in_scope = [n for n in linearized_nodes if n in scope and isinstance(n, graph.variant_selector)]

                if not vs_in_scope:
                    # Base case: no further variant structure.  One flat region.
                    topo = tuple(n for n in linearized_nodes if n in scope)
                    if not topo:
                        return scope_entry  # pragma: no cover
                    idx = len(collected_regions)
                    collected_regions.append(
                        Region(nodes=topo, domain_axes=_domain_axes_of(topo), guards=inherited_guards)
                    )
                    collected_deps.append(scope_entry)
                    return frozenset({idx})

                vs = vs_in_scope[-1]  # outermost = last in topological order

                # Shared region: selector node + condition nodes from MCW clauses.
                # These depend only on the selector placeholder and string constants,
                # so they are safe to evaluate for all coordinates where
                # inherited_guards hold (before the branch split).
                cond_nodes = [
                    cond
                    for mcw in vs.merge_nodes
                    if isinstance(mcw, graph.exclusive_multi_clause_where)
                    for cond, _ in mcw.clauses
                ]
                shared_ns = set(linearize.forest(vs.selector_node, *cond_nodes)) & scope
                shared_topo = tuple(n for n in linearized_nodes if n in shared_ns)

                shared_idx = len(collected_regions)
                collected_regions.append(
                    Region(nodes=shared_topo, domain_axes=_domain_axes_of(shared_topo), guards=inherited_guards)
                )
                collected_deps.append(scope_entry)

                branch_entry = scope_entry | {shared_idx}
                scope_indices: set[int] = {shared_idx}

                # Per-branch node sets: traverse from branch outputs back to the
                # shared boundary, then subtract shared nodes (boundary nodes must
                # not appear in both shared and branch regions).
                branch_node_sets: dict[str, set[graph.Node]] = {}
                for key, branch_outputs in vs.branch_map.items():
                    bns = set(linearize.forest(*branch_outputs, boundary=shared_ns)) - shared_ns
                    bns &= scope
                    branch_node_sets[key] = bns

                # Recurse into each branch with one additional guard.
                for key in vs.branch_map:
                    branch_guard = RegionGuard(selector_node=vs.selector_node, branch_key=key)
                    frontier = _partition(
                        scope=branch_node_sets[key],
                        inherited_guards=(*inherited_guards, branch_guard),
                        scope_entry=branch_entry,
                    )
                    scope_indices |= frontier

                # Merge region: everything in scope not claimed by shared or branches.
                # This includes vs itself and the mcw output nodes.
                already = shared_ns | set().union(*branch_node_sets.values())
                merge_ns = scope - already
                merge_topo = tuple(n for n in linearized_nodes if n in merge_ns)

                merge_idx = len(collected_regions)
                collected_regions.append(
                    Region(nodes=merge_topo, domain_axes=_domain_axes_of(merge_topo), guards=inherited_guards)
                )
                collected_deps.append(frozenset(scope_indices))
                return frozenset({merge_idx})

            _partition(
                scope=set(linearized_nodes),
                inherited_guards=(),
                scope_entry=frozenset(),
            )

            return EvaluationPlan(
                model=self.model,
                nodes_of_interest=tuple(nodes_of_interest),
                regions=tuple(collected_regions),
                dependencies=tuple(collected_deps),
            )
        raise ValueError(f"Unknown strategy {strategy!r}. Expected 'monolithic' or 'regional'.")

    # ------------------------------------------------------------------
    # Plan execution
    # ------------------------------------------------------------------

    def execute_plan(
        self,
        plan: EvaluationPlan,
        ensemble: AxisEnsemble | None = None,
        *,
        parameters: dict[GenericIndex, Any] | None = None,
        parameter_axes: dict[str, np.ndarray] | None = None,
        functions: dict[str, executor.Functor] | None = None,
        backend: type[executor.NumpyBackend] = executor.NumpyBackend,
    ) -> EvaluationResult:
        """Execute a pre-built plan against a given ensemble and parameter grid.

        Parameters
        ----------
        plan:
            The plan to execute, built via :meth:`build_plan`.
        ensemble:
            The :class:`AxisEnsemble` to evaluate, or ``None`` for
            deterministic evaluation.
        parameters:
            Per-index value sources.  Each entry maps a
            :class:`~dt_model.model.index.GenericIndex` to either a 1-D numpy
            array (anonymous PARAMETER axis — current behaviour) or a callable
            (correlated value computed from named axes declared in
            *parameter_axes*).  Callables receive broadcast-ready shaped arrays
            for each named axis whose name appears in the callable's signature;
            parameters with defaults whose names are not axis names are ignored.
            Callables are only valid when *parameter_axes* is also provided.
        parameter_axes:
            Named PARAMETER axes for correlated sweeps.  Maps axis name to a
            1-D numpy array of axis values.  Named axes occupy the leading
            dimensions of result arrays (before anonymous PARAMETER axes).
            Access the raw arrays via :attr:`~EvaluationResult.named_axis_values`
            on the returned result.
        functions:
            Optional user-defined functions passed to the executor.  Wrap
            callables with :meth:`~executor.NumpyBackend.adapt` before passing.
        backend:
            The computation backend to use.  Currently only
            :class:`~executor.NumpyBackend` is supported (the default).

        Returns
        -------
        EvaluationResult
            Typed result wrapper.

        Raises
        ------
        NotImplementedError
            If *plan* contains a guarded region and the ensemble has more than
            one axis: multi-axis scenario masking requires tensor
            fancy-indexing, which is not yet implemented.  Use
            ``strategy='monolithic'`` or a single-axis
            :class:`~simulation.ensemble.DistributionEnsemble` instead.
        """
        parameters = parameters or {}
        return self._execute_plan(
            plan,
            ensemble,
            parameters=parameters,
            parameter_axes=parameter_axes,
            functions=functions,
            backend=backend,
        )

    def _execute_plan(
        self,
        plan: EvaluationPlan,
        ensemble: AxisEnsemble | None,
        *,
        parameters: dict[GenericIndex, Any],
        parameter_axes: dict[str, np.ndarray] | None,
        functions: dict[str, executor.Functor] | None,
        backend: type[executor.NumpyBackend],
    ) -> EvaluationResult:
        """Execute an :class:`~simulation.plan.EvaluationPlan`."""
        # Dedupe by node identity: distinct Index wrappers can legitimately
        # share one underlying node, and downstream processing assumes one
        # entry per distinct node.
        actual_nodes = list(dict.fromkeys(idx.node for idx in plan.nodes_of_interest))
        _raw_scenario_subs = self._scenario.base_substitutions()
        # Filter out entries where base_substitutions() wrapped a graph.Node as a numpy
        # object array — this happens for formula-based Index instances whose `.value`
        # is an existing graph node rather than a concrete scalar or array.  Such nodes
        # do not need value injection: the executor handles them via their own evaluation
        # chain (or via graph.placeholder.default_value if set).
        scenario_subs: dict[graph.Node, np.ndarray] = {
            node: val
            for node, val in _raw_scenario_subs.items()
            if not (isinstance(val, np.ndarray) and val.ndim == 0 and val.dtype.kind == "O")
        }
        domain_axes = _with_model_declarations(
            _canonical_domain_order(ax for r in plan.regions for ax in r.domain_axes), plan.model
        )
        n_domain = len(domain_axes)

        # Injected values arrive shaped by the index's *declared* axis order, which
        # need not be the canonical layout order and omits axes the index does not
        # carry.  Align them here rather than in Scenario: only the evaluation knows
        # which axes are in play and in what order.  Leaves must be aligned before
        # execution because numpy right-aligns operands, so an (x,)-shaped value
        # would otherwise broadcast onto the last domain axis instead of x.
        if n_domain:
            scenario_subs = {
                node: _align_leaf(node.name, val, node.output_axes, domain_axes) for node, val in scenario_subs.items()
            }

        # Separate callable entries (correlated axes) from plain array entries.
        parameter_axes = parameter_axes or {}
        callable_params: dict[GenericIndex, Callable[..., Any]] = {}
        array_params: dict[GenericIndex, np.ndarray] = {}
        for idx, val in parameters.items():
            if callable(val):
                callable_params[idx] = val
            else:
                array_params[idx] = np.asarray(val)
        if callable_params and not parameter_axes:
            names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in callable_params)
            raise ValueError(
                f"Callable values in parameters= require parameter_axes= to be provided "
                f"(indexes with callable values: {names})."
            )

        # Validate that parameters= does not contain constant-node indexes.
        # ConstIndex (including its ConstTimeseriesIndex specialization) bakes its
        # value into a constant node; the executor evaluates constant nodes directly
        # and never consults state.values, so substituting them has no effect.
        # Placeholder-backed indexes (Index, DistributionIndex, TimeseriesIndex —
        # with or without a default value) are fine because the executor does read
        # their state entry.
        from ..model.index import ConstIndex

        const_params = [idx for idx in parameters if isinstance(idx, ConstIndex)]
        if const_params:
            names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in const_params)
            raise ValueError(
                f"The following indexes passed in parameters= are constant-node indexes "
                f"whose values are baked into the computation graph and cannot be "
                f"overridden at evaluate time: {names}. "
                "Use Index(name, value) or Index(name, None) for sweep parameters."
            )

        # Membership check: every parameters= key's node must appear in the plan's
        # computation graph (i.e., in the linearised nodes across all regions).
        # An index whose node is absent from the plan would contribute a PARAMETER axis
        # to the result layout but would never influence any computation — a silent bug.
        # Note: we check node identity in the plan rather than model.indexes membership
        # because a valid use-case is passing an index that is only referenced in a
        # selector formula (and therefore not declared in model.indexes but still
        # present in the linearised graph).
        all_plan_nodes = {n for r in plan.regions for n in r.nodes}
        orphan_params = [idx for idx in parameters if idx.node not in all_plan_nodes]
        if orphan_params:
            names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in orphan_params)
            raise ValueError(
                f"parameters= for model {plan.model.name!r}: {names} "
                f"{'is' if len(orphan_params) == 1 else 'are'} not part of this "
                "model's computation. Passing "
                f"{'it' if len(orphan_params) == 1 else 'them'} would add result "
                "dimensions that have no effect on any output value. Check that "
                "you are using index objects that belong to this model."
            )

        k = len(parameter_axes)  # named PARAMETER axes
        m = len(array_params)  # anonymous PARAMETER axes
        n_params = k + m
        param_axis_entries: list[tuple[Axis, int]] = []  # named axes first, then anonymous
        ens_axis_entries: list[tuple[Axis, int]] = []
        factorized_weights: dict[Axis, np.ndarray] = {}
        c_subs: dict[graph.Node, np.ndarray] = {}
        param_nodes: list[graph.Node] = []  # anonymous array param nodes
        callable_nodes: list[graph.Node] = []  # callable-backed nodes (no new axis)

        # Named PARAMETER axes — positions 0..k-1.
        # Build broadcast-ready shaped arrays (singleton at every position except own).
        named_shaped: dict[str, np.ndarray] = {}
        for i, (name, arr) in enumerate(parameter_axes.items()):
            param_axis_entries.append((Axis(name, PARAMETER), arr.size))
            shape = [1] * k
            shape[i] = arr.size
            named_shaped[name] = arr.reshape(shape)

        # Callable entries — substitute standard model indexes using named axis arrays.
        # Each callable receives the same broadcast-ready shaped arrays that _execute_plan
        # would supply to a formula node in the equivalent traditional model.
        for idx, fn in callable_params.items():
            sig = inspect.signature(fn)
            kwargs: dict[str, np.ndarray] = {}
            has_var_keyword = False
            for param_name, param in sig.parameters.items():
                if param.kind == inspect.Parameter.VAR_POSITIONAL:
                    raise TypeError(
                        f"Callable for index {getattr(idx, 'name', repr(idx))!r} uses *args; "
                        "use named keyword parameters instead."
                    )
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    has_var_keyword = True
                    break
                if param_name in named_shaped:
                    kwargs[param_name] = named_shaped[param_name]
                elif param.default is inspect.Parameter.empty:
                    raise ValueError(
                        f"Callable for index {getattr(idx, 'name', repr(idx))!r}: "
                        f"required parameter {param_name!r} is not a declared named axis."
                    )
                # else: has a default and not an axis name → uses its default
            if has_var_keyword:
                kwargs = dict(named_shaped)
            c_subs[idx.node] = np.asarray(fn(**kwargs))
            callable_nodes.append(idx.node)

        # Anonymous array PARAMETER axes — positions k..k+m-1.
        for j, (idx, arr) in enumerate(array_params.items()):
            param_axis_entries.append((Axis(getattr(idx, "name", f"param_{k + j}"), PARAMETER), arr.size))
            shape = [1] * n_params
            shape[k + j] = arr.size
            c_subs[idx.node] = arr.reshape(shape)
            param_nodes.append(idx.node)

        n_ensemble = 0
        ens_subs: dict[graph.Node, np.ndarray] = {}

        if ensemble is not None:
            ens_assignments = ensemble.assignments()
            n_ensemble = len(ensemble.ensemble_axes)
            for ax, w in zip(ensemble.ensemble_axes, ensemble.ensemble_weights):
                ens_axis_entries.append((ax, w.size))
                factorized_weights[ax] = w
            for idx, batched in ens_assignments.items():
                # Trailing dimensions carrying idx's own declared DOMAIN axes
                # (a shaped DistributionIndex) arrive in *declared* axis
                # order, which need not be canonical.  Align them here — same
                # reasoning as the scenario_subs alignment above: numpy
                # right-aligns operands, so a value carrying its axes out of
                # canonical order (or omitting some) would otherwise
                # broadcast onto the wrong axis instead of failing loudly or
                # computing nonsense.  For a domain-less index (scalar
                # DistributionIndex, CategoricalIndex) this also appends the
                # trailing size-1 domain dims a plain reshape used to add by
                # hand, so it broadcasts with timeseries (T,) nodes:
                # (S, 1) × (T,) → (S, T).
                if n_domain:
                    batched = _align_leaf(idx.name, batched, idx.output_axes, domain_axes)
                # Prepend n_params PARAMETER singletons so ENSEMBLE arrays
                # broadcast correctly against the (*PARAMETER, *ENSEMBLE) layout.
                param_singletons = (1,) * n_params
                ens_subs[idx.node] = np.reshape(batched, param_singletons + batched.shape)

        # Extend substitutions with trailing singleton dims for broadcasting:
        # - anonymous param nodes: shape (*P,) needs n_ensemble + extra_ts singletons.
        # - callable-backed nodes: shape (*named_P,) needs m + n_ensemble + extra_ts singletons.
        anon_trailing = (1,) * (n_ensemble + n_domain)
        if anon_trailing:
            for node in param_nodes:
                c_subs[node] = c_subs[node].reshape(c_subs[node].shape + anon_trailing)
        callable_trailing = (1,) * (m + n_ensemble + n_domain)
        if callable_trailing:
            for node in callable_nodes:
                c_subs[node] = c_subs[node].reshape(c_subs[node].shape + callable_trailing)

        c_subs.update(ens_subs)
        # Snapshot the substituted node keys before the executor mutates state.values.
        # executor.State takes c_subs by reference and adds every computed node into
        # the same dict; capturing the keys now lets the shape-normalisation step
        # below distinguish pre-supplied substitutions from executor-computed values.
        substituted_nodes: set[graph.Node] = set(c_subs)

        if backend is not executor.NumpyBackend:
            raise NotImplementedError(f"Backend {backend!r} is not supported; only NumpyBackend is available.")

        # Leading evaluation layout: (*PARAMETER, *ENSEMBLE).  The canonical
        # role ordering is enforced by the AxisLayout constructor; the DOMAIN
        # time axis is appended after execution, once T is known.  Guarded
        # regions gather/scatter arbitrary leading-axis coordinates via
        # RegionArrayOps, so selectors may vary along PARAMETER axes and
        # ensembles may span multiple ENSEMBLE axes.
        leading_layout = AxisLayout.build(parameters=param_axis_entries, ensemble=ens_axis_entries)
        n_total = leading_layout.n_leading + n_domain
        region_ops = RegionArrayOps(leading_layout, domain_axes=domain_axes)

        # Coverage validation: every abstract index must have a value source.
        # We check only abstract indexes (value=None or Distribution-backed) — NOT
        # concrete-value placeholder nodes that may be "orphan" (not in model.indexes).
        # Concrete-value orphan placeholders are handled via graph.placeholder.default_value
        # or graph.array_placeholder default values auto-populated at creation time.
        abstract_nodes = {idx.node for idx in self._scenario.abstract_indexes()}
        covered = set(scenario_subs.keys()) | set(c_subs.keys())
        uncovered_abstract = abstract_nodes - covered
        if uncovered_abstract:
            node_to_idx = {idx.node: idx for idx in self._scenario.abstract_indexes()}
            names = sorted(getattr(node_to_idx.get(n, n), "name", repr(n)) for n in uncovered_abstract)
            raise ValueError(
                f"The following abstract indexes are not covered by Scenario, parameters=, or ensemble: "
                f"{', '.join(repr(n) for n in names)}"
            )

        # Overlap check: parameters= and Scenario.overrides must not overlap.
        param_idx_ids = {id(idx) for idx in parameters.keys()}
        override_idx_ids = {id(idx) for idx in self._scenario._overrides.keys()}
        overlap_ids = param_idx_ids & override_idx_ids
        if overlap_ids:
            overlapping = [idx for idx in parameters.keys() if id(idx) in overlap_ids]
            names_str = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in overlapping)
            raise ValueError(f"The following indexes appear in both parameters= and Scenario.overrides: {names_str}")

        # DOMAIN extents: resolved from the leaves before any node runs, so
        # that axis-aware operators can use the full length of an axis even
        # where an operand stores size 1 along it.
        initial_values = {**scenario_subs, **c_subs}
        domain_extents: tuple[int, ...] = ()
        if n_domain:
            leaves: list[tuple[graph.Node, np.ndarray]] = []
            for node in dict.fromkeys(n for r in plan.regions for n in r.nodes):
                if isinstance(node, graph.array_constant):
                    leaves.append(
                        (node, _align_leaf(node.name, np.asarray(node.values), node.output_axes, domain_axes))
                    )
                elif isinstance(node, graph.array_placeholder) and node in initial_values:
                    leaves.append((node, np.asarray(initial_values[node])))
            links = [
                pair
                for node in dict.fromkeys(n for r in plan.regions for n in r.nodes)
                if isinstance(node, graph.replace_axes)
                for pair in node.mapping
            ]
            domain_extents = _resolve_domain_extents(domain_axes, leaves, links)

        state = executor.State(
            initial_values,
            functions=functions or {},
            node_functions=getattr(plan.model, "_node_functions", {}),
            domain_axes=domain_axes,
            domain_extents=domain_extents,
        )

        # Execute regions in topological order.
        for region in plan.regions:
            if not region.guards:
                # Unconditional region — evaluate for all scenarios.
                executor.evaluate_nodes(state, *region.nodes)
            else:
                # Guarded region — evaluate only for coordinates where every
                # guard's selector matches its branch key (AND of all masks).
                # For single-level plans region.guards has one element; for
                # nested variants it has one entry per nesting level.
                mask = np.ones(leading_layout.leading_shape, dtype=bool)
                for guard in region.guards:
                    sel_val = state.values[guard.selector_node]
                    guard_mask = region_ops.selector_mask(guard.selector_node, sel_val, guard.branch_key)
                    mask = mask & np.asarray(guard_mask)
                flat_mask = np.asarray(mask).reshape(-1)
                branch_idx = np.flatnonzero(flat_mask)

                if branch_idx.size == 0:
                    # No coordinates fall into this branch.  Pre-initialize
                    # missing branch nodes with broadcast-compatible inactive
                    # arrays so merge-region np.select can still reference them.
                    for node in region.nodes:
                        if node not in state.values:
                            state.values[node] = region_ops.empty_branch_value()
                            substituted_nodes.add(node)  # prevent spurious shape-norm
                    continue

                # Build a branch-local state by gathering every already-known
                # value to the matching leading coordinates.  Constants and
                # structural variant_selector sentinels are carried unchanged.
                branch_values: dict[graph.Node, np.ndarray] = {
                    node: region_ops.gather(node, value, branch_idx) for node, value in state.values.items()
                }

                branch_state = executor.State(
                    branch_values,
                    functions=functions or {},
                    node_functions=getattr(plan.model, "_node_functions", {}),
                    domain_axes=domain_axes,
                    domain_extents=domain_extents,
                )
                executor.evaluate_nodes(branch_state, *region.nodes)

                # Scatter branch results back into full leading-shape arrays,
                # filling inactive coordinates with branch-neutral placeholders.
                for node in region.nodes:
                    if node not in branch_state.values or node in state.values:
                        continue
                    state.values[node] = region_ops.scatter(node, branch_state.values[node], branch_idx)
                    substituted_nodes.add(node)  # mark as correctly shaped; skip shape-norm

        # All nodes in topological order (for touched-set computation).
        all_region_nodes = [n for r in plan.regions for n in r.nodes]

        # Shape normalisation: every actual node must end up with shape
        # (*PARAMETER, *ENSEMBLE, *domain) with explicit singletons where
        # the node does not vary along an axis.
        #
        # All-or-nothing property: a node is either
        #   (a) downstream of some substitution → the executor already produced
        #       the correct shape via numpy broadcasting; or
        #   (b) not downstream of any substitution → natural shape with zero
        #       leading dims (scalar () or bare timeseries (T,)).
        #
        # A single reshape prepending (n_total - arr.ndim) singletons handles
        # both subcases of (b), eliminating the need for a per-axis loop.
        # Nodes scattered back from guarded regions are added to substituted_nodes
        # so they are treated as case (a) and skipped here.
        if n_total > 0:
            # all_touched: nodes transitively downstream of any substitution.
            # Use the pre-executor snapshot (substituted_nodes) so that constant
            # nodes evaluated by the executor don't accidentally appear as
            # substituted and bypass the reshape.
            all_touched: set[graph.Node] = set(substituted_nodes)
            for node in all_region_nodes:
                if node in all_touched:
                    continue
                if any(dep in all_touched for dep in linearize._get_dependencies(node)):
                    all_touched.add(node)

            for node in actual_nodes:
                if node in all_touched or node not in state.values:
                    continue
                arr = np.asarray(state.values[node])
                assert arr.ndim <= n_domain, (
                    f"Untouched node {getattr(node, 'name', repr(node))!r}: "
                    f"unexpected ndim={arr.ndim} (domain axes: {[ax.name for ax in domain_axes]})"
                )
                n_inject = n_total - arr.ndim
                state.values[node] = arr.reshape((1,) * n_inject + arr.shape)

        # DOMAIN axes complete the layout, at the extents resolved before
        # execution, so that every result dimension is named.
        result_layout = leading_layout
        for ax, extent in zip(domain_axes, domain_extents, strict=True):
            result_layout = result_layout.with_axis_appended(ax, extent)
        if __debug__:
            for node in actual_nodes:
                assert node in state.values, (
                    f"Post-norm: node {getattr(node, 'name', repr(node))!r} missing from "
                    f"state after evaluate_nodes — this is a bug in the executor"
                )
                arr = np.asarray(state.values[node])
                assert arr.ndim == n_total, (
                    f"Post-norm: node {getattr(node, 'name', repr(node))!r} ndim={arr.ndim}, expected {n_total}"
                )
                assert result_layout.compatible_with(arr.shape), (
                    f"Post-norm: node {getattr(node, 'name', repr(node))!r} "
                    f"shape {arr.shape} is incompatible with layout {result_layout!r} "
                    f"(each dim must be 1 or the axis size)"
                )

        return EvaluationResult(
            state,
            result_layout,
            array_params,
            factorized_weights=factorized_weights,
            named_axis_values=parameter_axes if parameter_axes else None,
        )

    def evaluate(
        self,
        nodes_of_interest: list[GenericIndex] | None = None,
        *,
        parameters: dict[GenericIndex, Any] | None = None,
        parameter_axes: dict[str, np.ndarray] | None = None,
        ensemble: AxisEnsemble | None = None,
        functions: dict[str, executor.Functor] | None = None,
        backend: type[executor.NumpyBackend] = executor.NumpyBackend,
    ) -> EvaluationResult:
        """Evaluate *nodes_of_interest* over the given ensemble.

        Parameters
        ----------
        nodes_of_interest:
            Indexes to evaluate.  Transitive dependencies are resolved
            automatically via :func:`linearize.forest`.  Defaults to all
            indexes in the model when ``None``.
        parameters:
            Per-index value sources.  Each entry maps a
            :class:`~dt_model.model.index.GenericIndex` to either a 1-D numpy
            array (anonymous PARAMETER axis — current behaviour) or a callable
            (correlated value computed from named axes declared in
            *parameter_axes*).  Callables receive broadcast-ready shaped arrays
            for each named axis whose name appears in the callable's signature;
            parameters with defaults whose names are not axis names are ignored.
            Callables are only valid when *parameter_axes* is also provided.
        parameter_axes:
            Named PARAMETER axes for correlated sweeps.  Maps axis name to a
            1-D numpy array of axis values.  Named axes occupy the leading
            dimensions of result arrays (before anonymous PARAMETER axes).
            Access the raw arrays via :attr:`~EvaluationResult.named_axis_values`
            on the returned result.
        ensemble:
            The :class:`AxisEnsemble` to evaluate, or ``None`` for
            deterministic evaluation (no ENSEMBLE axes).
        functions:
            Optional user-defined functions passed to the executor.  Wrap
            callables with :meth:`~executor.NumpyBackend.adapt` before passing.
        backend:
            The computation backend to use.  Currently only
            :class:`~executor.NumpyBackend` is supported (the default).

        Returns
        -------
        EvaluationResult
            Typed result wrapper.

        Raises
        ------
        ValueError
            If any non-parameter abstract index is not resolved in a scenario.
        """
        parameters = parameters or {}

        # Enforce: scenario.parameter_axes must all be covered by parameters=.
        if self._scenario.parameter_axes:
            param_set_check = set(parameters.keys())
            missing = [idx for idx in self._scenario.parameter_axes if idx not in param_set_check]
            if missing:
                names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in missing)
                raise ValueError(
                    f"Scenario declares {names} as parameter_axes but "
                    f"{'it was' if len(missing) == 1 else 'they were'} not supplied in "
                    "parameters=. Pass their values via "
                    "Evaluation.evaluate(parameters={idx: values, ...})."
                )

        if nodes_of_interest is None:
            nodes_of_interest = list(self.model.indexes)

        # --- build plan and execute ---
        plan = self.build_plan(nodes_of_interest)
        return self.execute_plan(
            plan, ensemble, parameters=parameters, parameter_axes=parameter_axes, functions=functions, backend=backend
        )
