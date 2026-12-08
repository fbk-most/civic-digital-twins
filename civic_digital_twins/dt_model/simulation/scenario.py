# SPDX-License-Identifier: Apache-2.0
"""Scenario: a concrete instantiation of a Model for evaluation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..axes import validate_value_shape
from ..engine.frontend import graph
from ..model.index import (
    CategoricalIndex,
    ConditionalCategoricalIndex,
    ConditionalDistributionIndex,
    ConstIndex,
    Distribution,
    DistributionIndex,
    DomainValue,
    GenericIndex,
    Index,
)
from ..model.model import Model
from ..model.model_variant import ModelVariant

__all__ = ["Scenario"]


class Scenario:
    """Concrete instantiation of a :class:`~model.model.Model` for evaluation.

    A ``Scenario`` wraps a model and optionally carries a set of
    *value overrides* that shadow the model's own index values at
    evaluation time.  It is the canonical first argument to
    :class:`~simulation.evaluation.Evaluation` and all ensemble classes.

    The *canonical chain* for evaluation is::

        model → Scenario(model, overrides={…}) → Evaluation(scenario).evaluate(ensemble=ens)

    Parameters
    ----------
    model:
        The model (or variant) to evaluate.
    overrides:
        Optional mapping from index to a :data:`~model.index.DomainValue`.
        Overrides shadow the index's own ``value`` when :meth:`base_substitutions`
        is called.  See the override compatibility table for which value types are
        accepted for each index kind.
    parameter_axes:
        Optional list of abstract indexes that will be supplied externally as
        PARAMETER axes via ``parameters=`` to
        :meth:`~simulation.evaluation.Evaluation.evaluate`.  These indexes are
        excluded from the ensemble's sampling — they do not appear in
        :meth:`abstract_indexes` and :class:`~simulation.ensemble.CrossProductEnsemble`
        skips them automatically.
        :meth:`~simulation.evaluation.Evaluation.evaluate` raises ``ValueError``
        if any declared parameter axis is absent from ``parameters=``.

    Override compatibility
    ----------------------
    The table below shows which override types are accepted for each index
    kind and how each Scenario method handles them.

    .. code-block:: text

        Index type                    │ float  str  ndarray  Distribution  dict[str,float]  list[str]
        ────────────────────────────-─┼──────────────────────────────────────────────────────────────
        Index (no axes=)              │  ✓     ✗      ✗         ✗              ✗               ✗
        Index(axes=(...)) / Timeseries│  ✗     ✗      ✓(n-D)†   ✗              ✗               ✗
        ConstIndex / ConstTimeseries  │  ✗     ✗      ✗         ✗              ✗               ✗
        DistributionIndex             │  ✗     ✗      ✗         ✓              ✗               ✗
        ConditionalDistributionIndex  │  ✗     ✗      ✗         ✗              ✗               ✗
        CategoricalIndex              │  ✗     ✓*     ✗         ✗              ✓**             ✓***
        ConditionalCategoricalIndex   │  ✗     ✓*     ✗         ✗              ✓**             ✓***

        † an ndarray whose rank equals len(idx.axes), one dimension per declared
          axis in declaration order (so 1-D for a TimeseriesIndex)
        * str must be in idx.support
        ** dict keys must be a non-empty subset of idx.support, positive probs summing to 1.0
        *** list must be a non-empty subset of idx.support, without repetitions; for a
            CategoricalIndex the model probabilities are renormalised over the listed
            outcomes and stored as dict[str, float]; for a ConditionalCategoricalIndex
            the list is stored as given

        Method behaviour for accepted overrides:

        Index type + override           │ abstract_indexes  base_subs      effective_distribution  effective_outcomes
        ────────────────────────────────┼─────────────────────────────────────────────────────────────────────────────
        Index(scalar), no override      │ absent            own scalar     —                       —
        Index(scalar), float override   │ absent            override float —                       —
        Index(None), no override        │ present           —              —                       —
        Index(None), float override     │ absent            override float —                       —
        Index(axes=)(arr), no ovr       │ absent            own array      —                       —
        Index(axes=)(arr), ndarray      │ absent            override array —                       —
        Index(axes=)(None), no ovr      │ present           —              —                       —
        Index(axes=)(None), ndarray     │ absent            override array —                       —
        DistributionIndex, no override  │ present           —              _frozen                 —
        DistributionIndex, Distribution │ present           —              override dist           —
        CondDistribution, no override   │ present           —              —                       —
        CategoricalIndex, no override   │ present           —              —                       idx.outcomes
        CategoricalIndex, str           │ absent            asarray(str)   —                       {str: 1.0}
        CategoricalIndex, dict          │ present           —              —                       override dict
        CategoricalIndex, list          │ present           —              —                       renormalized dict
        CondCategorical, no override    │ present           —              —                       None
        CondCategorical, str            │ absent            asarray(str)   —                       {str: 1.0}
        CondCategorical, dict           │ present           —              —                       override dict
        CondCategorical, list           │ present           —              —                       None

        Indexes declared in ``parameter_axes`` are always absent from
        :meth:`abstract_indexes` regardless of override type; they are
        excluded before this table is consulted.

    Categorical overrides: evidence and model changes
    -------------------------------------------------
    The categoricals of a model define a joint distribution (a
    :class:`~model.index.ConditionalCategoricalIndex` through its conditional
    probabilities given its parents). Their overrides are of two kinds:

    * A ``str`` or a ``list[str]`` is **evidence**: the event that the index
      takes that outcome, or one of those outcomes. The scenario's
      distribution is the model's, **conditioned** on all its evidence: every
      categorical is updated by Bayes' rule, the ancestors of the overridden
      index included. With ``P(season = july) = 0.5``,
      ``P(rainy | july) = 0.3`` and ``P(rainy | august) = 0.2``, the override
      ``{weather: "rainy"}`` gives ``P(july | rainy) = 0.15 / 0.25 = 0.6``.
      For a categorical without parents, conditioning restricts and
      renormalises its own probabilities, and leaves the others unchanged.
    * A ``dict[str, float]`` is a **model change**: it replaces the index's
      probabilities, before any conditioning. For a
      :class:`~model.index.ConditionalCategoricalIndex` it replaces the
      conditional probabilities with the same ones for every outcome of its
      parents, so the index does not depend on them.

    Conditioning is not an **intervention**, which would force the outcome
    and leave the ancestors' probabilities unchanged (season keeping 0.5
    above): evidence on an index with parents changes the probabilities of
    its parents. :class:`~simulation.ensemble.CrossProductEnsemble`
    enumerates the conditioned joint distribution.

    Examples
    --------
    >>> from civic_digital_twins.dt_model import Index, Model, Scenario, define, inputs, outputs
    >>> @define("Parking")
    ... class ParkingModel(Model):
    ...     @inputs
    ...     class Inputs:
    ...         cost: Index
    ...     @outputs
    ...     class Outputs:
    ...         cost: Index
    ...     def compute(self, inputs: Inputs) -> Outputs:
    ...         return ParkingModel.Outputs(cost=inputs.cost)
    >>> cost = Index("cost", 8.0)
    >>> model = ParkingModel(inputs=ParkingModel.Inputs(cost=cost))
    >>> # Base scenario — uses model's own value
    >>> base = Scenario(model)
    >>> # What-if scenario — parking costs €12
    >>> expensive = Scenario(model, overrides={cost: 12.0})
    """

    def __init__(
        self,
        model: Model | ModelVariant,
        overrides: dict[GenericIndex, DomainValue] | None = None,
        parameter_axes: Iterable[GenericIndex] | None = None,
    ) -> None:
        self._model = model
        self._overrides: dict[GenericIndex, DomainValue] = dict(overrides or {})

        # Membership check: every override key must belong to this model.
        # GenericIndex.__eq__ is overloaded to return a new index node, so we
        # must use identity (id()) rather than equality for containment checks.
        model_index_ids = {id(i) for i in model.indexes}
        foreign = [idx for idx in self._overrides if id(idx) not in model_index_ids]
        if foreign:
            names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in foreign)
            raise ValueError(
                f"Scenario for model {model.name!r}: {names} "
                f"{'is' if len(foreign) == 1 else 'are'} not part of this model. "
                "Overrides are matched by object identity — check that you are "
                "passing index objects that were created as part of model "
                f"{model.name!r}, not indexes from a different model or a copy."
            )

        # parameter_axes membership check — same identity-based approach as overrides.
        self._parameter_axes: list[GenericIndex] = list(parameter_axes or [])
        foreign_params = [idx for idx in self._parameter_axes if id(idx) not in model_index_ids]
        if foreign_params:
            names = ", ".join(repr(getattr(idx, "name", repr(idx))) for idx in foreign_params)
            raise ValueError(
                f"Scenario for model {model.name!r}: parameter_axes {names} "
                f"{'is' if len(foreign_params) == 1 else 'are'} not part of this model. "
                "parameter_axes are matched by object identity — check that you are "
                "passing index objects that were created as part of model "
                f"{model.name!r}."
            )

        for idx, val in self._overrides.items():
            # Structural constants cannot be overridden.
            if isinstance(idx, ConstIndex):
                raise TypeError(
                    f"Index {idx.name!r} is a structural constant and cannot be overridden in a Scenario. "
                    f"Use Index / TimeseriesIndex for values that vary between scenarios."
                )

            # Domain-carrying Index (including TimeseriesIndex, whose declared
            # axes are (time,)): the override must be an ndarray whose rank
            # matches the declared axes, since each dimension is zipped against
            # one axis, and whose sizes match the axes' declared lengths.
            # Distribution/categorical indexes declare no axes and fall
            # through to their own checks below.
            if isinstance(idx, Index) and idx.axes:
                expected = len(idx.axes)
                if not isinstance(val, np.ndarray) or val.ndim != expected:
                    shape_info = f" with shape {val.shape}" if isinstance(val, np.ndarray) else ""
                    axis_names = ", ".join(ax.name for ax in idx.axes)
                    raise TypeError(
                        f"Override for {type(idx).__name__} {idx.name!r} must be a "
                        f"{expected}-D ndarray over axes ({axis_names}); "
                        f"got {type(val).__name__!r}{shape_info}."
                    )
                validate_value_shape(f"Override for {type(idx).__name__} {idx.name!r}", idx.axes, val.shape)
                continue

            # DistributionIndex: only Distribution override allowed.
            if isinstance(idx, DistributionIndex):
                if not isinstance(val, Distribution):
                    raise TypeError(
                        f"Index {idx.name!r} is distribution-backed; override must be a Distribution, "
                        f"not {type(val).__name__!r}."
                    )
                continue

            # ConditionalDistributionIndex: overrides not supported — the conditional
            # mapping lives in the factory and cannot be replaced by a simple value.
            if isinstance(idx, ConditionalDistributionIndex):
                raise TypeError(
                    f"ConditionalDistributionIndex {idx.name!r} does not support overrides in Scenario. "
                    f"To change the conditional mapping, supply a model variant with a different factory."
                )

            # Categorical indexes: str or list[str] (evidence), dict[str, float] (new probabilities).
            if isinstance(idx, CategoricalIndex | ConditionalCategoricalIndex):
                self._overrides[idx] = _checked_categorical_override(idx, val)
                continue

            # Plain scalar Index: only scalar override allowed (no Distribution, no array).
            if isinstance(idx, Index):
                if isinstance(val, Distribution):
                    raise TypeError(
                        f"Scalar Index {idx.name!r} cannot be overridden with a Distribution; "
                        f"use DistributionIndex for distribution-backed indexes."
                    )
                if isinstance(val, np.ndarray) and val.ndim > 0:
                    raise TypeError(
                        f"Override for scalar Index {idx.name!r} must be a scalar; got ndarray with shape {val.shape}."
                    )

    @property
    def model(self) -> Model | ModelVariant:
        """The wrapped model."""
        return self._model

    @property
    def overrides(self) -> dict[GenericIndex, DomainValue]:
        """A shallow copy of the active override mapping.

        Returns a new dict so that callers cannot mutate the internal state.
        Each key is a :class:`~model.index.GenericIndex`; each value is the
        :data:`~model.index.DomainValue` that shadows the index's own value
        at evaluation time.

        Returns
        -------
        dict[GenericIndex, DomainValue]
            Copy of the overrides passed at construction, or an empty dict
            when no overrides were given.
        """
        return dict(self._overrides)

    @property
    def parameter_axes(self) -> list[GenericIndex]:
        """Indexes declared as PARAMETER axes for this scenario.

        These indexes are excluded from ensemble sampling by
        :class:`~simulation.ensemble.CrossProductEnsemble` and must be
        supplied externally via ``parameters=`` to
        :meth:`~simulation.evaluation.Evaluation.evaluate`.

        :meth:`~simulation.evaluation.Evaluation.evaluate` enforces that
        every entry here is covered by the ``parameters=`` dict.

        Returns
        -------
        list[GenericIndex]
            A copy of the parameter-axes list, or an empty list when none
            were declared.
        """
        return list(self._parameter_axes)

    def effective_distribution(self, idx: GenericIndex) -> Distribution | None:
        """Return the effective :class:`~model.index.Distribution` for *idx*.

        Checks ``overrides`` first; falls back to *idx*'s own frozen
        distribution if it is a :class:`~model.index.DistributionIndex`.
        Returns ``None`` when no distribution is configured.

        Parameters
        ----------
        idx:
            The index to look up.

        Returns
        -------
        Distribution or None
            The effective distribution, or ``None`` if *idx* is not
            distribution-backed (in either the model or any active override).
        """
        val = self._overrides.get(idx)
        if val is not None:
            return val if isinstance(val, Distribution) else None
        if isinstance(idx, DistributionIndex):
            return idx.frozen_distribution
        return None

    def effective_outcomes(self, idx: CategoricalIndex | ConditionalCategoricalIndex) -> dict[str, float] | None:
        """Return the effective outcome probabilities for *idx*.

        Checks ``overrides`` first.  Return value depends on index type and override:

        * :class:`~model.index.CategoricalIndex`, no override → ``idx.outcomes``.
        * Either type, ``dict`` override → the override dict (for a
          :class:`~model.index.ConditionalCategoricalIndex`, its probabilities
          for every outcome of the parents). A ``list`` override of a
          :class:`~model.index.CategoricalIndex` is stored as such a dict.
        * Either type, ``str`` override (concrete pin) → singleton ``{val: 1.0}``.
        * :class:`~model.index.ConditionalCategoricalIndex`, no override or a
          ``list`` override → ``None``: its probabilities depend on its
          parents.

        These are the outcomes the scenario allows, not the conditioned
        distribution: a ``str`` override is evidence that also changes the
        probabilities of the parents (see the class docstring).

        Parameters
        ----------
        idx:
            A :class:`~model.index.CategoricalIndex` or
            :class:`~model.index.ConditionalCategoricalIndex` to look up.

        Returns
        -------
        dict[str, float] or None
            The outcome probability mapping, or ``None`` when *idx* is a
            :class:`~model.index.ConditionalCategoricalIndex` whose
            probabilities depend on its parents.
        """
        val = self._overrides.get(idx)
        if isinstance(val, str):
            return {val: 1.0}
        if isinstance(val, dict):
            return val
        if isinstance(idx, CategoricalIndex):
            return idx.outcomes
        return None  # ConditionalCategoricalIndex with no override: no simple outcomes dict

    def _outcomes_for(
        self, idx: CategoricalIndex | ConditionalCategoricalIndex, **parent_values: str
    ) -> dict[str, float]:
        """Return the probabilities of *idx*'s outcomes allowed by this scenario, not renormalised.

        The probabilities are the model's (``idx.outcomes``, or
        ``idx.outcomes_for(**parent_values)`` for a
        :class:`~model.index.ConditionalCategoricalIndex`), or those of a
        ``dict`` override, which replaces them. A ``str`` or ``list[str]``
        override (evidence) keeps only the outcomes it allows, **without
        renormalising**: their sum is the probability of the evidence given
        the parents, which an ensemble needs to condition the parents on it
        (see *Categorical overrides* in the class docstring). A ``str``
        override on a :class:`~model.index.CategoricalIndex`, which has no
        parents, gives ``{val: 1.0}``: the probability of the evidence is
        then a constant factor, and the index may be weight-free.

        Parameters
        ----------
        idx:
            A categorical index of this scenario's model.
        **parent_values:
            The outcome of each parent, keyed by parent name; required for a
            :class:`~model.index.ConditionalCategoricalIndex` without a
            ``dict`` override.

        Returns
        -------
        dict[str, float]
            The allowed outcomes, in the order of the probabilities they come
            from, with their probabilities.
        """
        val = self._overrides.get(idx)
        if isinstance(val, str) and isinstance(idx, CategoricalIndex):
            return {val: 1.0}
        if isinstance(val, dict):
            base = val
        elif isinstance(idx, ConditionalCategoricalIndex):
            base = idx.outcomes_for(**parent_values)
        else:
            base = idx.outcomes
        if isinstance(val, str):
            return {val: base[val]}
        if isinstance(val, list):
            return {k: p for k, p in base.items() if k in val}
        return dict(base)

    def abstract_indexes(self) -> list[GenericIndex]:
        """Return indexes that are abstract from this scenario's perspective.

        An index is scenario-abstract if the ensemble must sample it:

        * A model-abstract index (``None``-valued or distribution-backed) that
          is **not** concretely overridden by this scenario.
        * A :class:`~model.index.DistributionIndex` overridden with a **different**
          :class:`~model.index.Distribution` — ``effective_distribution`` returns
          the override distribution.
        * A categorical overridden with a ``dict[str, float]`` (new probability
          weights) or a ``list[str]`` (a set of allowed outcomes).

        A categorical fixed to one outcome (a ``str``) is not listed: its value
        is concrete. An ensemble conditioning on it, as
        :class:`~simulation.ensemble.CrossProductEnsemble` does, enumerates it
        all the same (see *Categorical overrides*).

        Indexes whose effective value is a concrete scalar or string (either because
        the model defines them that way, or because the scenario overrides them) are
        excluded: they are handled by :meth:`base_substitutions`.

        Returns
        -------
        list[GenericIndex]
            Indexes that need to be sampled by an ensemble.
        """
        parameter_axis_ids = {id(idx) for idx in self._parameter_axes}
        result: list[GenericIndex] = []

        for idx in self._model.abstract_indexes():
            override = self._overrides.get(idx)
            if override is not None and not isinstance(override, (Distribution, dict, list)):
                # Concretely overridden (scalar or str) — handled by base_substitutions; skip.
                continue
            if id(idx) in parameter_axis_ids:
                # Declared as a PARAMETER axis — supplied externally, not for the ensemble.
                continue
            result.append(idx)

        return result

    def base_substitutions(self) -> dict[graph.Node, np.ndarray]:
        """Collect concrete values for injection into the executor state.

        Iterates over all model indexes, applies overrides, and returns a
        mapping from each index's *graph node* to a ``numpy`` array ready for
        injection.  Only indexes whose effective value is a concrete
        ``float`` or ``np.ndarray`` (not ``None``, not a
        :class:`~model.index.Distribution`) are included.  Constant-node
        indexes (:class:`~model.index.ConstIndex`,
        :class:`~model.index.ConstTimeseriesIndex`) are skipped because
        their values are already baked into the graph.

        The returned dict is intended to be merged into the executor
        :class:`~engine.numpybackend.executor.State` as the *initial* state
        before running the plan, but **must not** be added to the
        ``substituted_nodes`` set — the shape-normalisation pass treats these
        injected values as "untouched" scalars/timeseries, prepending the
        correct number of leading singleton dimensions automatically.

        Returns
        -------
        dict[graph.Node, np.ndarray]
            Maps each placeholder graph node to its concrete value array.
        """
        subs: dict[graph.Node, np.ndarray] = {}
        for idx in self._model.indexes:
            if isinstance(idx, ConstIndex):
                continue  # value already baked into the graph as a constant node

            # Determine the effective value: override takes precedence.
            val: DomainValue | graph.Node | None = self._overrides.get(idx)
            if val is None and isinstance(idx, Index):
                val = idx.concrete_default  # type: ignore[assignment]  # Scalar ⊄ DomainValue

            if val is None or isinstance(val, (Distribution, dict, list, graph.Node)):
                continue  # no concrete value or formula node; ensemble's responsibility

            subs[idx.node] = np.asarray(val)
        return subs


def _checked_categorical_override(
    idx: CategoricalIndex | ConditionalCategoricalIndex, val: object
) -> str | list[str] | dict[str, float]:
    """Validate a categorical override and return the form the scenario stores.

    A ``str`` must be in the support. A ``list[str]`` must be a non-empty
    subset of the support without repetitions; for a :class:`CategoricalIndex`
    it is stored as the model probabilities renormalised over it (equivalent
    to conditioning on it, for an index without parents), for a
    :class:`ConditionalCategoricalIndex` as the list itself, since its
    probabilities depend on the parents. A ``dict[str, float]`` must have
    keys in the support and strictly positive probabilities summing to 1.0.
    """
    kind = type(idx).__name__
    support = idx.support
    if isinstance(val, str):
        if val not in support:
            raise ValueError(f"Override {val!r} is not in the support of {kind} {idx.name!r}: {support!r}.")
        return val
    if isinstance(val, list):
        if not val:
            raise ValueError(f"Override list for {kind} {idx.name!r} must not be empty.")
        unknown = [v for v in val if v not in support]
        if unknown:
            raise ValueError(
                f"Override list for {kind} {idx.name!r} contains outcomes outside its support "
                f"{sorted(support)!r}: {sorted(unknown)!r}."
            )
        repeated = sorted({v for v in val if val.count(v) > 1})
        if repeated:
            raise ValueError(f"Override list for {kind} {idx.name!r} repeats outcomes: {repeated!r}.")
        if isinstance(idx, CategoricalIndex):
            total = sum(idx.outcomes[v] for v in val)
            return {v: idx.outcomes[v] / total for v in val}
        return list(val)
    if isinstance(val, dict):
        keys = set(val)
        if not keys:
            raise ValueError(f"Override dict for {kind} {idx.name!r} must not be empty.")
        extra = keys - set(support)
        if extra:
            raise ValueError(
                f"Override dict for {kind} {idx.name!r} contains keys outside its support "
                f"{sorted(support)!r}: {sorted(extra)!r}."
            )
        non_positive = [k for k, p in val.items() if p <= 0]
        if non_positive:
            raise ValueError(
                f"Override dict for {kind} {idx.name!r}: all probabilities must be strictly "
                f"positive; non-positive keys: {non_positive}."
            )
        if not np.isclose(sum(val.values()), 1.0):
            raise ValueError(
                f"Override dict for {kind} {idx.name!r}: probabilities must sum to 1.0; got {sum(val.values())}."
            )
        return dict(val)
    raise TypeError(
        f"Override for {kind} {idx.name!r} must be a str (an outcome), list[str] (a set of outcomes) "
        f"or dict[str, float] (new probabilities); got {type(val).__name__!r}."
    )
