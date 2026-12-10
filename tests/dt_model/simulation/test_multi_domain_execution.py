"""End-to-end evaluation of models carrying several DOMAIN axes."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import (
    ConstIndex,
    Evaluation,
    Index,
    Model,
    Scenario,
    define,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.axes import (
    DOMAIN,
    TIME_AXIS,
    Axis,
    DomainAxis,
    SequenceType,
    SetType,
    SpaceType,
    TimeType,
)
from civic_digital_twins.dt_model.engine.frontend import graph
from civic_digital_twins.dt_model.engine.numpybackend.executor import align_to_domain_block

X = Axis("x", DOMAIN)
Y = Axis("y", DOMAIN)


def _evaluate(model):
    return Evaluation(Scenario(model)).evaluate(ensemble=None)


def test_two_domain_axes_evaluate_and_name_every_dimension():
    """A (x, y) model evaluates, and the result layout names both axes with their sizes."""

    @define("Field")
    class FieldModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            scaled: Index

        def compute(self, inputs):
            field = ConstIndex("field", np.arange(6.0).reshape(2, 3), axes=(X, Y))
            return FieldModel.Outputs(scaled=Index("scaled", field * 2.0))

    m = FieldModel(inputs=FieldModel.Inputs())
    result = _evaluate(m)
    assert result.layout.entries == ((X, 2), (Y, 3))
    assert np.array_equal(result[m.outputs.scaled], np.arange(6.0).reshape(2, 3) * 2.0)


def test_reduction_targets_the_axis_it_names():
    """With two DOMAIN axes, reducing y collapses y — not simply the last dimension."""

    @define("Reduce")
    class ReduceModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            over_x: Index
            over_y: Index

        def compute(self, inputs):
            field = ConstIndex("field", np.arange(6.0).reshape(2, 3), axes=(X, Y))
            return ReduceModel.Outputs(
                over_x=Index("over_x", field.sum(axis=X)),
                over_y=Index("over_y", field.sum(axis=Y)),
            )

    m = ReduceModel(inputs=ReduceModel.Inputs())
    result = _evaluate(m)
    assert np.array_equal(result[m.outputs.over_x].ravel(), [3.0, 5.0, 7.0])
    assert np.array_equal(result[m.outputs.over_y].ravel(), [3.0, 12.0])


def test_lower_rank_operand_aligns_to_its_own_axis():
    """An x-only operand broadcasts along x, not onto the trailing axis.

    This is the case a single ``has_timeseries`` boolean could not express: an
    ``(x,)`` value is right-aligned by numpy onto ``y`` unless it is padded to
    the full domain block first.
    """

    @define("Weighted")
    class WeightedModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            weighted: Index

        def compute(self, inputs):
            field = ConstIndex("field", np.ones((2, 3)), axes=(X, Y))
            wx = ConstIndex("wx", np.array([10.0, 20.0]), axes=(X,))
            return WeightedModel.Outputs(weighted=Index("weighted", field * wx))

    m = WeightedModel(inputs=WeightedModel.Inputs())
    result = _evaluate(m)
    assert np.array_equal(result[m.outputs.weighted], [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])


def test_non_canonical_declaration_order_is_permuted_into_the_layout():
    """Declaring axes as (y, x) still yields a canonically ordered (x, y) result."""

    @define("Transposed")
    class TransposedModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            # Array shape matches the declared (y, x) order: 3 rows of y, 2 of x.
            tr = ConstIndex("tr", np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), axes=(Y, X))
            return TransposedModel.Outputs(out=Index("out", tr * 1.0))

    m = TransposedModel(inputs=TransposedModel.Inputs())
    result = _evaluate(m)
    assert result.layout.entries == ((X, 2), (Y, 3))
    assert np.array_equal(result[m.outputs.out], [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])


def test_time_combines_with_a_spatial_axis():
    """Time is not special: it takes its canonical slot beside another DOMAIN axis."""

    @define("SpaceTime")
    class SpaceTimeModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            ts = ConstIndex("ts", np.array([1.0, 2.0]), axes=(TIME_AXIS,))
            space = ConstIndex("space", np.array([10.0, 20.0, 30.0]), axes=(X,))
            return SpaceTimeModel.Outputs(out=Index("out", ts * space, axes=(TIME_AXIS, X)))

    m = SpaceTimeModel(inputs=SpaceTimeModel.Inputs())
    result = _evaluate(m)
    # Canonical order is by axis name: "time" < "x".
    assert result.layout.entries == ((TIME_AXIS, 2), (X, 3))
    assert np.array_equal(result[m.outputs.out], [[10.0, 20.0, 30.0], [20.0, 40.0, 60.0]])


class TestAlignToDomainBlock:
    """Unit coverage for the alignment primitive the executor applies to leaves."""

    def test_absent_axes_become_singletons(self):
        """A value carrying only x is padded to the full (x, y) block."""
        arr = np.array([1.0, 2.0])
        assert align_to_domain_block(arr, (X,), (X, Y)).shape == (2, 1)

    def test_present_axes_keep_their_sizes(self):
        """A value carrying both axes is unchanged when already canonical."""
        arr = np.zeros((2, 3))
        assert align_to_domain_block(arr, (X, Y), (X, Y)).shape == (2, 3)

    def test_leading_dimensions_are_preserved(self):
        """PARAMETER/ENSEMBLE dimensions ahead of the domain block are untouched."""
        arr = np.zeros((5, 2))
        assert align_to_domain_block(arr, (X,), (X, Y)).shape == (5, 2, 1)

    def test_no_domain_axes_is_a_no_op(self):
        """A scalar evaluation leaves values alone."""
        arr = np.zeros((5,))
        assert align_to_domain_block(arr, (), ()).shape == (5,)

    def test_domain_carrying_node_in_a_scalar_evaluation_is_rejected(self):
        """An evaluation declaring no DOMAIN axes cannot place a domain-carrying value.

        This is the same failure as an unknown axis, and must not be masked by
        the empty-``domain_axes`` shortcut: silently returning the value would
        leave an unpadded dimension for broadcasting to misalign later.
        """
        from civic_digital_twins.dt_model.engine.numpybackend.executor import UnsupportedOperation

        with pytest.raises(UnsupportedOperation, match="not among"):
            align_to_domain_block(np.zeros((3,)), (X,), ())

    def test_unknown_axis_is_rejected(self):
        """An axis the evaluation does not carry cannot be placed."""
        from civic_digital_twins.dt_model.engine.numpybackend.executor import UnsupportedOperation

        with pytest.raises(UnsupportedOperation, match="not among"):
            align_to_domain_block(np.zeros((2,)), (Y,), (X,))

    def test_declared_sequence_length_is_enforced(self):
        """A SequenceType axis with length enforces dimension size (or singleton broadcast)."""
        t = DomainAxis("t", type=SequenceType(length=4))

        assert align_to_domain_block(np.zeros((4,)), (t,), (t,)).shape == (4,)
        assert align_to_domain_block(np.zeros((1,)), (t,), (t,)).shape == (1,)
        with pytest.raises(ValueError, match="declares length=4"):
            align_to_domain_block(np.zeros((3,)), (t,), (t,))

    def test_declared_space_length_is_enforced(self):
        """SpaceType inherits the same length check as SequenceType."""
        x_len = DomainAxis("x_len", type=SpaceType(spacing=1.0, length=2))

        with pytest.raises(ValueError, match="declares length=2"):
            align_to_domain_block(np.zeros((3,)), (x_len,), (x_len,))

    def test_undefined_sequence_length_stays_unconstrained(self):
        """No declared length means shape is unconstrained beyond normal axis placement rules."""
        t = DomainAxis("t", type=SequenceType())
        assert align_to_domain_block(np.zeros((7,)), (t,), (t,)).shape == (7,)


def test_array_placeholder_without_a_value_names_its_axes():
    """The missing-value diagnostic identifies which domain-carrying placeholder is unset."""
    from civic_digital_twins.dt_model.engine.frontend import graph, linearize
    from civic_digital_twins.dt_model.engine.numpybackend import executor

    node = graph.array_placeholder("field", (X, Y))
    state = executor.State({}, domain_axes=(X, Y))
    with pytest.raises(executor.PlaceholderValueNotProvided, match=r"array placeholder 'field'.*\['x', 'y'\]"):
        executor.evaluate_nodes(state, *linearize.forest(node))


# ---------------------------------------------------------------------------
# Injected (placeholder-backed) domain-carrying indexes
# ---------------------------------------------------------------------------


@define("Injected")
class _InjectedModel(Model):
    @inputs
    class Inputs:
        field: Index

    @outputs
    class Outputs:
        doubled: Index
        over_x: Index

    def compute(self, inputs):
        doubled = Index("doubled", inputs.field * 2.0)
        return _InjectedModel.Outputs(doubled=doubled, over_x=Index("over_x", doubled.sum(axis=X)))


def _injected_model():
    field = Index("field", np.arange(6.0).reshape(2, 3), axes=(X, Y))
    return field, _InjectedModel(inputs=_InjectedModel.Inputs(field=field))


def test_placeholder_backed_domain_index_uses_its_default():
    """A domain-carrying placeholder evaluates from the default supplied at construction."""
    _, m = _injected_model()
    result = _evaluate(m)
    assert result.layout.entries == ((X, 2), (Y, 3))
    assert np.array_equal(result[m.outputs.doubled], np.arange(6.0).reshape(2, 3) * 2.0)


def test_scenario_override_of_a_domain_carrying_index():
    """A Scenario override replaces the whole field and flows through the formula."""
    field, m = _injected_model()
    override = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    result = Evaluation(Scenario(m, overrides={field: override})).evaluate(ensemble=None)
    assert np.array_equal(result[m.outputs.doubled], override * 2.0)
    assert np.array_equal(result[m.outputs.over_x].ravel(), [6.0, 6.0, 6.0])


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.array([1.0, 2.0]), id="too-few-dimensions"),
        pytest.param(np.zeros((2, 3, 1)), id="too-many-dimensions"),
        pytest.param(5.0, id="not-an-array"),
    ],
)
def test_override_rank_must_match_declared_axes(bad):
    """Each declared axis is zipped against one dimension, so the rank must agree."""
    field, m = _injected_model()
    with pytest.raises(TypeError, match=r"must be a 2-D ndarray over axes \(x, y\)"):
        Scenario(m, overrides={field: bad})


def test_override_size_must_match_declared_length():
    """An override is checked against the declared lengths of its axes, like a constructor value."""
    zone = DomainAxis("zone")
    hour = DomainAxis("hour", type=SequenceType(length=24))

    @define("Hourly")
    class Hourly(Model):
        @inputs
        class Inputs:
            inflow: Index

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            return Hourly.Outputs(out=Index("out", inputs.inflow * 1.0))

    inflow = Index("inflow", np.zeros((3, 24)), axes=(zone, hour))
    m = Hourly(inputs=Hourly.Inputs(inflow=inflow))
    Scenario(m, overrides={inflow: np.ones((3, 1))})  # size 1: constant along hour
    with pytest.raises(
        ValueError,
        match=r"^Override for Index 'inflow': axis 'hour' declares length=24, but the value has size 3",
    ):
        Scenario(m, overrides={inflow: np.ones((24, 3))})


def test_timeseries_override_message_still_describes_the_time_axis():
    """The generalized gate keeps naming the axis a TimeseriesIndex declares."""

    @define("TsOnly")
    class TsModel(Model):
        @inputs
        class Inputs:
            ts: Index

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            return TsModel.Outputs(out=Index("out", inputs.ts * 1.0))

    from civic_digital_twins.dt_model import TimeseriesIndex

    ts = TimeseriesIndex("ts", np.array([1.0, 2.0]))
    m = TsModel(inputs=TsModel.Inputs(ts=ts))
    with pytest.raises(TypeError, match=r"must be a 1-D ndarray over axes \(time\)"):
        Scenario(m, overrides={ts: np.zeros((2, 2))})


def test_injected_lower_rank_value_aligns_to_its_own_axis():
    """An injected x-only value broadcasts along x, not onto the trailing axis."""

    @define("MixedInjected")
    class MixedModel(Model):
        @inputs
        class Inputs:
            field: Index
            wx: Index

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            return MixedModel.Outputs(out=Index("out", inputs.field * inputs.wx))

    field = Index("field", np.ones((2, 3)), axes=(X, Y))
    wx = Index("wx", np.array([10.0, 20.0]), axes=(X,))
    m = MixedModel(inputs=MixedModel.Inputs(field=field, wx=wx))
    result = _evaluate(m)
    assert np.array_equal(result[m.outputs.out], [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])


def test_dropped_domain_carrying_index_is_reported_at_construction():
    """An unsurfaced domain-carrying placeholder is caught like any other dropped index.

    The guard matched only scalar and timeseries placeholders, so a index over a
    non-time axis slipped through and failed much later, as an opaque missing-value
    error during evaluation.
    """

    @define("DroppedDomain")
    class DroppedModel(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            hidden = Index("hidden", axes=(X,))  # never surfaced via Inputs/Outputs/Expose
            return DroppedModel.Outputs(out=Index("out", hidden * 2.0))

    with pytest.raises(ValueError, match="not declared|not de"):
        DroppedModel(inputs=DroppedModel.Inputs())


def test_labelled_set_axis_results_can_be_read_by_label():
    """A result over a SetType(labels=...) axis is selected by label, and the layout keeps the labels."""
    zone = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))

    @define("Zones")
    class Zones(Model):
        @inputs
        class Inputs:
            capacity: Index

        @outputs
        class Outputs:
            load: Index

        def compute(self, inputs):
            return Zones.Outputs(load=Index("load", 500.0 / inputs.capacity, axes=(zone,)))

    m = Zones(inputs=Zones.Inputs(capacity=Index("capacity", np.array([1000.0, 800.0, 500.0]), axes=(zone,))))
    load = Evaluation(Scenario(m)).evaluate().expected(m.outputs.load)
    assert load.labels == {"zone": ("centre", "north", "south")}
    assert float(load.sel(zone="north").values) == pytest.approx(0.625)


@pytest.mark.parametrize("labelled_first", [True, False])
def test_same_name_axes_are_merged_across_unrelated_outputs(labelled_first):
    """Two outputs over the same axis, one labelled and one untyped, both read labels, in either order."""
    labelled = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))
    untyped = DomainAxis("zone")
    first, second = (labelled, untyped) if labelled_first else (untyped, labelled)

    @define("Zones")
    class Zones(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            a: Index
            b: Index

        def compute(self, inputs):
            return Zones.Outputs(
                a=Index("a", np.array([1.0, 2.0, 3.0]), axes=(first,)),
                b=Index("b", np.array([10.0, 20.0, 30.0]), axes=(second,)),
            )

    m = Zones(inputs=Zones.Inputs())
    result = _evaluate(m)
    assert result.layout.axes[0] is labelled
    assert float(result.expected(m.outputs.b).sel(zone="south").values) == 30.0


def test_conflicting_same_name_axes_across_unrelated_outputs_raise():
    """Unrelated outputs over same-name axes of conflicting types fail at evaluation."""

    @define("Clash")
    class Clash(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            a: Index
            b: Index

        def compute(self, inputs):
            return Clash.Outputs(
                a=Index("a", np.zeros(24), axes=(DomainAxis("t", type=SequenceType(length=24)),)),
                b=Index("b", np.zeros(4), axes=(DomainAxis("t", type=SequenceType(length=4)),)),
            )

    with pytest.raises(ValueError, match=r"axis 't' is declared with conflicting types"):
        _evaluate(Clash(inputs=Clash.Inputs()))


TIME3 = DomainAxis("time", type=TimeType(length=3))


def _sum_over_time3(value):
    """Evaluate the sum of *value* (over the untyped time axis) along an axis argument declaring length 3."""

    @define("Total")
    class Total(Model):
        @inputs
        class Inputs:
            v: Index

        @outputs
        class Outputs:
            total: Index

        def compute(self, inputs):
            return Total.Outputs(total=Index("total", inputs.v.sum(axis=TIME3)))

    m = Total(inputs=Total.Inputs(v=Index("v", value, axes=(TIME_AXIS,))))
    return float(_evaluate(m).expected(m.outputs.total).values)


def test_axis_argument_length_applies_to_the_evaluation():
    """A length declared on an operator's axis argument is the axis's length: a size-1 value is read at it."""
    assert _sum_over_time3(np.full(1, 2.0)) == 6.0


def test_value_disagreeing_with_an_axis_argument_length_raises():
    """A value whose size is neither 1 nor the length an axis argument declares is an error naming it."""
    with pytest.raises(ValueError, match=r"'v': axis 'time' declares length=3, but got dimension size 4"):
        _sum_over_time3(np.ones(4))


@pytest.mark.xfail(
    reason="shift, roll, diff and cumulative require an ordered axis, and only SetType axes carry labels", strict=True
)
def test_axis_argument_labels_reach_the_result():
    """Labels declared on an operator's axis argument label the result, though the operand's axis is untyped."""
    zone = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))
    load = ConstIndex("load", np.array([1.0, 2.0, 3.0]), axes=(DomainAxis("zone"),))
    m, result = _evaluate_output(lambda: Index("running", load.cumulative(axis=zone)))
    assert float(result.expected(m.outputs.out).sel(zone="north").values) == 3.0


def test_labels_declared_on_a_formula_reach_the_result():
    """A formula over an untyped axis, declared over a labelled one, is read by label."""
    labelled = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))

    @define("Declared")
    class Declared(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            load: Index

        def compute(self, inputs):
            raw = ConstIndex("raw", np.array([1.0, 2.0, 3.0]), axes=(DomainAxis("zone"),))
            return Declared.Outputs(load=Index("load", raw * 10.0, axes=(labelled,)))

    m = Declared(inputs=Declared.Inputs())
    load = _evaluate(m).expected(m.outputs.load)
    assert load.labels == {"zone": ("centre", "north", "south")}
    assert float(load.sel(zone="south").values) == 30.0


def test_conflicting_declarations_on_one_formula_fail_at_evaluation():
    """Two outputs declaring conflicting labels over one untyped formula fail when evaluated together."""

    @define("TwoViews")
    class TwoViews(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            ns: Index
            sn: Index

        def compute(self, inputs):
            raw = ConstIndex("raw", np.array([1.0, 2.0]), axes=(DomainAxis("zone"),))
            return TwoViews.Outputs(
                ns=Index("ns", raw * 1.0, axes=(DomainAxis("zone", type=SetType(labels=("n", "s"))),)),
                sn=Index("sn", raw * 1.0, axes=(DomainAxis("zone", type=SetType(labels=("s", "n"))),)),
            )

    with pytest.raises(ValueError, match=r"axis 'zone' is declared with conflicting types .*different labels"):
        _evaluate(TwoViews(inputs=TwoViews.Inputs()))


# ---------------------------------------------------------------------------
# DOMAIN extents, resolved before execution
# ---------------------------------------------------------------------------


def _evaluate_output(build):
    """Evaluate a one-output model whose output *build()* returns; return (model, result)."""

    @define("Probe")
    class Probe(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            out: Index

        def compute(self, inputs):
            return Probe.Outputs(out=build())

    m = Probe(inputs=Probe.Inputs())
    return m, _evaluate(m)


def test_extent_comes_from_the_declared_length_when_no_value_varies():
    """An axis declaring length=4, carried by size-1 values only, has extent 4."""
    hour = DomainAxis("hour", type=SequenceType(length=4))
    _, result = _evaluate_output(lambda: Index("out", ConstIndex("c", 10.0).node.broadcast(hour), axes=(hour,)))
    assert result.layout.entries == ((hour, 4),)
    assert result._state.domain_extents == (4,)


def test_extent_comes_from_the_labels():
    """A labelled set axis has as many positions as labels."""
    zone = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))
    _, result = _evaluate_output(lambda: Index("out", ConstIndex("c", np.array([1.0]), axes=(zone,)) * 2.0))
    assert result.layout.entries == ((zone, 3),)


def test_extent_is_inferred_from_the_values_carrying_the_axis():
    """Without a declaration, the extent is the common size other than 1 among the values."""
    x = DomainAxis("x")
    _, result = _evaluate_output(
        lambda: Index("out", ConstIndex("a", np.array([1.0]), axes=(x,)) + ConstIndex("b", np.arange(5.0), axes=(x,)))
    )
    assert result.layout.entries == ((x, 5),)


def test_extent_is_one_when_every_value_has_size_one():
    """Without a declaration, an axis carried only at size 1 has extent 1."""
    x = DomainAxis("x")
    _, result = _evaluate_output(lambda: Index("out", ConstIndex("a", np.array([7.0]), axes=(x,)) * 1.0))
    assert result.layout.entries == ((x, 1),)


def test_axis_without_extent_raises():
    """An axis reached only through .broadcast(), declaring no length, cannot be evaluated."""
    hour = DomainAxis("hour")
    with pytest.raises(ValueError, match=r"DOMAIN axis 'hour' has no length: no value carries it"):
        _evaluate_output(lambda: Index("out", ConstIndex("c", 10.0).node.broadcast(hour), axes=(hour,)))


def test_values_disagreeing_on_an_axis_size_raise():
    """Two values carrying one axis at different sizes (other than 1) are rejected before execution."""
    x = DomainAxis("x")
    with pytest.raises(
        ValueError, match=r"DOMAIN axis 'x' has different sizes in different values \('a' has 3, 'b' has 4\)"
    ):
        _evaluate_output(
            lambda: Index("out", ConstIndex("a", np.zeros(3), axes=(x,)) + ConstIndex("b", np.zeros(4), axes=(x,)))
        )


def test_size_disagreement_names_unnamed_values_by_node_id():
    """A value without a name is identified by its node id."""
    x = DomainAxis("x")
    anonymous = graph.array_constant(np.zeros(4), axes=(x,))
    with pytest.raises(ValueError, match=rf"'a' has 3, 'n{anonymous.id}' has 4"):
        _evaluate_output(lambda: Index("out", ConstIndex("a", np.zeros(3), axes=(x,)) + anonymous))


def test_reduction_over_a_broadcast_axis_uses_the_declared_length():
    """Summing a constant broadcast over an axis declaring length=4 counts four positions (#296)."""
    hour = DomainAxis("hour", type=SequenceType(length=4))
    m, result = _evaluate_output(lambda: Index("out", ConstIndex("c", 10.0).node.broadcast(hour).sum(hour)))
    assert float(np.squeeze(result[m.outputs.out])) == 40.0


def test_reduction_over_a_broadcast_axis_uses_the_inferred_length():
    """Without a declaration, the length comes from another value carrying the axis (#296)."""
    hour = DomainAxis("hour")

    def build():
        constant = ConstIndex("c", 10.0).node.broadcast(hour).sum(hour)
        hourly = ConstIndex("h", np.zeros(3), axes=(hour,)).node.sum(hour)
        return Index("out", constant + hourly)

    m, result = _evaluate_output(build)
    assert float(np.squeeze(result[m.outputs.out])) == 30.0


def test_shift_of_a_compressed_value_fills_only_the_exposed_position():
    """A value constant along an axis, shifted by one, keeps its value everywhere but the first position."""
    hour = DomainAxis("hour", type=SequenceType(length=4))
    m, result = _evaluate_output(
        lambda: Index("out", ConstIndex("c", np.array([10.0]), axes=(hour,)).shift(1, axis=hour))
    )
    np.testing.assert_array_equal(result[m.outputs.out], [0.0, 10.0, 10.0, 10.0])
