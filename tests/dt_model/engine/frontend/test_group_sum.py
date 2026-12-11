"""Building group_sum nodes: the axes of the result and the checks made when the node is created."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model.axes import DOMAIN, PARAMETER, Axis, DomainAxis, SetType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize

LABELS = ("a", "b", "c")
NODE = DomainAxis("node", type=SetType(labels=LABELS))
SIZED = DomainAxis("sized", type=SetType(length=3))
EDGE = Axis("edge", DOMAIN)
MODE = Axis("mode", DOMAIN)
TIME = Axis("time", DOMAIN)
PLOT = Axis("plot", DOMAIN)


def _values(*axes):
    return graph.placeholder("values").broadcast(*axes)


def _codes(*axes):
    return graph.placeholder("codes").broadcast(*axes)


class TestOutputAxes:
    """The result carries the axes of the values and the codes, the axes added up along replaced by the axis."""

    def test_entity_axis_is_replaced(self):
        """The receiving axis replaces the entity axis; the other axes of the values remain."""
        node = graph.group_sum(_values(TIME, EDGE, MODE), _codes(EDGE), NODE)
        assert set(node.output_axes) == {TIME, NODE, MODE}
        assert node.over == (EDGE,)

    def test_values_without_the_entity_axis(self):
        """A value constant along the entities is added once per entity: a count, for 1."""
        node = graph.group_sum(1, _codes(EDGE), NODE)
        assert node.output_axes == (NODE,)

    def test_codes_axes_not_added_up_along_remain(self):
        """Codes varying along time as well: with over=EDGE, the result varies along time."""
        node = graph.group_sum(_values(EDGE), _codes(EDGE, TIME), NODE, over=EDGE)
        assert node.output_axes == (NODE, TIME)

    def test_several_axes_added_up_along(self):
        """over= may list several axes; the receiving axis replaces them all."""
        node = graph.group_sum(_values(PLOT, MODE, EDGE), _codes(PLOT, EDGE), NODE, over=(PLOT, EDGE))
        assert node.output_axes == (NODE, MODE)
        assert node.axis_arguments == (NODE, PLOT, EDGE)

    def test_over_refines_the_carried_axis(self):
        """A type given on an axis in over= applies to the axis the codes carry."""
        typed = DomainAxis("edge", type=SetType(length=4))
        node = graph.group_sum(_values(EDGE), _codes(EDGE), NODE, over=typed)
        assert getattr(node.over[0], "type", None) == typed.type

    def test_unlabelled_axis_with_a_length(self):
        """An axis declaring a length without labels receives sums at integer positions."""
        node = graph.group_sum(_values(EDGE), _codes(EDGE), SIZED)
        assert node.output_axes == (SIZED,)

    @pytest.mark.parametrize(
        "axis",
        [
            pytest.param(Axis("node", DOMAIN), id="untyped"),
            pytest.param(DomainAxis("node", type=SetType()), id="set-without-length"),
        ],
    )
    def test_axis_without_a_length(self, axis):
        """The axis may be generic: the evaluation gives its length; the result carries it as passed."""
        node = graph.group_sum(_values(EDGE), _codes(EDGE), axis)
        assert node.output_axes == (axis,)
        assert getattr(node.output_axes[0], "type", None) == getattr(axis, "type", None)

    def test_node_method_and_dependencies(self):
        """Node.group_sum builds the node; the values and the codes are its dependencies."""
        values, codes = _values(EDGE), _codes(EDGE)
        node = values.group_sum(codes, NODE)
        assert isinstance(node, graph.group_sum)
        assert set(linearize.forest(node)) >= {values, codes}


class TestInvalidNodes:
    """Errors raised when the node is created."""

    def test_axis_must_be_domain(self):
        """A PARAMETER axis cannot receive the sums."""
        with pytest.raises(ValueError, match=r"only DOMAIN axes can receive .* PARAMETER axis"):
            graph.group_sum(_values(EDGE), _codes(EDGE), Axis("p", PARAMETER))

    def test_values_must_not_carry_the_axis(self):
        """The values are added up into the axis, so they do not vary along it."""
        with pytest.raises(ValueError, match=r"the values carry axis 'node'"):
            graph.group_sum(_values(EDGE, NODE), _codes(EDGE), NODE)

    def test_codes_must_not_carry_the_axis(self):
        """The codes name members of the axis, so they do not vary along it."""
        with pytest.raises(ValueError, match=r"the codes carry axis 'node'"):
            graph.group_sum(_values(EDGE), _codes(EDGE, NODE), NODE)

    @pytest.mark.parametrize(
        ("codes", "message"),
        [
            pytest.param(_codes(EDGE, TIME), r"carry DOMAIN axes \(edge, time\); name the axes", id="several"),
            pytest.param(graph.constant("a"), r"the codes carry no DOMAIN axis to add up along", id="none"),
        ],
    )
    def test_over_needed_unless_one_axis(self, codes, message):
        """over= may be omitted only when the codes carry exactly one DOMAIN axis."""
        with pytest.raises(ValueError, match=message):
            graph.group_sum(_values(EDGE), codes, NODE)

    @pytest.mark.parametrize(
        ("over", "message"),
        [
            pytest.param((), r"over= lists no axis", id="empty"),
            pytest.param((EDGE, EDGE), r"over=\(edge, edge\) lists an axis more than once", id="twice"),
            pytest.param(Axis("p", PARAMETER), r"only DOMAIN axes can be added up along", id="parameter"),
            pytest.param(MODE, r"the codes do not carry axis 'mode' \(they carry \(edge,\)\)", id="not-in-codes"),
        ],
    )
    def test_invalid_over(self, over, message):
        """Each axis in over= is a distinct DOMAIN axis the codes carry."""
        with pytest.raises(ValueError, match=message):
            graph.group_sum(_values(EDGE, MODE), _codes(EDGE), NODE, over=over)

    def test_over_must_list_axes(self):
        """An axis name instead of an axis is rejected."""
        with pytest.raises(TypeError, match=r"over= takes an axis or a sequence of axes"):
            graph.group_sum(_values(EDGE), _codes(EDGE), NODE, over="edge")  # type: ignore[arg-type]

    def test_axis_type_conflict(self):
        """The axes of the values and the codes must agree in type."""
        with pytest.raises(ValueError):
            graph.group_sum(
                _values(DomainAxis("edge", type=SetType(length=3))),
                _codes(DomainAxis("edge", type=SetType(length=4))),
                NODE,
            )


def _constant_codes(values):
    return graph.array_constant(np.asarray(values), axes=(EDGE,))


class TestConstantCodes:
    """Constant codes are checked when the node is created, as for take."""

    @pytest.mark.parametrize(
        ("axis", "codes", "message"),
        [
            pytest.param(NODE, ["a", "z"], r"group_sum: codes \['z'\] are not labels of axis 'node'", id="unknown"),
            pytest.param(NODE, [0, 1], r"group_sum: axis 'node' declares labels", id="integers-on-labelled"),
            pytest.param(SIZED, [0.5], r"group_sum: axis 'sized' declares no labels", id="floats"),
            pytest.param(SIZED, [0, 3], r"group_sum: positions \[3\] are outside axis 'sized' \(0 to 2\)", id="beyond"),
            pytest.param(
                DomainAxis("empty", type=SetType(length=0)),
                [0],
                r"positions \[0\] are outside axis 'empty' \(it has no members\)",
                id="empty-axis",
            ),
        ],
    )
    def test_invalid_codes(self, axis, codes, message):
        """Invalid constant codes raise, naming the operator, the codes and the axis."""
        with pytest.raises(ValueError, match=message):
            graph.group_sum(_values(EDGE), _constant_codes(codes), axis)

    @pytest.mark.parametrize(
        ("axis", "codes"),
        [
            pytest.param(NODE, ["c", "a", "c"], id="labels"),
            pytest.param(SIZED, [2, 0, 2], id="positions"),
            pytest.param(NODE, np.array([], dtype=str), id="empty"),
            pytest.param(SIZED, np.array([]), id="empty-float"),
            pytest.param(SIZED, ["a", "z"], id="labels-left-to-the-evaluation"),
            pytest.param(DomainAxis("node", type=SetType()), [7, 0], id="positions-without-length"),
        ],
    )
    def test_valid_codes(self, axis, codes):
        """Codes valid for the axis passed, or that the evaluation may make valid, are accepted."""
        graph.group_sum(1.0, _constant_codes(codes), axis)
