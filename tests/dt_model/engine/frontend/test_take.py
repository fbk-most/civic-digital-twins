"""Building take nodes: the axes of the result and the checks made when the node is created."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model.axes import DOMAIN, PARAMETER, Axis, DomainAxis, SetType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize

LABELS = ("oak", "pine", "lime")
SPECIES = DomainAxis("species", type=SetType(labels=LABELS))
KIND = Axis("kind", DOMAIN)
TREE = Axis("tree", DOMAIN)
PLOT = Axis("plot", DOMAIN)
TIME = Axis("time", DOMAIN)


def _table(*axes):
    return graph.placeholder("table").broadcast(*axes)


def _codes(*axes):
    return graph.placeholder("codes").broadcast(*axes)


class TestOutputAxes:
    """The result carries the table's axes, the looked-up axis replaced by the axes of the codes."""

    def test_axis_is_replaced_in_place(self):
        """The codes' axes take the place of the looked-up axis."""
        node = graph.take(_table(TIME, SPECIES, KIND), _codes(TREE), SPECIES)
        assert node.output_axes == (TIME, TREE, KIND)

    def test_codes_over_several_axes(self):
        """Codes over two entity axes give a result over both."""
        node = graph.take(_table(SPECIES), _codes(PLOT, TREE), SPECIES)
        assert node.output_axes == (PLOT, TREE)

    def test_axis_shared_by_table_and_codes_appears_once(self):
        """A table over (species, tree) read at each tree's species: one value per tree."""
        node = graph.take(_table(SPECIES, TREE), _codes(TREE), SPECIES)
        assert node.output_axes == (TREE,)

    def test_scalar_code(self):
        """One code for everything: the table's other axes remain."""
        node = graph.take(_table(SPECIES, TIME), "pine", SPECIES)
        assert node.output_axes == (TIME,)

    def test_axis_argument_refines_the_carried_axis(self):
        """Labels given on the axis argument apply to an unlabelled carried axis."""
        node = graph.take(_table(Axis("species", DOMAIN)), _codes(TREE), SPECIES)
        assert getattr(node.axis, "type", None) == SPECIES.type
        assert node.axis_arguments == (node.axis,)

    def test_node_method_and_dependencies(self):
        """Node.take builds the node; the table and the codes are its dependencies."""
        table, codes = _table(SPECIES), _codes(TREE)
        node = table.take(codes, SPECIES)
        assert isinstance(node, graph.take)
        assert set(linearize.forest(node)) >= {table, codes}


class TestInvalidNodes:
    """Errors raised when the node is created."""

    def test_axis_must_be_domain(self):
        """A PARAMETER axis cannot be looked up along."""
        with pytest.raises(ValueError, match=r"only DOMAIN axes .* PARAMETER axis"):
            graph.take(_table(SPECIES), _codes(TREE), Axis("p", PARAMETER))

    def test_table_must_carry_the_axis(self):
        """The table must carry the axis."""
        with pytest.raises(ValueError, match=r"the table does not carry axis 'species' \(it carries \['kind'\]\)"):
            graph.take(_table(KIND), _codes(TREE), SPECIES)

    def test_codes_must_not_carry_the_axis(self):
        """Codes are positions along the axis, so they do not vary along it."""
        with pytest.raises(ValueError, match=r"the codes carry axis 'species'"):
            graph.take(_table(SPECIES), _codes(TREE, SPECIES), SPECIES)

    def test_axis_type_conflict(self):
        """The axis argument must agree with the table's axis of that name."""
        other = DomainAxis("species", type=SetType(labels=("ash", "elm", "yew")))
        with pytest.raises(ValueError):
            graph.take(_table(SPECIES), _codes(TREE), other)


def _constant_codes(values):
    return graph.array_constant(np.asarray(values), axes=(TREE,))


class TestConstantCodes:
    """Constant codes are checked when the node is created."""

    @pytest.mark.parametrize(
        ("axis", "codes", "message"),
        [
            pytest.param(SPECIES, ["oak", "elm", "ash"], r"codes \['ash', 'elm'\] are not labels", id="unknown-label"),
            pytest.param(SPECIES, [0, 1], r"declares labels .* so its codes are labels", id="integers-on-labelled"),
            pytest.param(
                KIND, ["a", "b"], r"declares no labels, so its codes are integer positions", id="labels-on-plain"
            ),
            pytest.param(KIND, [0.0, 1.0], r"integer positions; got float64", id="floats"),
            pytest.param(KIND, [True, False], r"integer positions; got bool", id="booleans"),
            pytest.param(
                KIND, [0, -1, -2], r"positions \[-2, -1\] are outside axis 'kind' \(0 or more\)", id="negative"
            ),
            pytest.param(
                DomainAxis("kind", type=SetType(length=3)),
                [0, 3, 2],
                r"positions \[3\] are outside axis 'kind' \(0 to 2\)",
                id="beyond-length",
            ),
        ],
    )
    def test_invalid_codes(self, axis, codes, message):
        """Each kind of invalid constant code raises, naming the codes and the axis."""
        with pytest.raises(ValueError, match=message):
            graph.take(_table(axis), _constant_codes(codes), axis)

    def test_invalid_scalar_code(self):
        """A scalar code is checked too."""
        with pytest.raises(ValueError, match=r"codes \['elm'\] are not labels"):
            graph.take(_table(SPECIES), "elm", SPECIES)

    @pytest.mark.parametrize(
        ("axis", "codes"),
        [
            pytest.param(SPECIES, ["lime", "oak", "lime"], id="labels"),
            pytest.param(KIND, [4, 0, 4], id="positions-without-length"),
            pytest.param(SPECIES, np.array([], dtype=str), id="empty"),
            pytest.param(KIND, np.array([]), id="empty-float"),
        ],
    )
    def test_valid_codes(self, axis, codes):
        """Labels, positions on an axis without a declared length, and no codes at all are accepted."""
        graph.take(_table(axis), _constant_codes(codes), axis)

    def test_take_positions(self):
        """Labels map to their positions; the shape is kept."""
        positions = graph.take_positions(np.array([["pine", "oak"], ["lime", "lime"]]), "species", LABELS, 3)
        np.testing.assert_array_equal(positions, [[1, 0], [2, 2]])
        assert positions.dtype == np.intp
        assert graph.take_positions(np.array([], dtype=str), "species", LABELS, 3).shape == (0,)
