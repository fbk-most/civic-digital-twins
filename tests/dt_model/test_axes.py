"""Tests for the axis utilities in dt_model.axes."""

# SPDX-License-Identifier: Apache-2.0

import dataclasses
import itertools

import pytest

from civic_digital_twins.dt_model.axes import (
    DOMAIN,
    ENSEMBLE,
    PARAMETER,
    TIME_AXIS,
    Axis,
    Constant,
    Dirichlet,
    DomainAxis,
    Linear,
    Nearest,
    Neumann,
    Reflect,
    SequenceType,
    SetType,
    SpaceType,
    TimeType,
    Wrap,
    declared_labels,
    declared_length,
    domain_axis_position,
    filter_by_role,
    refine_axis,
    replaced_axis,
    union_axes,
    validate_axis_extent,
    validate_distinct_axes,
    validate_value_shape,
)


class TestTimeAxisSingleton:
    """The canonical TIME_AXIS singleton."""

    def test_identity(self):
        """TIME_AXIS is the time DOMAIN axis."""
        assert TIME_AXIS.name == "time"
        assert TIME_AXIS.role == DOMAIN

    def test_value_equality_with_local_construction(self):
        """TIME_AXIS compares and hashes equal to a locally constructed copy."""
        assert TIME_AXIS == Axis("time", DOMAIN)
        assert hash(TIME_AXIS) == hash(Axis("time", DOMAIN))


class TestUnionAxes:
    """union_axes() merge semantics."""

    def test_empty(self):
        """No input tuples (or empty ones) yield an empty tuple."""
        assert union_axes() == ()
        assert union_axes((), ()) == ()

    def test_preserves_first_seen_order(self):
        """Axes appear in first-seen order across input tuples."""
        a = Axis("a", PARAMETER)
        b = Axis("b", ENSEMBLE)
        c = Axis("c", DOMAIN)
        assert union_axes((a, b), (c, a)) == (a, b, c)

    def test_deduplicates_by_value(self):
        """Two distinct objects with equal (name, role) count as one axis."""
        a1 = Axis("a", PARAMETER)
        a2 = Axis("a", PARAMETER)
        assert union_axes((a1,), (a2,)) == (a1,)

    def test_same_name_different_role_are_distinct(self):
        """Axes sharing a name but not a role are kept separate."""
        ad = Axis("x", DOMAIN)
        ap = Axis("x", PARAMETER)
        assert union_axes((ad,), (ap,)) == (ad, ap)

    def test_refines_repeated_axes_whatever_the_order(self):
        """A repeated axis keeps its first position and carries both type declarations."""
        a = Axis("a", PARAMETER)
        untyped = DomainAxis("zone")
        labelled = DomainAxis("zone", type=SetType(labels=("n", "s")))
        assert union_axes((untyped, a), (labelled,)) == (untyped, a)
        assert union_axes((untyped, a), (labelled,))[0] is labelled
        assert union_axes((labelled,), (a, untyped))[0] is labelled

    def test_conflicting_repeated_axes_raise(self):
        """Same-name axes with conflicting types cannot be merged."""
        with pytest.raises(ValueError, match=r"axis 't' is declared with conflicting types"):
            union_axes((DomainAxis("t", type=TimeType(length=24)),), (DomainAxis("t", type=TimeType(length=168)),))


class TestDomainTypeEquality:
    """Domain types and boundary conditions compare by value."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda: SetType(),
            lambda: SetType(length=3),
            lambda: SetType(labels=("a", "b")),
            lambda: SequenceType(length=4),
            lambda: TimeType(),
            lambda: SpaceType(spacing=2.0, boundary=Constant(1.0), length=5),
            lambda: Constant(1.0),
            lambda: Neumann(0.5),
            lambda: Nearest(),
            lambda: Wrap(),
            lambda: Linear(),
        ],
    )
    def test_equal_declarations_are_equal_and_hash_equal(self, make):
        """Two separately built equal declarations are equal, with equal hashes."""
        assert make() == make()
        assert hash(make()) == hash(make())

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            (SetType(length=2), SetType(labels=("a", "b"))),
            (SetType(labels=("a", "b")), SetType(labels=("b", "a"))),
            (SequenceType(length=4), SequenceType(length=5)),
            (SequenceType(), TimeType()),
            (SequenceType(), SetType()),
            (SpaceType(spacing=1.0), SpaceType(spacing=2.0)),
            (SpaceType(), SpaceType(boundary=Wrap())),
            (SpaceType(), SequenceType()),
            (Constant(0.0), Neumann(0.0)),
            (Nearest(), Wrap()),
        ],
    )
    def test_different_declarations_are_not_equal(self, left, right):
        """A different class or a different field makes two declarations unequal."""
        assert left != right

    def test_types_do_not_equal_other_objects(self):
        """Comparison with an unrelated object is False, not an error."""
        assert SetType() != "SetType()"
        assert SequenceType() != 0
        assert SpaceType() != None  # noqa: E711
        assert Constant() != 0.0
        assert Nearest() != "Nearest()"
        assert Linear() != "Linear()"


def _type(axis):
    return getattr(axis, "type", None)


class TestRefineAxis:
    """refine_axis(): merging the type declarations of two same-name axes."""

    @pytest.mark.parametrize(
        ("left", "right", "merged"),
        [
            (SequenceType(), SequenceType(length=24), SequenceType(length=24)),
            (TimeType(), TimeType(length=24), TimeType(length=24)),
            (SetType(), SetType(length=3), SetType(length=3)),
            (SetType(length=3), SetType(labels=("c", "n", "s")), SetType(labels=("c", "n", "s"))),
            (SetType(), SetType(labels=("c", "n")), SetType(labels=("c", "n"))),
            (SpaceType(spacing=2.0), SpaceType(spacing=2.0, length=8), SpaceType(spacing=2.0, length=8)),
            (SequenceType(length=2), SequenceType(labels=("a", "b")), SequenceType(labels=("a", "b"))),
            (SequenceType(labels=("a", "b")), TimeType(), TimeType(labels=("a", "b"))),
            (SequenceType(labels=("a", "b")), SpaceType(2.0), SpaceType(2.0, labels=("a", "b"))),
        ],
    )
    def test_compatible_types_merge_whatever_the_order(self, left, right, merged):
        """The merged axis carries every field either side specifies, in both argument orders."""
        a, b = DomainAxis("ax", type=left), DomainAxis("ax", type=right)
        assert _type(refine_axis(a, b)) == merged
        assert _type(refine_axis(b, a)) == merged

    def test_returns_an_input_when_it_already_carries_the_merge(self):
        """No new object is built when one side already has every declaration."""
        generic = DomainAxis("t", type=SequenceType())
        specific = DomainAxis("t", type=SequenceType(length=24))
        assert refine_axis(generic, specific) is specific
        assert refine_axis(specific, generic) is specific
        assert refine_axis(specific, specific) is specific

    def test_labels_are_not_copied_on_merge(self):
        """Merging with a labelled type keeps its labels object rather than validating them again."""
        labelled = SetType(labels=("c", "n"))
        a, b = DomainAxis("z", type=SetType(length=2)), DomainAxis("z", type=labelled)
        assert _type(refine_axis(a, b)) is labelled
        assert _type(refine_axis(b, a)) is labelled

    @pytest.mark.parametrize(
        ("left", "right", "reason"),
        [
            pytest.param(
                SequenceType(labels=("a", "b")), SequenceType(labels=("b", "a")), "different labels", id="order"
            ),
            pytest.param(TimeType(length=3), TimeType(labels=("a", "b")), "length 3 against length 2", id="length"),
            pytest.param(
                SetType(labels=("a", "b")),
                SequenceType(labels=("a", "b")),
                "different kinds of axis",
                id="set-sequence",
            ),
        ],
    )
    def test_labelled_ordered_axes_conflict(self, left, right, reason):
        """Labels name positions in order: a different order, length or family is a conflict."""
        with pytest.raises(ValueError, match=reason):
            refine_axis(DomainAxis("t", type=left), DomainAxis("t", type=right))

    def test_labels_carry_a_declared_length(self):
        """A length on one side and matching labels on the other merge into the labelled axis."""
        sized = DomainAxis("zone", type=SetType(length=2))
        labelled = DomainAxis("zone", type=SetType(labels=("n", "s")))
        assert refine_axis(sized, labelled) is labelled
        assert refine_axis(labelled, sized) is labelled

    def test_untyped_axes_take_the_other_type(self):
        """A plain Axis or an untyped DomainAxis is compatible with any type."""
        typed = DomainAxis("x", type=SpaceType(spacing=3.0))
        for untyped in (Axis("x", DOMAIN), DomainAxis("x")):
            assert refine_axis(untyped, typed) is typed
            assert refine_axis(typed, untyped) is typed

    def test_two_untyped_axes_prefer_the_domain_axis(self):
        """Between a plain Axis and an untyped DomainAxis, the DomainAxis is kept, in either order."""
        plain, domain = Axis("x", DOMAIN), DomainAxis("x")
        assert refine_axis(plain, domain) is domain
        assert refine_axis(domain, plain) is domain
        assert refine_axis(plain, Axis("x", DOMAIN)) is plain

    @pytest.mark.parametrize(
        ("left", "right", "reason"),
        [
            (TimeType(length=24), TimeType(length=168), "length 24 against length 168"),
            (SetType(length=4), SetType(labels=("c", "n", "s")), "length 4 against length 3"),
            (SetType(labels=("c", "n", "s")), SetType(labels=("n", "c", "s")), "different labels"),
            (TimeType(), SpaceType(), "different kinds of axis"),
            (SetType(), SpaceType(), "different kinds of axis"),
            (SpaceType(spacing=10.0), SpaceType(spacing=5.0), "different spacing or boundary"),
            (SpaceType(), SpaceType(boundary=Wrap()), "different spacing or boundary"),
        ],
    )
    def test_conflicting_types_raise(self, left, right, reason):
        """Conflicts raise, naming the axis, both types and the reason."""
        a, b = DomainAxis("ax", type=left), DomainAxis("ax", type=right)
        with pytest.raises(ValueError, match=r"axis 'ax' is declared with conflicting types") as excinfo:
            refine_axis(a, b)
        assert repr(left) in str(excinfo.value)
        assert repr(right) in str(excinfo.value)
        assert reason in str(excinfo.value)

    def test_unknown_type_classes_must_be_equal(self):
        """A type outside the built-in vocabulary merges only with an equal declaration."""

        class Custom:
            def __repr__(self):
                return "Custom()"

        custom = Custom()
        assert _type(refine_axis(DomainAxis("c", type=custom), DomainAxis("c", type=custom))) is custom  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"different declarations"):
            refine_axis(DomainAxis("c", type=custom), DomainAxis("c", type=Custom()))  # type: ignore[arg-type]

        class Valued:
            def __init__(self, value: int) -> None:
                self.value = value

            def __eq__(self, other: object) -> bool:
                return isinstance(other, Valued) and other.value == self.value

            __hash__ = None  # type: ignore[assignment]

        first = DomainAxis("v", type=Valued(1))  # type: ignore[arg-type]
        assert refine_axis(first, DomainAxis("v", type=Valued(1))) is first  # type: ignore[arg-type]

    def test_different_axes_raise(self):
        """refine_axis only merges equal axes."""
        with pytest.raises(ValueError, match=r"are different axes"):
            refine_axis(Axis("x", DOMAIN), Axis("y", DOMAIN))


@dataclasses.dataclass(frozen=True)
class _Network(SetType):
    """A set type carrying the network its members belong to, as a library would define it."""

    network: str | None = None


@dataclasses.dataclass(frozen=True)
class _Indexed(SetType):
    """A set type deriving a label-to-position map from its labels."""

    positions: dict[str, int] = dataclasses.field(init=False, compare=False, hash=False, default_factory=dict)

    def __post_init__(self) -> None:
        SetType.__post_init__(self)
        object.__setattr__(self, "positions", {label: i for i, label in enumerate(self.labels or ())})


class TestRefineSubclasses:
    """Unification: the more specific class, each field unified on its own (None is unspecified)."""

    @pytest.mark.parametrize("swap", [False, True])
    def test_unspecified_field_takes_the_other_value(self, swap):
        """An instance without network or length meets one with both: the complete instance is returned."""
        generic = DomainAxis("node", type=_Network())
        sized = DomainAxis("node", type=_Network(length=3, network="roads"))
        first, second = (sized, generic) if swap else (generic, sized)
        assert refine_axis(first, second) is sized

    @pytest.mark.parametrize("swap", [False, True])
    def test_base_refined_by_subclass(self, swap):
        """SequenceType(length=24) and TimeType() give TimeType(length=24), in either order."""
        first, second = DomainAxis("t", type=SequenceType(length=24)), DomainAxis("t", type=TimeType())
        if swap:
            first, second = second, first
        merged = refine_axis(first, second)
        assert type(_type(merged)) is TimeType
        assert _type(merged) == TimeType(length=24)

    def test_space_refines_sequence(self):
        """A SequenceType length and a SpaceType's spacing and boundary combine into a SpaceType."""
        merged = refine_axis(DomainAxis("x", type=SequenceType(length=5)), DomainAxis("x", type=SpaceType(2.0, Wrap())))
        assert _type(merged) == SpaceType(2.0, Wrap(), length=5)

    def test_subclass_instance_declaring_everything_is_returned(self):
        """A SetType() contract and a subclass value: the value's axis is returned as is."""
        value = DomainAxis("node", type=_Network(labels=("a", "b"), network="roads"))
        assert refine_axis(DomainAxis("node", type=SetType()), value) is value
        assert refine_axis(DomainAxis("node", type=SetType(labels=("a", "b"))), value) is value

    def test_fields_from_both_sides_build_a_new_instance(self):
        """Labels declared only by the base instance and the subclass's own field give a new subclass instance."""
        labelled = DomainAxis("node", type=SetType(labels=("a", "b")))
        merged = _type(refine_axis(labelled, DomainAxis("node", type=_Network(network="roads"))))
        assert merged == _Network(labels=("a", "b"), network="roads")

    def test_the_constructor_runs_on_the_new_instance(self):
        """State a subclass derives from its fields is derived again for the merged instance."""
        merged = _type(refine_axis(DomainAxis("n", type=_Indexed()), DomainAxis("n", type=SetType(labels=("a", "b")))))
        assert isinstance(merged, _Indexed)
        assert merged.positions == {"a": 0, "b": 1}

    def test_the_result_does_not_depend_on_order(self):
        """Three declarations meeting in any order unify to the same type, or conflict in every order."""
        compatible = [SetType(labels=("a", "b", "c")), _Network(network="roads"), SetType(length=3)]
        results = {
            union_axes(*[(DomainAxis("n", type=t),) for t in order])[0].type  # type: ignore[attr-defined]
            for order in itertools.permutations(compatible)
        }
        assert results == {_Network(labels=("a", "b", "c"), network="roads")}
        conflicting = [SetType(labels=("a", "b", "c")), _Network(network="roads"), _Network(length=3, network="rail")]
        for order in itertools.permutations(conflicting):
            with pytest.raises(ValueError, match=r"different network"):
                union_axes(*[(DomainAxis("n", type=t),) for t in order])

    def test_constructor_rejecting_the_unified_fields_is_a_conflict(self):
        """A subclass constructor refusing the combination of fields makes the merge a conflict."""

        @dataclasses.dataclass(frozen=True)
        class Small(SetType):
            def __post_init__(self) -> None:
                SetType.__post_init__(self)
                if self.labels is not None and len(self.labels) > 1:
                    raise ValueError("at most one member")

        with pytest.raises(ValueError, match=r"conflicting types .*: at most one member"):
            refine_axis(DomainAxis("s", type=Small()), DomainAxis("s", type=SetType(labels=("a", "b"))))

    @pytest.mark.parametrize("base", [SetType, SequenceType, TimeType, SpaceType])
    def test_subclass_must_be_a_dataclass(self, base):
        """Creating an instance of a subclass not declared as a dataclass raises TypeError."""
        plain = type("Plain", (base,), {"__slots__": ()})
        with pytest.raises(
            TypeError,
            match=rf"Plain must be declared with @dataclasses.dataclass\(frozen=True\) to subclass {base.__name__}",
        ):
            plain()

    def test_base_fields_must_stay_constructor_fields(self):
        """A subclass deriving a field of its built-in base raises TypeError when instantiated."""

        @dataclasses.dataclass(frozen=True)
        class NetworkSet(SetType):
            network: tuple[str, ...] | None = None
            labels: tuple[str, ...] | None = dataclasses.field(default=None, init=False)  # type: ignore[assignment]

        with pytest.raises(TypeError, match=r"NetworkSet declares labels with init=False"):
            NetworkSet(network=("a", "b"))

        @dataclasses.dataclass(frozen=True)
        class Net(SetType):
            network: tuple[str, ...] | None = None

        @dataclasses.dataclass(frozen=True)
        class Regional(Net):
            region: str | None = None
            network: tuple[str, ...] | None = dataclasses.field(default=None, init=False)  # type: ignore[assignment]

        with pytest.raises(
            TypeError, match=r"Regional declares network with init=False; the constructor fields of Net"
        ):
            Regional(region="r")

    def test_types_outside_the_vocabulary_do_not_refine_built_ins(self):
        """A type that is not an axis type merges with a built-in only when equal, even as a base class of it."""

        class Marker:
            pass

        @dataclasses.dataclass(frozen=True)
        class Marked(SetType, Marker):
            pass

        for other in (Marker(), object()):
            for first, second in ((other, Marked(length=3)), (Marked(length=3), other)):
                with pytest.raises(ValueError, match=r"different declarations"):
                    refine_axis(DomainAxis("x", type=first), DomainAxis("x", type=second))  # type: ignore[arg-type]

    def test_derived_fields_are_not_unified(self):
        """Fields computed in __post_init__ are derived again, not compared, in any order."""
        decls = [_Indexed(), SetType(labels=("a", "b")), _Indexed(labels=("a", "b")), _Indexed(length=2)]
        results = {
            union_axes(*[(DomainAxis("n", type=t),) for t in order])[0].type  # type: ignore[attr-defined]
            for order in itertools.permutations(decls)
        }
        assert results == {_Indexed(labels=("a", "b"))}
        assert next(iter(results)).positions == {"a": 0, "b": 1}  # type: ignore[attr-defined]

    def test_fields_excluded_from_equality_are_unified(self):
        """A field with compare=False is still unified: no side's value is dropped."""

        @dataclasses.dataclass(frozen=True)
        class Tagged(SetType):
            tag: str | None = dataclasses.field(default=None, compare=False)

        assert _type(refine_axis(DomainAxis("t", type=Tagged(tag="y")), DomainAxis("t", type=Tagged()))).tag == "y"  # type: ignore[union-attr]
        with pytest.raises(ValueError, match=r"different tag"):
            refine_axis(DomainAxis("t", type=Tagged(tag="x")), DomainAxis("t", type=Tagged(tag="y")))

    def test_any_constructor_error_is_a_conflict(self):
        """Whatever a subclass constructor raises on the unified fields, the merge raises ValueError."""

        @dataclasses.dataclass(frozen=True)
        class Picky(SetType):
            def __post_init__(self) -> None:
                SetType.__post_init__(self)
                if self.labels is not None:
                    raise KeyError("no labels here")

        with pytest.raises(ValueError, match=r"conflicting types .*no labels here"):
            refine_axis(DomainAxis("p", type=Picky()), DomainAxis("p", type=SetType(labels=("a",))))

    @pytest.mark.parametrize(
        ("left", "right", "reason"),
        [
            (_Network(length=3, network="roads"), _Network(length=3, network="rail"), "different network"),
            (_Network(network="roads"), _Network(length=3, network="rail"), "different network"),
            (_Network(length=3, network="roads"), SetType(length=4), "length 3 against length 4"),
            (_Network(labels=("a", "b"), network="roads"), SetType(labels=("b", "a")), "different labels"),
            (_Network(network="roads"), SequenceType(), "different kinds of axis"),
            (SpaceType(), SpaceType(2.0), "different spacing or boundary"),
        ],
    )
    def test_conflicts(self, left, right, reason):
        """Declarations that do not unify raise, naming the reason, in either order."""
        with pytest.raises(ValueError, match=r"axis 'ax' is declared with conflicting types") as excinfo:
            refine_axis(DomainAxis("ax", type=left), DomainAxis("ax", type=right))
        assert reason in str(excinfo.value)
        with pytest.raises(ValueError, match=r"axis 'ax' is declared with conflicting types"):
            refine_axis(DomainAxis("ax", type=right), DomainAxis("ax", type=left))

    def test_replacing_a_subclass_typed_axis(self):
        """Replacing a subclass-typed axis by a SetType() axis gives the target carrying the subclass type."""
        source = DomainAxis("node", type=_Network(labels=("a", "b"), network="roads"))
        replaced = replaced_axis(source, DomainAxis("origin", type=SetType()))
        assert replaced.name == "origin"
        assert _type(replaced) is _type(source)

    def test_replacing_onto_an_equal_type_returns_the_target(self):
        """When source and target declare equal types, the target is returned."""
        target = DomainAxis("origin", type=_Network(length=3, network="roads"))
        assert replaced_axis(DomainAxis("node", type=_Network(length=3, network="roads")), target) is target


class TestFilterByRole:
    """filter_by_role() selection semantics."""

    def test_filters_and_preserves_order(self):
        """Only axes with the requested role survive, in input order."""
        p1 = Axis("p1", PARAMETER)
        e1 = Axis("e1", ENSEMBLE)
        p2 = Axis("p2", PARAMETER)
        assert filter_by_role((p1, e1, p2), PARAMETER) == (p1, p2)
        assert filter_by_role((p1, e1, p2), ENSEMBLE) == (e1,)

    def test_no_match(self):
        """An empty tuple is returned when no axis has the role."""
        assert filter_by_role((Axis("p", PARAMETER),), DOMAIN) == ()

    def test_accepts_any_iterable(self):
        """Any iterable of axes is accepted, not just tuples."""
        p = Axis("p", PARAMETER)
        assert filter_by_role(iter([p, TIME_AXIS]), DOMAIN) == (TIME_AXIS,)


class TestDomainAxis:
    """DomainAxis equality/hash invariant and type-carrying behaviour."""

    def test_equals_plain_axis_of_same_name_and_role(self):
        """A typed DomainAxis compares equal to a plain untyped Axis (load-bearing)."""
        typed = DomainAxis("time", type=TimeType())
        assert typed == Axis("time", DOMAIN)
        assert Axis("time", DOMAIN) == typed
        assert hash(typed) == hash(Axis("time", DOMAIN))

    def test_type_is_excluded_from_equality(self):
        """Two DomainAxis instances with different types still compare equal."""
        a = DomainAxis("space", type=SpaceType(spacing=2.0))
        b = DomainAxis("space", type=None)
        assert a == b
        assert hash(a) == hash(b)

    def test_role_is_fixed_to_domain(self):
        """DomainAxis always has role DOMAIN regardless of the type given."""
        ax = DomainAxis("cell", type=None)
        assert ax.role == DOMAIN

    def test_default_type_is_none(self):
        """An untyped DomainAxis stores type=None."""
        ax = DomainAxis("region")
        assert ax.type is None

    def test_repr_roundtrip(self):
        """DomainAxis.__repr__ is executable and reconstructs an equal instance."""
        ax = DomainAxis("x", type=SpaceType(spacing=5.0, boundary=Wrap()))
        ctx = {"DomainAxis": DomainAxis, "SpaceType": SpaceType, "Wrap": Wrap}
        rebuilt = eval(repr(ax), ctx)  # noqa: S307
        assert rebuilt == ax
        assert isinstance(rebuilt.type, SpaceType)
        assert rebuilt.type.spacing == 5.0
        assert isinstance(rebuilt.type.boundary, Wrap)

    def test_sequence_derived_types_allow_optional_length(self):
        """TimeType/SpaceType can be used with and without declared length."""
        t_free = DomainAxis("t_free", type=TimeType())
        t_len = DomainAxis("t_len", type=TimeType(length=24))
        x_free = DomainAxis("x_free", type=SpaceType())
        x_len = DomainAxis("x_len", type=SpaceType(length=128))

        assert isinstance(t_free.type, TimeType) and t_free.type.length is None
        assert isinstance(t_len.type, TimeType) and t_len.type.length == 24
        assert isinstance(x_free.type, SpaceType) and x_free.type.length is None
        assert isinstance(x_len.type, SpaceType) and x_len.type.length == 128


class TestTimeAxisTyped:
    """TIME_AXIS is now a typed DomainAxis but keeps full backward compatibility."""

    def test_time_axis_is_domain_axis(self):
        """TIME_AXIS is a DomainAxis carrying a TimeType."""
        assert isinstance(TIME_AXIS, DomainAxis)
        assert isinstance(TIME_AXIS.type, TimeType)

    def test_time_axis_still_equals_plain_axis(self):
        """TIME_AXIS still equals and hashes as a plain Axis("time", DOMAIN)."""
        assert TIME_AXIS == Axis("time", DOMAIN)
        assert hash(TIME_AXIS) == hash(Axis("time", DOMAIN))


class TestDomainTypeLattice:
    """DomainType concrete marker classes are metadata-only carriers."""

    def test_set_type_repr_roundtrip(self):
        """SetType's repr shows labels, else length, else nothing."""
        assert repr(SetType()) == "SetType()"
        assert repr(SetType(length=3)) == "SetType(length=3)"
        assert repr(SetType(labels=["a", "b"])) == "SetType(labels=('a', 'b'))"
        assert repr(SetType(length=2, labels=("a", "b"))) == "SetType(labels=('a', 'b'))"

    def test_set_type_defaults_to_no_length_and_no_labels(self):
        """A bare SetType leaves the extent unconstrained."""
        s = SetType()
        assert s.length is None
        assert s.labels is None

    def test_set_type_length(self):
        """SetType(length=n) declares a length without labels."""
        s = SetType(length=3)
        assert s.length == 3
        assert s.labels is None

    def test_set_type_labels_declare_the_length(self):
        """Labels are stored as a tuple and their number is the length."""
        s = SetType(labels=["centre", "north", "south"])
        assert s.labels == ("centre", "north", "south")
        assert s.length == 3

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            pytest.param({"length": -1}, ValueError, r"length must not be negative; got -1", id="negative-length"),
            pytest.param({"labels": ["a", 1]}, TypeError, r"labels must be strings; got \[1\]", id="non-str"),
            pytest.param({"labels": ["a", "b", "a"]}, ValueError, r"distinct; duplicated: \['a'\]", id="duplicates"),
            pytest.param({"labels": ["", "a"]}, ValueError, r"labels must be non-empty strings", id="empty-label"),
            pytest.param(
                {"length": 3, "labels": ["a", "b"]}, ValueError, r"length=3 does not match the 2 labels", id="mismatch"
            ),
        ],
    )
    @pytest.mark.parametrize("cls", [SetType, SequenceType, TimeType, SpaceType])
    def test_rejects_invalid_declarations(self, cls, kwargs, error, message):
        """Invalid lengths and labels are rejected when the type is built, for sets and ordered axes alike."""
        with pytest.raises(error, match=cls.__name__ + r" .*" + message):
            cls(**kwargs)

    @pytest.mark.parametrize("kwargs", [{"length": 0}, {"labels": []}, {"length": 0, "labels": ()}])
    def test_set_type_accepts_length_0(self, kwargs):
        """A set axis may be empty (e.g. no entities), by length or by an empty list of labels."""
        assert SetType(**kwargs).length == 0

    def test_set_type_validate_extent(self):
        """A set axis with a declared length accepts that size or 1, like a sequence axis."""
        s = SetType(labels=("a", "b", "c"))
        s.validate_extent(size=3, axis_name="zone")
        s.validate_extent(size=1, axis_name="zone")
        SetType().validate_extent(size=7, axis_name="zone")
        with pytest.raises(ValueError, match=r"axis 'zone' declares length=3, but got dimension size 2"):
            s.validate_extent(size=2, axis_name="zone")

    def test_sequence_type_defaults_to_undefined_length(self):
        """SequenceType supports optional declared length and defaults to None."""
        s = SequenceType()
        assert s.length is None
        assert repr(s) == "SequenceType()"

    def test_sequence_type_supports_declared_length(self):
        """SequenceType(length=...) is round-tripped in repr."""
        s = SequenceType(length=12)
        assert s.length == 12
        assert repr(s) == "SequenceType(length=12)"

    @pytest.mark.parametrize("cls", [SequenceType, TimeType])
    def test_ordered_type_labels_declare_the_length(self, cls):
        """An ordered axis may name its positions; labels are a tuple, their number the length."""
        t = cls(labels=["2024", "2025", "2026"])
        assert t.labels == ("2024", "2025", "2026")
        assert t.length == 3
        assert repr(t) == f"{cls.__name__}(labels=('2024', '2025', '2026'))"
        assert cls(length=3).labels is None

    def test_space_type_labels(self):
        """SpaceType takes labels by keyword; spacing and boundary stay the positional arguments."""
        s = SpaceType(2.0, Wrap(), labels=("w", "c", "e"))
        assert (s.spacing, s.boundary, s.labels, s.length) == (2.0, Wrap(), ("w", "c", "e"), 3)
        assert repr(s) == "SpaceType(spacing=2.0, boundary=Wrap(), labels=('w', 'c', 'e'))"
        assert eval(repr(s)) == s

    def test_sequence_type_rejects_negative_length(self):
        """Declared lengths must not be negative when provided."""
        with pytest.raises(ValueError, match="must not be negative; got -1"):
            SequenceType(length=-1)

    def test_sequence_type_accepts_length_0(self):
        """A sequence axis may be empty; a value of size 1 along it is still accepted."""
        axis = DomainAxis("t", type=SequenceType(length=0))
        validate_axis_extent(axis, 0)
        validate_axis_extent(axis, 1)
        with pytest.raises(ValueError, match=r"declares length=0, but got dimension size 2"):
            validate_axis_extent(axis, 2)

    def test_sequence_type_validates_extent(self):
        """SequenceType validates concrete extents via its declared length."""
        import pytest

        axis = DomainAxis("t", type=SequenceType(length=3))
        validate_axis_extent(axis, 3)
        validate_axis_extent(axis, 1)
        with pytest.raises(ValueError, match="declares length=3"):
            validate_axis_extent(axis, 2)

    def test_untyped_axis_has_no_extent_validation(self):
        """Untyped axes impose no static extent constraints."""
        validate_axis_extent(DomainAxis("u"), 17)

    def test_time_type_is_a_sequence_type(self):
        """TimeType extends SequenceType (lattice: SequenceType subset of TimeType)."""
        t = TimeType(length=24)
        assert isinstance(t, SequenceType)
        assert t.length == 24
        assert repr(t) == "TimeType(length=24)"

    def test_space_type_is_a_sequence_type(self):
        """SpaceType extends SequenceType and carries metric + boundary + optional length."""
        s = SpaceType(spacing=2.5, boundary=Constant(1.0), length=7)
        assert isinstance(s, SequenceType)
        assert s.length == 7
        assert s.spacing == 2.5
        assert isinstance(s.boundary, Constant)
        assert s.boundary.value == 1.0
        assert repr(s) == "SpaceType(spacing=2.5, boundary=Constant(value=1.0), length=7)"

    def test_space_type_defaults(self):
        """SpaceType defaults to unit spacing, Reflect boundary, and undefined length."""
        s = SpaceType()
        assert s.length is None
        assert s.spacing == 1.0
        assert s.boundary is Reflect


class TestBoundaryConditions:
    """BoundaryCondition classes: repr round-trip and default values."""

    def test_constant_repr_and_default(self):
        """Constant defaults to value=0.0 and has a round-trippable repr."""
        assert Constant().value == 0.0
        assert repr(Constant(2.5)) == "Constant(value=2.5)"

    def test_dirichlet_is_an_alias_for_constant(self):
        """Dirichlet is the same class as Constant, not a distinct subclass."""
        assert Dirichlet is Constant
        assert isinstance(Dirichlet(1.0), Constant)

    def test_neumann_repr_and_default(self):
        """Neumann defaults to value=0.0 (the zero-flux/"reflecting" case)."""
        assert Neumann().value == 0.0
        assert repr(Neumann(1.5)) == "Neumann(value=1.5)"

    def test_reflect_is_an_alias_for_the_zero_flux_neumann_instance(self):
        """Reflect is Neumann(0.0) itself, not a distinct subclass or a fresh equal instance."""
        assert isinstance(Reflect, Neumann)
        assert Reflect.value == 0.0
        assert repr(Reflect) == "Neumann(value=0.0)"
        assert SpaceType().boundary is Reflect

    def test_nearest_repr(self):
        """Nearest is a parameterless marker."""
        assert repr(Nearest()) == "Nearest()"

    def test_wrap_repr(self):
        """Wrap is a parameterless marker."""
        assert repr(Wrap()) == "Wrap()"

    def test_linear_repr(self):
        """Linear is a parameterless marker."""
        assert repr(Linear()) == "Linear()"


class TestTopLevelExports:
    """Axis vocabulary re-exported by the top-level package."""

    def test_time_axis_reexported(self):
        """TIME_AXIS is importable from civic_digital_twins.dt_model."""
        import civic_digital_twins.dt_model as dt

        assert dt.TIME_AXIS is TIME_AXIS
        assert dt.Axis is Axis


class TestDomainAxisPosition:
    """Mapping a named DOMAIN axis to its trailing numpy dimension."""

    def test_sole_axis_is_the_last_dimension(self):
        """One DOMAIN axis sits at -1 — the convention that used to be hard-coded."""
        assert domain_axis_position((TIME_AXIS,), TIME_AXIS) == -1

    def test_positions_count_back_from_the_end(self):
        """Axes map to trailing dimensions in the order given."""
        x, y, z = Axis("x", DOMAIN), Axis("y", DOMAIN), Axis("z", DOMAIN)
        assert domain_axis_position((x, y, z), x) == -3
        assert domain_axis_position((x, y, z), y) == -2
        assert domain_axis_position((x, y, z), z) == -1

    def test_negative_indexing_survives_extra_leading_dimensions(self):
        """The position stays correct however many PARAMETER/ENSEMBLE dims precede it."""
        import numpy as np

        x, y = Axis("x", DOMAIN), Axis("y", DOMAIN)
        # Same trailing (2, 3) DOMAIN block under different leading ranks.
        for shape in ((2, 3), (5, 2, 3), (7, 5, 2, 3)):
            arr = np.zeros(shape)
            assert arr.shape[domain_axis_position((x, y), x)] == 2
            assert arr.shape[domain_axis_position((x, y), y)] == 3

    def test_unknown_axis_raises_value_error(self):
        """An axis the evaluation does not carry has no position."""
        import pytest

        with pytest.raises(ValueError, match="not one of the DOMAIN axes"):
            domain_axis_position((TIME_AXIS,), Axis("space", DOMAIN))

    def test_empty_domain_axes_raises(self):
        """With no DOMAIN axes nothing is projectable."""
        import pytest

        with pytest.raises(ValueError, match="not one of the DOMAIN axes"):
            domain_axis_position((), TIME_AXIS)


class TestDeclaredLength:
    """declared_length reads the length an axis declares through its type."""

    def test_plain_axis_declares_none(self):
        """A plain Axis has no type, hence no length."""
        assert declared_length(Axis("x", DOMAIN)) is None

    def test_untyped_and_length_less_axes_declare_none(self):
        """An untyped DomainAxis and a type without length declare none."""
        assert declared_length(DomainAxis("x")) is None
        assert declared_length(DomainAxis("x", type=SetType())) is None
        assert declared_length(DomainAxis("x", type=SequenceType())) is None

    def test_sequence_like_types_declare_their_length(self):
        """SequenceType, TimeType and SpaceType return their declared length."""
        assert declared_length(DomainAxis("x", type=SequenceType(length=4))) == 4
        assert declared_length(DomainAxis("t", type=TimeType(length=24))) == 24
        assert declared_length(DomainAxis("s", type=SpaceType(length=7))) == 7


class TestDeclaredLabels:
    """declared_labels reads the labels an axis declares through its type."""

    def test_unlabelled_axes_declare_no_labels(self):
        """Plain, untyped, length-only and sequence axes declare none."""
        assert declared_labels(Axis("x", DOMAIN)) is None
        assert declared_labels(DomainAxis("x")) is None
        assert declared_labels(DomainAxis("x", type=SetType(length=2))) is None
        assert declared_labels(DomainAxis("x", type=SequenceType(length=2))) is None
        assert declared_labels(DomainAxis("x", type=SetType(labels=("a", "b")))) == ("a", "b")

    @pytest.mark.parametrize("cls", [SequenceType, TimeType])
    def test_labelled_ordered_axes_declare_labels(self, cls):
        """An ordered axis with labels declares them, and its length through them."""
        axis = DomainAxis("x", type=cls(labels=("a", "b")))
        assert declared_labels(axis) == ("a", "b")
        assert declared_length(axis) == 2
        assert declared_labels(DomainAxis("x", type=SpaceType(labels=("a", "b")))) == ("a", "b")

    def test_set_axis_declares_its_length(self):
        """declared_length covers set axes too, through length= or labels=."""
        assert declared_length(DomainAxis("x", type=SetType(length=4))) == 4
        assert declared_length(DomainAxis("x", type=SetType(labels=("a", "b")))) == 2


class TestValidateDistinctAxes:
    """validate_distinct_axes checks that a value's declared axes are listed once each."""

    ZONE = DomainAxis("zone", type=SetType())
    HOUR = DomainAxis("hour", type=TimeType(length=24))

    def test_distinct_axes_pass(self):
        """Different axes, or none, are accepted."""
        validate_distinct_axes("Index 'v'", (self.ZONE, self.HOUR))
        validate_distinct_axes("Index 'v'", ())

    def test_repeated_axis_raises(self):
        """The error names the owner, the axes and the repeated axis, and points to replace_axis."""
        with pytest.raises(
            ValueError,
            match=r"Index 'v': axes=\(zone, hour, zone\) lists axis 'zone' more than once.*replace_axis\(\)",
        ):
            validate_distinct_axes("Index 'v'", (self.ZONE, self.HOUR, self.ZONE))

    def test_same_name_axes_of_different_types_are_one_axis(self):
        """Axes are compared by name and role, so an untyped copy repeats the axis."""
        with pytest.raises(ValueError, match="lists axis 'zone' more than once"):
            validate_distinct_axes("Index 'v'", (self.ZONE, Axis("zone", DOMAIN)))

    def test_value_shape_check_rejects_a_repeated_axis(self):
        """validate_value_shape reports the repeated axis whatever the shape."""
        with pytest.raises(ValueError, match="lists axis 'zone' more than once"):
            validate_value_shape("Index 'v'", (self.ZONE, self.ZONE), (3, 3))


class TestValidateValueShape:
    """validate_value_shape checks a concrete value's shape against its declared axes."""

    ZONE = DomainAxis("zone", type=SetType())
    HOUR = DomainAxis("hour", type=TimeType(length=24))

    def test_matching_shape_passes(self):
        """One dimension per axis, sizes free or equal to the declared length."""
        validate_value_shape("Index 'v'", (self.ZONE, self.HOUR), (3, 24))

    def test_size_one_passes_against_a_declared_length(self):
        """A value that does not vary along an axis has size 1 there."""
        validate_value_shape("Index 'v'", (self.ZONE, self.HOUR), (3, 1))

    def test_empty_axes_and_scalar_shape_pass(self):
        """No axes and a scalar shape agree."""
        validate_value_shape("Index 'v'", (), ())

    @pytest.mark.parametrize(
        ("axes", "shape", "message"),
        [
            pytest.param(
                (ZONE,), (2, 3), r"axes=\(zone,\) declares 1 dimension but the value has shape \(2, 3\)", id="too-many"
            ),
            pytest.param(
                (ZONE, HOUR),
                (3,),
                r"axes=\(zone, hour\) declares 2 dimensions but the value has shape \(3,\)",
                id="too-few",
            ),
            pytest.param((ZONE,), (), r"axes=\(zone,\) declares 1 dimension but the value has shape \(\)", id="scalar"),
        ],
    )
    def test_rank_mismatch_raises(self, axes, shape, message):
        """The rank must equal the number of axes; the error names owner, axes and shape."""
        with pytest.raises(ValueError, match=r"^Index 'v': " + message):
            validate_value_shape("Index 'v'", axes, shape)

    def test_size_other_than_one_or_declared_length_raises(self):
        """A transposed table is caught when the swapped axes have different lengths."""
        with pytest.raises(
            ValueError,
            match=(
                r"^Index 'inflow': axis 'hour' declares length=24, but the value has size 3 along it "
                r"\(axes=\(zone, hour\) matched to value shape \(24, 3\)\)\.$"
            ),
        ):
            validate_value_shape("Index 'inflow'", (self.ZONE, self.HOUR), (24, 3))

    def test_set_axis_length_is_checked(self):
        """A set axis with labels gets the same check as a sequence axis with a length."""
        zone = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))
        validate_value_shape("Index 'v'", (zone,), (3,))
        with pytest.raises(ValueError, match=r"axis 'zone' declares length=3, but the value has size 4"):
            validate_value_shape("Index 'v'", (zone,), (4,))
