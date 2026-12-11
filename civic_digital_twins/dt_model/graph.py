"""Public graph-building helpers for dt_model users.

This module re-exports the subset of ``engine.frontend.graph`` that is
intended for use in model definitions.  Import it as::

    from civic_digital_twins.dt_model import graph

    peak = Index("peak", graph.piecewise((1.8, season == "summer"), (1.0, True)))
    smoothed = TimeseriesIndex("smoothed", graph.function_call("smooth", demand_ts))
    share = Index("share", graph.minimum(graph.maximum(ratio, 0.0), 1.0))

Element-wise operations take nodes, indexes or scalars: ``maximum``,
``minimum``, ``exp``, ``log``, ``sqrt``, ``abs``, ``sign``, ``floor``,
``ceil``, ``round``, ``logical_and``, ``logical_or``, ``logical_xor``,
``logical_not`` mirror their NumPy namesakes; ``where`` and ``piecewise``
select between values. ``take(table, codes, axis)`` looks up a table over a
category axis at each entity's category; ``group_sum(values, codes, axis)``
adds up each entity's value into the member of *axis* its code names;
``positions(axis)`` gives the position of each member of *axis*.
``abs`` and ``round`` shadow the built-ins if imported by name; use them
as ``graph.abs`` and ``graph.round``.

The raw engine path (``dt_model.engine.frontend.graph``) remains available
for engine-level work (DAG construction, backends, debugging).  (See
``dt_model/README.md`` for the module-role convention behind this layout.)
"""
# SPDX-License-Identifier: Apache-2.0

from .engine.frontend.graph import (
    Node,
    abs,
    ceil,
    exp,
    floor,
    function_call,
    group_sum,
    log,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    maximum,
    minimum,
    piecewise,
    positions,
    round,
    sign,
    sqrt,
    take,
    where,
)

__all__ = [
    "Node",
    "abs",
    "ceil",
    "exp",
    "floor",
    "function_call",
    "group_sum",
    "log",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "maximum",
    "minimum",
    "piecewise",
    "positions",
    "round",
    "sign",
    "sqrt",
    "take",
    "where",
]
