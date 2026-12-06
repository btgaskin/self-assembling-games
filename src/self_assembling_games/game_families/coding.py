"""Coding interaction: observations, choices and credit in execution order."""

from __future__ import annotations

from typing import TYPE_CHECKING
from ..core import Outcome

if TYPE_CHECKING:
    from ..model import ModelInstance

from .common import rows
from .participant_payoffs import (
    explicit_outcome,
    has_separate_payoffs,
    validate_separate_payoffs,
)


def initialize(model_instance: ModelInstance) -> None:
    rt, model, rule = (
        model_instance.runtime,
        model_instance.model,
        model_instance.learner,
    )
    for module in ["A", "B"]:
        rows(rt, module, list(range(4)), [0, 1], rule)
    pairs = [[a, b] for a in range(2) for b in range(2)]
    rows(rt, "R", pairs, list(range(4)), rule)
    if model == "SCOD":
        rows(rt, "salience", ["start"], ["A", "B", "AB"], rule)
        for module in ["RA", "RB"]:
            rows(rt, module, [0, 1], list(range(4)), rule)


def encounter(model_instance: ModelInstance) -> Outcome:
    rt, p, model = (
        model_instance.runtime,
        model_instance.parameters,
        model_instance.model,
    )
    x = rt.chance("nature", p.get("state_probabilities", [0.25] * 4))
    a = rt.decide("A", x, x)
    b = rt.decide("B", x, x)
    choices = [a, b]
    if model == "SCOD":
        selected_attention = rt.decide("salience", "start", "start")
        choices.append(selected_attention)
        module, context = (
            ("R", [a.option, b.option])
            if selected_attention.option == "AB"
            else (
                "R" + selected_attention.option,
                a.option if selected_attention.option == "A" else b.option,
            )
        )
    else:
        module, context = "R", [a.option, b.option]
    action = rt.decide(module, context, context)
    choices.append(action)
    target = (
        p["new_mapping"][x]
        if model == "CHANGE" and rt.clocks["play"] >= p["change_at"]
        else x
    )
    success = (
        bool(p["success_matrix"][x][action.option])
        if "success_matrix" in p
        else action.option == target
    )
    if has_separate_payoffs(p):
        return explicit_outcome(
            rt, p, choices, x, action.option, success, float(success)
        )
    outcome = Outcome(success, float(success))
    rt.credit(choices, outcome)
    return outcome


def validate(profile):
    from ..registry import validate_distribution

    p = profile.parameters
    if "state_probabilities" in p:
        validate_distribution(p["state_probabilities"], 4)
    if "success_matrix" in p:
        success_matrix = p["success_matrix"]
        allow_binary_numeric = has_separate_payoffs(p)
        if (
            not isinstance(success_matrix, list)
            or len(success_matrix) != 4
            or any(
                not isinstance(row, list)
                or len(row) != 4
                or any(
                    type(value) is not bool
                    and not (
                        allow_binary_numeric
                        and isinstance(value, (int, float))
                        and value in (0, 1)
                    )
                    for value in row
                )
                for row in success_matrix
            )
        ):
            raise ValueError("success_matrix must be a Boolean 4 × 4 matrix")
    if profile.model == "CHANGE":
        change_at = p.get("change_at")
        if type(change_at) is not int or change_at < 0:
            raise ValueError("CHANGE change_at must be a nonnegative integer")
        mapping = p.get("new_mapping")
        if (
            not isinstance(mapping, list)
            or len(mapping) != 4
            or any(type(v) is not int or not 0 <= v < 4 for v in mapping)
        ):
            raise ValueError("CHANGE new_mapping must map all four states to acts in 0..3")
    validate_separate_payoffs(profile, 4, 4)
