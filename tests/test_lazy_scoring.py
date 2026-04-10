# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_gen.scoring.commander_scoring.lazy_scoring import LazyCommanderScorer


def _task_description():
    return {
        "task_description": "Sort objects safely.",
        "stages_description": [
            {
                "instruction": "Launch a cycle for cube and cup.",
                "goal_description": "Understand the initial cycle request.",
                "empty_instruction": False,
                "linked_to_prev": False,
                "text_only": True,
                "composite": [],
            },
            {
                "instruction": "For this cycle, cube goes to zone_a.",
                "goal_description": "Use the clarified assignment.",
                "empty_instruction": False,
                "linked_to_prev": True,
                "text_only": False,
                "composite": [],
            },
        ],
    }


def test_lazy_commander_scorer_uses_group_root_instruction_for_linked_stage() -> None:
    scorer = LazyCommanderScorer(_task_description())

    payload = scorer.build_leaf_evaluation(
        answer={"think": "reason", "say": "done"},
        situations=[{"memory": []}],
        stage=1,
        success=True,
    )

    assert payload.to_dict()["user_instruction"] == "Launch a cycle for cube and cup."
