from typing import Iterable, List, Sequence

from magma_core.simulation.stage import BaseTaskStage, CompletionAnswerStage


def materialize_completion_answer_stages(
        stages: Sequence[BaseTaskStage],
        detection_tool_names: Iterable[str],
    ) -> List[BaseTaskStage]:
    """Replace answer flags with explicit say-only completion stages."""

    detector_names = sorted(set(detection_tool_names))
    materialized: List[BaseTaskStage] = []
    for stage in stages:
        materialized.append(stage)
        stage_input = stage.get_stage_input()
        if not stage_input.flag_answer_to_user:
            continue

        stage_input.flag_answer_to_user = False
        reset_at_end = stage.should_reset_at_end()
        stage.global_parameters.reset_at_end = False
        completion = CompletionAnswerStage(
            allowed_tools=detector_names,
            reset_at_end=reset_at_end,
        )
        completion.set_request_type(stage.get_request_type())
        materialized.append(completion)

    if any(
        stage.get_stage_input().flag_answer_to_user
        for stage in materialized
    ):
        raise RuntimeError("Completion stage materialization left an answer flag")
    return materialized
