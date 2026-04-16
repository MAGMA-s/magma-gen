# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List
import logging
from concurrent.futures import Future

from magma_core.protocol.payload.format_coaching import FormatFixPayload
from magma_gen.data_generator.data_graph import NodeInjection, ReinjectionAnchor
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from .coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus


class FormatCoaching(BaseCoach):
    """
    Coaching for malformed agent answers that never reached the executor.
    """

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.logger = logging.getLogger("COACHING.FORMAT")

    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FORMAT_ERROR:
            raise RuntimeError(f"Unexpected request event {request.terminal_event} for format coach")
        if request.focus != RepairFocus.FORMAT_FIX:
            raise RuntimeError(f"Unexpected focus {request.focus} for format coach")
        target_node = self._require_coach_target(
            request.target_node,
            "Format coaching expects an agent or commander target",
        )
        goal_description = self._require_goal_description(context)
        tools = self._require_tools(context)
        situation = target_node.get_situation()
        payload = FormatFixPayload(
            stage_description=goal_description,
            user_instruction=situation.instruction.get_content(),
            memory=situation.memory,
            tools=tools,
            attributes=situation.attributes,
            invalid_answer=request.invalid_answer,
            id=target_node.get_id(),
        )
        self._set_request(request)
        self.shared_state.submit(payload, callback=self._on_format_correction)
        return True

    def _parse_corrected_answer(self, raw_output: str):
        # Kept as a thin wrapper so the format coach still exposes the same
        # parsing contract while delegating the actual JSON validation to the
        # shared helper.
        return self._parse_json_answer(raw_output)

    def _on_format_correction(self, fut: Future) -> None:
        _, out = fut.result()
        if self.request is None:
            raise RuntimeError("Format correction callback lost track of its request")
        request = self.request
        parsed_answer = self._parse_corrected_answer(out)

        if parsed_answer is None:
            self.logger.warning(
                "Format coaching of node %d failed because the corrected answer is still invalid",
                request.target_node.get_id(),
            )
            self.request = None
            self._abort_request(request)
            return

        outcome = self._complete_request(
            request,
            fixed_node=request.target_node,
            main=NodeInjection(
                answer=parsed_answer,
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
        self.logger.info(
            "Completed format coaching for node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            request.target_node.get_id(),
            request.stage_id,
            outcome.traj_solved,
            outcome.pruned_waiting,
            outcome.waiting_before,
        )
        self.request = None
