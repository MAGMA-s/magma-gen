# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List
import logging
from concurrent.futures import Future

from magma_core.protocol.payload.format_coaching import FormatFixPayload
from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection, ReinjectionAnchor
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from .coach_base import BaseCoach, SharedCoachingState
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
        goal_description: str,
        tools: List,
    ) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FORMAT_ERROR:
            raise RuntimeError(f"Unexpected request event {request.terminal_event} for format coach")
        if request.focus != RepairFocus.FORMAT_FIX:
            raise RuntimeError(f"Unexpected focus {request.focus} for format coach")
        if not isinstance(request.target_node, (AgentNode, CommanderNode)):
            raise RuntimeError("Format coaching expects an agent or commander target")

        situation = request.target_node.get_situation()
        payload = FormatFixPayload(
            stage_description=goal_description,
            user_instruction=situation.instruction.get_content(),
            memory=situation.memory,
            tools=tools,
            attributes=situation.attributes,
            invalid_answer=request.invalid_answer,
            id=request.target_node.get_id(),
        )
        self.shared_state.submit(payload, callback=self._on_format_correction)
        return True

    def _parse_corrected_answer(self, raw_output: str):
        # Kept as a thin wrapper so the format coach still exposes the same
        # parsing contract while delegating the actual JSON validation to the
        # shared helper.
        return self._parse_json_answer(raw_output)

    def _on_format_correction(self, fut: Future) -> None:
        _, out = fut.result()
        request = self.shared_state.get_active_request()
        parsed_answer = self._parse_corrected_answer(out)

        if parsed_answer is None:
            self.logger.warning(
                "Format coaching of node %d failed because the corrected answer is still invalid",
                request.target_node.get_id(),
            )
            self.shared_state.add_fixed_answer(
                FixedAnswer(
                    fixed_node=request.target_node,
                    traj_solved=1,
                )
            )
            return

        waiting_before, pruned_waiting = self._complete_request(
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
            pruned_waiting + 1,
            pruned_waiting,
            waiting_before,
        )
