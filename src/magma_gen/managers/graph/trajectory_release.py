# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
from functools import partial

from magma_core.simulation.data_structures import (
    TemplateInstruction,
    UserInstruction,
)
from magma_core.protocol.payload.user_sim_payload import (
    GenInstructionPayload,
    ParaphrasingPayload,
)

from magma_gen.managers.graph.mixin_base import GraphManagerMixin
from magma_gen.managers.counter import (
    FinishedTrajectory,
    RootTrajectory,
    StageRetryTrajectory,
)


class TrajectoryReleaseMixin(GraphManagerMixin):
    """
    Consumes successful trajectories released by the counter.

    Released trajectories either retry existing roots/stages, generate a new
    templated instruction, paraphrase a user instruction, or directly enqueue
    the next situation.
    """

    def _periodic_success_get(self, period: float) -> None:
        """
        Background loop moving successful trajectories back into graph work.

        The counter releases successes only when the branching/launch policy
        allows their continuation. This thread polls that release queue and
        turns each trajectory into the next pending SituationNode.
        """
        try:
            self.no_more_node_availaible = 0
            while self.thread_running:
                self.counter_manager.trajectory_available.wait(period)
                if not self.thread_running:
                    break
                self.release_updating.set()
                self.counter_manager.trajectory_available.clear()

                try:
                    new_trajs = self.counter_manager.extract_news_success_trajectory()

                    if not new_trajs:
                        self.no_more_node_availaible += 1
                    else:
                        self.no_more_node_availaible = 0
                        self.logger.info(
                            "Received %d released success trajectories from the counter",
                            len(new_trajs),
                        )

                    for traj in new_trajs:
                        self._handle_released_trajectory(traj)
                finally:
                    self.release_updating.clear()
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e

        self.thread_running = False

    def _handle_released_trajectory(self, traj: FinishedTrajectory) -> None:
        """
        Dispatch a released trajectory to retry, generation, paraphrasing, or
        direct situation creation.
        """
        if isinstance(traj, StageRetryTrajectory):
            self._requeue_initial_stage_nodes(traj.stage_id)
            return

        if isinstance(traj, RootTrajectory):
            self._requeue_root_nodes()
            return

        continuation = traj.continuation
        if continuation is None or continuation.situation is None:
            raise RuntimeError(
                "A success trajectory from the last stage tried to create a new stage"
            )
        next_situation = continuation.situation

        if continuation.resume_suspended and isinstance(
            next_situation.instruction,
            (TemplateInstruction, UserInstruction),
        ):
            raise RuntimeError(
                "A suspended execution can resume only behind an empty stage input"
            )

        self.logger.info(
            "Re-injecting success trajectory node=%d stage=%d towards next situation type=%s",
            traj.terminal_node.id,
            traj.terminal_node.get_stage_id(),
            next_situation.instruction.__class__.__name__,
        )

        if isinstance(next_situation.instruction, TemplateInstruction):
            if self.worker is None:
                raise RuntimeError(
                    "Template instructions require an active backend."
                )
            payload = self._build_gen_payload(traj)
            with self.paraphrasing_lock:
                self.pending_instruction_releases += 1
            try:
                self.worker.submit(
                    payload,
                    callback=partial(self._on_gen_done, submitted_traj=traj),
                )
            except BaseException:
                with self.paraphrasing_lock:
                    self.pending_instruction_releases -= 1
                raise
            return

        if isinstance(next_situation.instruction, UserInstruction):
            self._submit_paraphrasing(traj)
            return

        self.create_situation_node(continuation, traj.terminal_node)

    def release_deferred_input(self, traj: FinishedTrajectory) -> None:
        """Publish an already selected input through the normal instruction pipeline."""
        try:
            if (
                traj.continuation is None
                or traj.continuation.situation is None
                or traj.continuation.reset_step
            ):
                raise ValueError(
                    "A deferred input must remain in its current graph stage"
                )
            instruction = traj.continuation.situation.instruction
            release_is_async = self.worker is not None and isinstance(
                instruction,
                (TemplateInstruction, UserInstruction),
            )
            self._handle_released_trajectory(traj)
        except BaseException:
            self._release_pending_stage_reservation(traj)
            raise
        if not release_is_async:
            self._release_pending_stage_reservation(traj)

    def _release_pending_stage_reservation(
        self,
        traj: FinishedTrajectory,
    ) -> None:
        stage_id = traj.reserved_pending_stage_id
        if stage_id is None:
            return
        traj.reserved_pending_stage_id = None
        self.counter_manager.del_pending_per_stage(stage_id)

    def _requeue_root_nodes(self) -> None:
        """Requeue root situations after the counter asks for a root retry."""
        for root_node in self.root_nodes:
            self.counter_manager.count_pending_per_stage(0)
            self.enqueue_model_work(root_node)
        self.logger.info(
            "Re-queued %d root situation(s) after a root trajectory retry",
            len(self.root_nodes),
        )

    def _requeue_initial_stage_nodes(self, stage_id: int) -> None:
        """Requeue the saved initial SituationNodes for a failed stage."""
        nodes = self.retry_stage_nodes.get(stage_id, [])
        if len(nodes) == 0:
            self.logger.warning(
                "Cannot retry stage %d because no initial stage node is registered",
                stage_id,
            )
            return

        for node in nodes:
            self.counter_manager.count_pending_per_stage(stage_id)
            if node.resume_suspended:
                self.enqueue_resume_work(node)
            else:
                self.enqueue_model_work(node)
        self.logger.info(
            "Re-queued %d initial situation node(s) for stage %d retry",
            len(nodes),
            stage_id,
        )

    ## HANDLING PAYLOADS #####

    def _submit_paraphrasing(self, traj: FinishedTrajectory) -> None:
        """
        Submit a user-instruction paraphrasing job and remember its trajectory.
        """
        continuation = traj.continuation
        if continuation is None or continuation.situation is None:
            raise RuntimeError("Cannot paraphrase a missing next situation")

        if self.worker is None:
            self.create_situation_node(continuation, traj.terminal_node)
            return

        instruction = continuation.situation.instruction.get_content()
        with self.paraphrasing_lock:
            if instruction not in self.pending_for_paraphrasing:
                self.pending_for_paraphrasing[instruction] = {
                    "id": len(self.pending_for_paraphrasing),
                    "previous": [],
                    "waiting": [],
                }

            payload = self._build_paraphrasing_payload(traj)
            self.pending_for_paraphrasing[instruction]["waiting"].append(traj)
            self.pending_instruction_releases += 1
        try:
            self.worker.submit(
                payload,
                callback=partial(
                    self._on_paraphrasing_done,
                    submitted_traj=traj,
                ),
            )
        except BaseException:
            with self.paraphrasing_lock:
                self.pending_instruction_releases -= 1
            raise

    def _build_paraphrasing_payload(
        self,
        traj: FinishedTrajectory,
    ) -> ParaphrasingPayload:
        """
        Build the paraphrasing request from the local conversation history.
        """
        if traj.continuation is None or traj.continuation.situation is None:
            raise RuntimeError("Cannot build paraphrasing payload without next situation")

        queries = []
        conversation = []
        node = traj.terminal_node
        target_instruction = traj.continuation.situation.instruction.get_content()

        while node is not None:
            conversation.append({
                "author": "MODEL",
                "content": node.get_answer().to_dict().get("say", ""),
            })
            instruction = node.get_input_situation().instruction
            if isinstance(instruction, UserInstruction):
                queries.append(instruction.get_content())
                author = "USER"
            else:
                author = "SYSTEM"
            conversation.append({
                "author": author,
                "content": instruction.get_content(),
            })
            node = node.get_last_agent_parent()

        queries.append(target_instruction)
        return ParaphrasingPayload(
            queries=queries,
            real_conversation=conversation[-4:],
            previous_variant=(
                self.pending_for_paraphrasing[target_instruction]["previous"].copy()
            ),
            id=self.pending_for_paraphrasing[target_instruction]["id"],
        )

    def _build_gen_payload(self, traj: FinishedTrajectory) -> GenInstructionPayload:
        """
        Build a template-instruction generation request.

        Similar templates share a short variant memory so the user simulator
        avoids producing identical instructions repeatedly.
        """
        if (
            traj.continuation is None
            or traj.continuation.situation is None
            or not isinstance(
                traj.continuation.situation.instruction,
                TemplateInstruction,
            )
        ):
            raise RuntimeError()

        key = (
            f"{traj.terminal_node.get_stage_id()}-"
            f"{traj.continuation.situation.instruction.template}"
        )
        with self.paraphrasing_lock:
            if key not in self.pending_for_paraphrasing:
                payload_id = len(self.pending_for_paraphrasing)
                variants = []
                self.pending_for_paraphrasing[key] = {
                    "trajs": [traj],
                    "id": payload_id,
                    "variants": variants,
                }
            else:
                self.pending_for_paraphrasing[key]["trajs"].append(traj)
                payload_id = self.pending_for_paraphrasing[key]["id"]
                variants = self.pending_for_paraphrasing[key]["variants"]

        return GenInstructionPayload(
            traj.continuation.situation.instruction.template,
            traj.continuation.situation.instruction.context,
            traj.terminal_node.get_answer().to_dict().get("say", ""),
            variants,
            payload_id,
        )

    def _on_gen_done(
        self,
        fut: Future,
        submitted_traj: FinishedTrajectory | None = None,
    ) -> None:
        """Callback for generated template instructions."""
        traj = submitted_traj
        try:
            payload_id, result = fut.result()
            with self.paraphrasing_lock:
                key = None
                for current_key, data in self.pending_for_paraphrasing.items():
                    if data["id"] == payload_id:
                        if traj is None:
                            traj = data["trajs"].pop(0)
                        else:
                            data["trajs"].remove(traj)
                        key = current_key
                        break

            if traj is None or key is None:
                raise RuntimeError(
                    "Received a generated instruction with no waiting trajectory"
                )
            if traj.continuation is None or traj.continuation.situation is None:
                raise RuntimeError(
                    "A success trajectory from the last stage tried to create a new stage"
                )

            with self.paraphrasing_lock:
                self.pending_for_paraphrasing[key]["variants"].append(result)
                if len(self.pending_for_paraphrasing[key]["variants"]) > 5:
                    self.pending_for_paraphrasing[key]["variants"].pop(0)

            traj.continuation.situation.instruction.set_content(result)
            self.create_situation_node(traj.continuation, traj.terminal_node)
        finally:
            if traj is not None:
                self._release_pending_stage_reservation(traj)
            with self.paraphrasing_lock:
                self.pending_instruction_releases -= 1

    def _on_paraphrasing_done(
        self,
        fut: Future,
        submitted_traj: FinishedTrajectory | None = None,
    ) -> None:
        """Callback for user-instruction paraphrases."""
        traj = submitted_traj
        try:
            payload_id, result = fut.result()
            matched_payload = False
            with self.paraphrasing_lock:
                for data in self.pending_for_paraphrasing.values():
                    if data["id"] == payload_id:
                        if traj is None:
                            traj = data["waiting"].pop(0)
                        else:
                            data["waiting"].remove(traj)
                        matched_payload = True
                        break

            if traj is None or not matched_payload:
                raise RuntimeError("Received a paraphrase with no waiting trajectory")
            if traj.continuation is None or traj.continuation.situation is None:
                raise RuntimeError(
                    "A success trajectory from the last stage tried to create a new stage"
                )

            original_instruction = traj.continuation.situation.instruction.get_content()
            traj.continuation.situation.instruction = UserInstruction(result)
            with self.paraphrasing_lock:
                previous = self.pending_for_paraphrasing[original_instruction]["previous"]
                previous.append(result)
                if len(previous) > 5:
                    previous.pop(0)

            self.create_situation_node(traj.continuation, traj.terminal_node)
        finally:
            if traj is not None:
                self._release_pending_stage_reservation(traj)
            with self.paraphrasing_lock:
                self.pending_instruction_releases -= 1
