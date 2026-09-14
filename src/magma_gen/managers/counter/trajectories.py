from typing import List, Optional
import logging

from magma_gen.graph import AgentNode, StageContinuation, StageEndStatus

logger = logging.getLogger("COUNTER")

class FinishedTrajectory():

    continuation: Optional[StageContinuation]
    terminal_node : AgentNode
    optimal : bool
    reserved_pending_stage_id: Optional[int]

    traj_id : Optional[List[int]]
    coaching_attempt_ids : Optional[set[int]]

    def __init__(
            self,
            continuation: Optional[StageContinuation],
            terminal_node : AgentNode,
            optimal : bool,
            reserved_pending_stage_id: Optional[int] = None,
    ) -> None:
        self.continuation = continuation
        self.terminal_node = terminal_node
        self.optimal = optimal
        self.reserved_pending_stage_id = reserved_pending_stage_id
        self.traj_id = None
        self.coaching_attempt_ids = None

    def get_traj_id(self) -> List[int]:
        if self.traj_id is None:
            self.traj_id = self._compute_traj_id()
        return self.traj_id

    def get_coaching_attempt_ids(self) -> set[int]:
        if self.coaching_attempt_ids is None:
            self.coaching_attempt_ids = self._compute_coaching_attempt_ids()
        return self.coaching_attempt_ids

    def _compute_traj_id(self) -> List[int]:
        if self.terminal_node.is_internal_execution():
            # Internal execution nodes are graph mechanics, not model
            # decisions, so trajectory identities skip them.
            agent_node = self.terminal_node.get_last_agent_parent()

            if agent_node is None:
                raise RuntimeError(
                    "Invisible terminal node detected without a visible parent: "
                    f"{self.terminal_node.get_id()}"
                )
        else:
            agent_node = self.terminal_node

        traj = [agent_node.get_id()]
        agent_node = agent_node.get_last_agent_parent()
        while not agent_node is None:
        
            if agent_node.stage_end != StageEndStatus.ONGOING:
                break 

            traj.insert(0,agent_node.get_id())
            agent_node = agent_node.get_last_agent_parent()

        if len(traj) == 0:
            raise RuntimeError(f"Impossible to obtain precedent parent for node {self.terminal_node.get_id()}")

        return traj

    def _compute_coaching_attempt_ids(self) -> set[int]:
        attempts = set()
        agent_node = self.terminal_node
        while agent_node is not None:
            attempts.update(agent_node.get_coaching_attempt_ids())
            agent_node = agent_node.get_last_agent_parent()
        return attempts

class RootTrajectory(FinishedTrajectory):

    def __init__(self) -> None:
        super().__init__(None, None, None) #type: ignore


class StageRetryTrajectory(FinishedTrajectory):

    stage_id: int

    def __init__(self, stage_id: int) -> None:
        super().__init__(None, None, None) #type: ignore
        self.stage_id = stage_id
