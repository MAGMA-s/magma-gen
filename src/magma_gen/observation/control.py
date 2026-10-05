"""Viewer control messages; graph objects never cross this boundary."""
from typing import Literal

from pydantic import Field, model_validator
from magma_core.protocol.agent import AgentDecision, ContractModel

VIEWER_PROTOCOL_VERSION = 2
COACH_PRESENCE_SECONDS = 20.0


class ViewerCommand(ContractModel):
    command_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    kind: Literal["coach_mode", "intervention"]
    enabled: bool | None = None
    node_id: int | None = None
    decision: AgentDecision | None = None
    reason: str = ""
    expected_decision: str = ""

    @model_validator(mode="after")
    def validate_content(self) -> "ViewerCommand":
        if self.kind == "coach_mode":
            if self.enabled is None:
                raise ValueError("Coach mode requires enabled")
            if self.node_id is not None or self.decision is not None or self.reason or self.expected_decision:
                raise ValueError("Coach mode cannot contain an intervention")
        else:
            if self.enabled is not None or self.node_id is None or self.decision is None:
                raise ValueError("An intervention requires node_id and decision")
            if bool(self.decision.say.strip()) == bool(self.decision.tool_calls):
                raise ValueError("Supply either a nonempty say or tool calls")
            if self.decision.tool_calls and self.decision.say:
                raise ValueError("Tool calls cannot contain say")
            if not self.reason.strip() or not self.expected_decision.strip():
                raise ValueError("Reason and expected decision are required")
        return self


class CommandResult(ContractModel):
    command_id: str
    status: Literal["accepted", "rejected"]
    message: str = ""
    coaching_request_id: int | None = None


class ControlStatus(ContractModel):
    available: bool = False
    accepting: bool = True
    reason: str = "Runner initializing"
    coach_mode_active: bool = False
    session_id: str | None = None


class CoachPresence(ContractModel):
    session_id: str = Field(min_length=1)


class ControlDelivery(ContractModel):
    commands: list[ViewerCommand] = Field(default_factory=list)
    session_id: str | None = None
    lease_seconds: float = Field(default=0, ge=0, le=COACH_PRESENCE_SECONDS)
