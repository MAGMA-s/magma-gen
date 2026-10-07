"""Run-scoped command delivery and browser presence, under the catalog lock."""
from time import monotonic

from magma_gen.observation.control import (
    COACH_PRESENCE_SECONDS, CommandResult, ControlDelivery, ControlStatus, ViewerCommand,
)


class RunControl:
    def __init__(self) -> None:
        self.status = ControlStatus()
        self.commands: dict[str, ViewerCommand] = {}
        self.results: dict[str, CommandResult] = {}
        self.session_id: str | None = None
        self.present_until = 0.0

    def expire_presence(self) -> None:
        if self.session_id is not None and monotonic() >= self.present_until:
            self.session_id = None
            self.status.coach_mode_active = False
            self.status.session_id = None

    def submit(self, command: ViewerCommand) -> dict:
        previous = self.commands.get(command.command_id)
        if previous is not None:
            if previous != command:
                raise ValueError("Command id already used with different content")
            return self.result(command.command_id)
        self.expire_presence()
        if not self.status.available or not self.status.accepting:
            raise ValueError(self.status.reason or "Runner no longer accepts commands")
        if command.kind == "coach_mode" and command.enabled:
            if self.session_id not in (None, command.session_id):
                raise ValueError("Another tab owns Coach mode")
            self.session_id = command.session_id
            self.present_until = monotonic() + COACH_PRESENCE_SECONDS
        elif self.session_id != command.session_id:
            raise ValueError("This tab does not own Coach mode")
        elif command.kind == "intervention" and not self.status.coach_mode_active:
            raise ValueError("Wait for the runner to confirm Coach mode")
        self.commands[command.command_id] = command.model_copy(deep=True)
        return self.result(command.command_id)

    def result(self, command_id: str) -> dict:
        if command_id not in self.commands:
            raise KeyError(command_id)
        result = self.results.get(command_id)
        return result.model_dump(mode="json") if result else {"command_id": command_id, "status": "pending"}

    def presence(self, session_id: str) -> None:
        self.expire_presence()
        if not self.status.accepting or self.session_id != session_id:
            raise ValueError("Coach session is no longer active")
        self.present_until = monotonic() + COACH_PRESENCE_SECONDS

    def exchange(self, status: ControlStatus, results: list[CommandResult]) -> ControlDelivery:
        self.expire_presence()
        if not self.status.accepting:
            return ControlDelivery()
        self.status = status.model_copy(deep=True)
        if self.status.session_id != self.session_id:
            self.status.coach_mode_active = False
            self.status.session_id = None
        for result in results:
            command = self.commands.get(result.command_id)
            if command is None:
                raise ValueError("Result refers to an unknown command")
            self.results[result.command_id] = result
            if (command.kind == "coach_mode" and self.session_id == command.session_id
                    and (result.status == "rejected" or command.enabled is False)):
                self.session_id = None
                self.status.coach_mode_active = False
                self.status.session_id = None
        if not status.accepting:
            self.close()
        return ControlDelivery(
            commands=[command for key, command in self.commands.items() if key not in self.results],
            session_id=self.session_id,
            lease_seconds=max(0.0, self.present_until - monotonic()) if self.session_id else 0.0,
        )

    def close(self) -> None:
        self.status.accepting = False
        self.status.coach_mode_active = False
        self.status.session_id = None
        self.status.reason = "Run stopped accepting commands"
        self.session_id = None
        for key in self.commands:
            if key not in self.results:
                self.results[key] = CommandResult(command_id=key, status="rejected", message=self.status.reason)
