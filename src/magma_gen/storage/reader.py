"""Shared v2 graph reader for the viewer and export launcher."""
from pathlib import Path
import json
from magma_core.protocol.agent import AgentInput
from magma_core.protocol.graph import SAVE_VERSION, CandidateRecord, SituationRecord


class SavedGraph:
    def __init__(self, folder: Path) -> None:
        self.folder = folder.resolve()
        config = self.folder / 'config.json'
        if config.is_symlink():
            raise ValueError('Invalid config location')
        self.metadata = json.loads(config.read_text())
        if self.metadata.get('schema_version') != SAVE_VERSION:
            raise ValueError('Unsupported graph format; only v2 is accepted')
        if self.metadata.get('export_complete') is not True:
            raise ValueError('Incomplete graph save')
        roots = self.metadata.get('roots')
        if not isinstance(roots, list) or any(type(value) is not int or value < 0 for value in roots) or len(set(roots)) != len(roots):
            raise ValueError('Invalid graph roots')
        self.situations: dict[int, SituationRecord] = {}
        self.candidates: dict[int, CandidateRecord] = {}
        self.candidate_inputs: dict[int, AgentInput] = {}
        # Carry the expected parent through traversal to validate each link.
        pending: list[tuple[int, int | None]] = [(root, None) for root in roots]
        while pending:
            situation_id, parent_id = pending.pop()
            if situation_id in self.situations or situation_id < 0:
                raise ValueError('Repeated or cyclic situation reference')
            path = self.folder / f'{situation_id}.json'
            if path.is_symlink() or path.resolve().parent != self.folder:
                raise ValueError('Invalid situation location')
            record = SituationRecord.model_validate_json(path.read_text())
            if record.id != situation_id or record.parent_id != parent_id:
                raise ValueError('Inconsistent situation parent or identifier')
            self.situations[situation_id] = record
            for candidate in record.candidates:
                if candidate.id in self.candidates or candidate.parent_id != parent_id or candidate.stage_id != record.stage_id:
                    raise ValueError('Duplicate or inconsistent candidate')
                self.candidates[candidate.id] = candidate
                self.candidate_inputs[candidate.id] = record.input
                pending.extend((link.situation_id, candidate.id) for link in candidate.links)
