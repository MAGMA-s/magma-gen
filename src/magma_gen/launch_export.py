"""Select recorded graph examples and render datasets through local entry points."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from magma_core.protocol.agent_export import ExportExample, GenExporter, load_exporter
from magma_core.dataset_export import completed_export, export_signature, write_datasets
from .storage.reader import SavedGraph
from magma_gen import __version__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export generation graphs with an installed agent')
    parser.add_argument('folder_name', type=Path)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--options', type=Path)
    parser.add_argument('--skip-pre-made', action='store_true')
    parser.add_argument('--validation-ratio', type=float, default=.05)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--shuffle-seed', type=int, default=42)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    if not args.folder_name.is_dir():
        raise ValueError('The source directory does not exist')
    options = json.loads(args.options.read_text()) if args.options else {}
    if not isinstance(options, dict):
        raise ValueError('Export options must be an object')
    exporter = load_exporter('magma.export.gen', args.agent, GenExporter)
    graphs = []
    sources = {}
    failures = []
    for config_path in sorted(args.folder_name.rglob('config.json')):
        folder = config_path.parent.resolve()
        try:
            graph = SavedGraph(folder)
        except (ValueError, OSError) as error:
            print(f'Skipping {folder}: {error}')
            continue
        if (graph.metadata.get('agent_id'), graph.metadata.get('agent_version')) != (exporter.agent_id, exporter.agent_version):
            failures.append({'source': str(folder), 'error': 'Incompatible producer identity/version'})
            continue
        source_hash = sha256(config_path.read_bytes())
        for situation_id in sorted(graph.situations):
            source_hash.update(str(situation_id).encode())
            source_hash.update((folder / f'{situation_id}.json').read_bytes())
        sources[str(folder)] = source_hash.hexdigest()
        graphs.append((folder, graph))
    settings = dict(agent_id=exporter.agent_id, agent_version=exporter.agent_version,
                    producer={'package': 'magma_gen', 'version': __version__},
                    options=options, validation_ratio=args.validation_ratio, split_seed=args.split_seed,
                    shuffle_seed=args.shuffle_seed)
    signature = export_signature(sources, settings)
    destination = args.folder_name / 'datasets'
    if args.skip_pre_made and not failures and completed_export(destination, signature):
        print(f'Skipping completed export {destination}')
        return
    tasks = {}
    shuffle_random = random.Random(args.shuffle_seed)
    for folder, graph in graphs:
        examples = []
        for situation in sorted(graph.situations.values(), key=lambda item: item.id):
            scored = []
            for candidate in situation.candidates:
                if (candidate.kind != 'agent' or candidate.response_status != 'completed'
                        or not candidate.execution_finished or candidate.coaching.get('diagnosed_as_faulty')):
                    continue
                score = 0.0
                for depth, (_, stage) in enumerate(sorted(candidate.score.items(), key=lambda item: int(item[0].removeprefix('stage_'))), 1):
                    total = stage.get('total_child', 0)
                    if total:
                        score += 0.4 ** depth * (stage.get('optimal', 0) + 0.5 * stage.get('non-optimal', 0)) / total
                scored.append((score, candidate))
            best = max((score for score, _ in scored), default=0)
            if best <= 0.1:
                continue
            for score, candidate in sorted(scored, key=lambda item: (-item[0], item[1].id)):
                if best - score <= 0.1:
                    # Copy each candidate's input so saved situations keep their original order.
                    export_input = situation.input.model_copy(deep=True)
                    shuffle_random.shuffle(export_input.tools)
                    attribute_items = list(export_input.attributes.items())
                    shuffle_random.shuffle(attribute_items)
                    export_input.attributes = dict(attribute_items)
                    memory_list = export_input.memory.get('memory_list')
                    if isinstance(memory_list, list):
                        shuffle_random.shuffle(memory_list)
                    examples.append(ExportExample(example_id=f"{situation.id}:{candidate.id}", input=export_input, candidate=candidate))
        task_rows = {}
        for result in exporter.export(examples, options=options):
            if result.status == 'error':
                failures.append({'source': str(folder), 'example_id': result.example_id, 'error': result.reason})
            for record in result.records:
                task_rows.setdefault(record.dataset, []).append(record.data)
        tasks[str(folder)] = task_rows
    if not graphs:
        raise ValueError('No compatible generation graphs found')
    files = write_datasets(destination, tasks, filenames=exporter.renderer.filenames, signature=signature,
                           settings=settings, failures=failures, validation_ratio=args.validation_ratio,
                           split_seed=args.split_seed)
    print(f'Exported {len(graphs)} graphs to {destination}; failures={len(failures)}')


if __name__ == '__main__':
    main(parse_args())
