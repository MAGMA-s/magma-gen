from datetime import datetime
from pathlib import Path
from typing import Optional

from magma_gen import launch_many


def _result(index: int, folder_name: str, return_code: Optional[int], error: Optional[str] = None):
    now = datetime.now()
    return launch_many.GenerationResult(
        index=index,
        folder_name=folder_name,
        command=["python3", "-m", "magma_gen.launch"],
        return_code=return_code,
        started_at=now,
        ended_at=now,
        log_path=Path("logs") / f"{folder_name}.log",
        error=error,
    )


def test_launch_many_parses_known_args_and_forwards_launch_args() -> None:
    args = launch_many.parse_args(
        [
            "batch",
            "-d",
            "scenario.definition",
            "-x",
            "2",
            "--mode",
            "single",
            "-bi",
            "backend_a",
        ]
    )

    assert args.folder_prefix == "batch"
    assert args.definition == "scenario.definition"
    assert args.count == 2
    assert args.launch_args == ["--mode", "single", "-bi", "backend_a"]


def test_launch_many_parses_preset_args() -> None:
    args = launch_many.parse_args(
        [
            "batch",
            "-p",
            "scenario.preset",
            "-x",
            "2",
            "--mode",
            "single",
        ]
    )

    assert args.folder_prefix == "batch"
    assert args.preset == "scenario.preset"
    assert args.definition is None
    assert args.count == 2
    assert args.launch_args == ["--mode", "single"]


def test_launch_many_builds_numbered_folder_names_and_commands() -> None:
    folder_name = launch_many.build_folder_name("batch", 7, 4)
    command = launch_many.build_launch_command(folder_name, "scenario.definition", ["--mode", "single"])
    preset_command = launch_many.build_launch_command(
        folder_name,
        "scenario.preset",
        ["--mode", "single"],
        target_type="preset",
    )

    assert folder_name == "batch_0007"
    assert command[-5:] == ["batch_0007", "-d", "scenario.definition", "--mode", "single"]
    assert preset_command[-5:] == ["batch_0007", "-p", "scenario.preset", "--mode", "single"]


def test_launch_many_parses_config_blocks_with_defaults_and_block_args() -> None:
    blocks = launch_many.parse_config_blocks(
        {
            "defaults": {
                "args": ["--mode", "single"],
                "seed": 100,
                "max_total_target_steps": 15,
                "separator": "-",
                "width": 0,
            },
            "blocks": [
                {
                    "name": "color_sorting",
                    "definition": "scenario.color_sorting",
                    "count": 2,
                },
                {
                    "name": "stacking",
                    "preset": "scenario.stacking_preset",
                    "count": 1,
                    "max_total_target_steps": 22,
                    "args": ["--nb_branch", "4"],
                },
            ],
        }
    )
    plans = launch_many.build_plans_from_blocks(blocks, ["--no_randomized"])

    assert [plan.folder_name for plan in plans] == [
        "color_sorting-1",
        "color_sorting-2",
        "stacking-1",
    ]
    assert [plan.target for plan in plans] == [
        "scenario.color_sorting",
        "scenario.color_sorting",
        "scenario.stacking_preset",
    ]
    assert [plan.target_type for plan in plans] == [
        "definition",
        "definition",
        "preset",
    ]
    assert plans[0].extra_args == [
        "--mode",
        "single",
        "--max_total_target_steps",
        "15",
        "--no_randomized",
        "--seed",
        "100",
    ]
    assert plans[2].extra_args == [
        "--mode",
        "single",
        "--nb_branch",
        "4",
        "--max_total_target_steps",
        "22",
        "--no_randomized",
        "--seed",
        "100",
    ]


def test_launch_many_loads_generation_plans_from_config_file(tmp_path) -> None:
    config_path = tmp_path / "batch_plan.json"
    config_path.write_text(
        """
        {
          "defaults": {"seed": 200},
          "blocks": [
            {"name": "color_sorting", "definition": "scenario.color_sorting", "count": 2}
          ]
        }
        """,
        encoding="utf-8",
    )

    args = launch_many.parse_args(["--config", str(config_path), "--", "-c", "config.yaml"])
    plans = launch_many.build_generation_plans(args)

    assert [plan.folder_name for plan in plans] == ["color_sorting-1", "color_sorting-2"]
    assert [plan.extra_args for plan in plans] == [
        ["-c", "config.yaml", "--seed", "200"],
        ["-c", "config.yaml", "--seed", "201"],
    ]


def test_launch_many_continues_after_failed_generation(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_run_generation(index, folder_name, target, target_type, extra_args, log_dir):
        calls.append((index, folder_name, target, target_type, extra_args, log_dir))
        if index == 2:
            return _result(index, folder_name, 1)
        return _result(index, folder_name, 0)

    monkeypatch.setattr(launch_many, "run_generation", fake_run_generation)

    exit_code = launch_many.main(
        [
            "batch",
            "-d",
            "scenario.definition",
            "-x",
            "3",
            "--log-dir",
            str(tmp_path),
            "--mode",
            "single",
        ]
    )

    assert exit_code == 1
    assert [call[1] for call in calls] == ["batch_001", "batch_002", "batch_003"]
    assert all(call[2] == "scenario.definition" for call in calls)
    assert all(call[3] == "definition" for call in calls)
    assert all(call[4] == ["--mode", "single"] for call in calls)


def test_launch_many_continues_after_failed_generation_from_config(monkeypatch, tmp_path) -> None:
    calls = []
    config_path = tmp_path / "batch_plan.json"
    config_path.write_text(
        """
        {
          "defaults": {"seed": 300},
          "blocks": [
            {"name": "color_sorting", "definition": "scenario.color_sorting", "count": 2},
            {"name": "stacking", "preset": "scenario.stacking_preset", "count": 1}
          ]
        }
        """,
        encoding="utf-8",
    )

    def fake_run_generation(index, folder_name, target, target_type, extra_args, log_dir):
        calls.append((index, folder_name, target, target_type, extra_args, log_dir))
        if index == 2:
            return _result(index, folder_name, 1)
        return _result(index, folder_name, 0)

    monkeypatch.setattr(launch_many, "run_generation", fake_run_generation)

    exit_code = launch_many.main(
        [
            "--config",
            str(config_path),
            "--log-dir",
            str(tmp_path),
            "--",
            "--mode",
            "single",
        ]
    )

    assert exit_code == 1
    assert [call[1] for call in calls] == ["color_sorting-1", "color_sorting-2", "stacking-1"]
    assert [call[2] for call in calls] == [
        "scenario.color_sorting",
        "scenario.color_sorting",
        "scenario.stacking_preset",
    ]
    assert [call[3] for call in calls] == [
        "definition",
        "definition",
        "preset",
    ]
    assert [call[4] for call in calls] == [
        ["--mode", "single", "--seed", "300"],
        ["--mode", "single", "--seed", "301"],
        ["--mode", "single", "--seed", "300"],
    ]


def test_launch_many_can_stop_on_first_failure(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_run_generation(index, folder_name, target, target_type, extra_args, log_dir):
        calls.append(folder_name)
        return _result(index, folder_name, 1)

    monkeypatch.setattr(launch_many, "run_generation", fake_run_generation)

    exit_code = launch_many.main(
        [
            "batch",
            "-d",
            "scenario.definition",
            "-x",
            "3",
            "--log-dir",
            str(tmp_path),
            "--stop-on-error",
        ]
    )

    assert exit_code == 1
    assert calls == ["batch_001"]
