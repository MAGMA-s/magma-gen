# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORE_SRC = ROOT.parent / "magma-core-dev" / "src"
SCENARIOS_SRC = ROOT.parent / "magma-scenarios-dev" / "src"

for path in (SRC, CORE_SRC, SCENARIOS_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _ensure_sapien_stub() -> None:
    try:
        import sapien  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        sapien = types.ModuleType("sapien")

        class Pose:
            def __init__(self, *args, **kwargs):
                pass

        sapien.Pose = Pose

        render = types.ModuleType("sapien.render")

        class RenderMaterial:
            def __init__(self, *args, **kwargs):
                pass

        render.RenderMaterial = RenderMaterial
        sapien.render = render

        sys.modules["sapien"] = sapien
        sys.modules["sapien.render"] = render


def _ensure_mani_skill_stub() -> None:
    try:
        import mani_skill.envs.sapien_env  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        mani_skill = types.ModuleType("mani_skill")

        agents = types.ModuleType("mani_skill.agents")
        base_agent = types.ModuleType("mani_skill.agents.base_agent")

        class BaseAgent:
            pass

        base_agent.BaseAgent = BaseAgent
        agents.base_agent = base_agent

        envs = types.ModuleType("mani_skill.envs")
        sapien_env = types.ModuleType("mani_skill.envs.sapien_env")

        class BaseEnv:
            pass

        sapien_env.BaseEnv = BaseEnv
        envs.sapien_env = sapien_env

        sensors = types.ModuleType("mani_skill.sensors")
        camera = types.ModuleType("mani_skill.sensors.camera")

        class CameraConfig:
            def __init__(self, *args, **kwargs):
                pass

        camera.CameraConfig = CameraConfig
        sensors.camera = camera

        utils = types.ModuleType("mani_skill.utils")
        sapien_utils = types.ModuleType("mani_skill.utils.sapien_utils")

        def look_at(*args, **kwargs):
            return None

        sapien_utils.look_at = look_at
        utils.sapien_utils = sapien_utils

        structs = types.ModuleType("mani_skill.utils.structs")

        class MSPose:
            pass

        structs.Pose = MSPose

        structs_types = types.ModuleType("mani_skill.utils.structs.types")

        class GPUMemoryConfig:
            def __init__(self, *args, **kwargs):
                pass

        class SimConfig:
            def __init__(self, *args, **kwargs):
                pass

        structs_types.GPUMemoryConfig = GPUMemoryConfig
        structs_types.SimConfig = SimConfig
        structs.types = structs_types
        utils.structs = structs

        mani_skill.agents = agents
        mani_skill.envs = envs
        mani_skill.sensors = sensors
        mani_skill.utils = utils

        sys.modules["mani_skill"] = mani_skill
        sys.modules["mani_skill.agents"] = agents
        sys.modules["mani_skill.agents.base_agent"] = base_agent
        sys.modules["mani_skill.envs"] = envs
        sys.modules["mani_skill.envs.sapien_env"] = sapien_env
        sys.modules["mani_skill.sensors"] = sensors
        sys.modules["mani_skill.sensors.camera"] = camera
        sys.modules["mani_skill.utils"] = utils
        sys.modules["mani_skill.utils.sapien_utils"] = sapien_utils
        sys.modules["mani_skill.utils.structs"] = structs
        sys.modules["mani_skill.utils.structs.types"] = structs_types


def _ensure_gymnasium_stub() -> None:
    try:
        import gymnasium  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        gymnasium = types.ModuleType("gymnasium")

        def make(*args, **kwargs):
            return None

        gymnasium.make = make
        sys.modules["gymnasium"] = gymnasium


def _ensure_torch_stub() -> None:
    try:
        import torch  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        torch = types.ModuleType("torch")
        torch_tensor = types.ModuleType("torch._tensor")

        class Tensor:
            def __init__(self, *args, **kwargs):
                self.shape = (0,)
                self.device = "cpu"

            def item(self):
                return 0

        def _tensor(*args, **kwargs):
            return Tensor()

        torch.Tensor = Tensor
        torch_tensor.Tensor = Tensor
        torch.tensor = _tensor
        torch.ones = _tensor
        torch.minimum = lambda a, b: a
        torch.zeros_like = _tensor
        torch.int32 = "int32"

        sys.modules["torch"] = torch
        sys.modules["torch._tensor"] = torch_tensor


_ensure_sapien_stub()
_ensure_mani_skill_stub()
_ensure_gymnasium_stub()
_ensure_torch_stub()
