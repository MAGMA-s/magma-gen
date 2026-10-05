# MAGMA-GEN

Generate robotic interaction data through simulation with MAGMA. MAGMA-GEN
coordinates an HTTP agent, task scenarios, and a motion planner, saves generation
graphs, and provides an optional web viewer for live and saved runs.

**Version 2.0.0b2 is the second beta of v2.** APIs, configuration, and output formats
may change before the stable release. End-to-end validation is still in progress.

[Official documentation](https://magma-rob.github.io/docs/intro) ·
[Report an issue](https://github.com/MAGMA-rob/magma-gen/issues)

## Installation

Python 3.12 is required. Simulation installation has been checked on Linux x86_64.
GPU rendering also requires compatible system drivers.

Install the beta with the web viewer:

```bash
python -m pip install "magma_gen[gui]==2.0.0b2"
```

For generation without the viewer dependencies:

```bash
python -m pip install "magma_gen==2.0.0b2"
```

Both install `magma_core[simulation]>=2.0.0b3,<3.0.0` and
`magma_scenarios>=2.0.0,<3.0.0`, along with their Python dependencies. The viewer
is included in the package; users do not need Node.js to run it.

The version is pinned explicitly because this is a prerelease. To request the
latest available version, including prereleases, use
`python -m pip install --upgrade --pre "magma_gen[gui]"`.

## Usage

Start a compatible agent and motion planner separately, then configure their
addresses and any required language-model backends. Installing MAGMA-GEN does
not start these services or install model weights.

```bash
magma-gen run --help
magma-gen batch --help
magma-gen export --help
```

To browse live or saved generations:

```bash
magma-gen viewer --output-dir ./output
```

Open `http://127.0.0.1:8900`. Dataset export requires the selected agent's export
plugin to be installed in the same Python environment as MAGMA-GEN.

### Correct an active generation

Start the viewer **before** launching the run. With `coaching.enabled: true` and
an agent announcing correction reinjection support (`full-history-agent`, except
Llama), switch **Viewer → Coach**. The active run is selected and the run picker is locked. Only one browser tab can hold Coach mode.

Select an agent decision containing tool calls once its execution has returned,
even if the stage is still ongoing, and choose **Créer une alternative** at the
top of the panel. Enter
either a nonempty `say` or one or more tool calls (robot, tool name, JSON object
arguments), plus the diagnostic reason and expected decision. The runner derives
the decision index and reconstructs the trajectory from its own graph. Invalid
responses and internal execution nodes cannot be corrected.

Corrections are classified as `failure:diagnosis`. They enter the ordinary
reinjection path immediately, without a coach LLM call. They preserve the input
memory, attributes and skill snapshot and retain the original branch. Redundant
LLM requests still waiting to start can be pruned; running requests and completed
corrections are preserved. Accepted interventions retain their command ID,
source node and diagnosis in `coaching_source` in the exported graph.

Coach mode keeps the run alive and suspends the inactivity watchdog. Presence is
renewed every two seconds and expires after twenty seconds without renewal.
Returning to Viewer restores ordinary termination. Accepted corrections continue
even after presence expires; fatal manager errors still stop the run. A finished
run cannot be reopened, and existing stage quotas may stop an alternative before
the final stage.

Successful corrected branches use the existing few-shot cache. Set
`coaching.examples.register_successful: true` to enable registration and
`use_for_automatic: true` to reuse examples. There is no forced save: failures are
not saved, the five-case group limit remains, and schemas stay unchanged
(`coaching_examples` v6, `suboptimal_examples` v1, saved graphs v2.0).

See the [official documentation](https://magma-rob.github.io/docs/intro) for
configuration, generation examples, agent setup, and custom scenario packages.

## Install from source

Install this release from GitHub, with the viewer:

```bash
python -m pip install "magma_gen[gui] @ git+https://github.com/MAGMA-rob/magma-gen.git@v2.0.0b2"
```

This uses the tagged source and resolves its dependencies from PyPI. For local
Python development, clone the repository and run `python -m pip install -e ".[gui]"`.

## License

[BSD 2-Clause](https://github.com/MAGMA-rob/magma-gen/blob/main/LICENSE).
