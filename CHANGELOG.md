# Changelog

All notable changes to MAGMA Gen are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-10-06

First stable release, including the changes since `v2.0.0b2`.

### Added

- Live Viewer/Coach mode with single-tab ownership, runner confirmation,
  two-second presence renewal and a twenty-second keep-alive lease.
- Human corrections submitted from a completed tool decision, with a required
  diagnosis and an alternative rendered through the existing HTTP agent, skills,
  simulation and validation pipeline. Input state and the original branch are
  preserved; corrections do not call the coaching LLM.
- Idempotent command acknowledgements, authoritative node validation and human
  provenance in live and saved graphs. Corrections remain accepted work after
  the browser leaves Coach mode.
- Coach tool forms with robot/tool selection, JSON arguments and stable pending,
  failure and alternative feedback; Gemini agent details in the viewer.
- Self-contained tests for graph branches and queues, malformed agent responses,
  initialization failures, reinjection, pruning, counters, few-shot success,
  viewer controls and delegated dataset export, without model or service startup.
- Stable PyPI metadata, a changelog and tests in source distributions, and
  publication checks against the installed wheel.

### Changed

- Inference and coaching share Core's HTTP protocol `2.0`; the separate coaching
  session version is removed. Server metadata errors identify the address,
  agent and incompatible fields and explain the required coordinated restart.
- The bundled viewer no longer has a separate protocol version.
- Graph saves and new few-shot/suboptimal caches use the installed Gen package
  version. Readers accept same-major producers no newer than themselves.
  Existing few-shot v6 and suboptimal v1 caches remain readable without rewriting.
- Automatic coaching uses configurable per-stage pending and unproven limits,
  both defaulting to five. Manual interventions are exempt. Only redundant
  queued LLM requests are pruned; running work and completed answers are retained.
- Dataset rendering remains delegated to agent exporters. Technical manifests
  use package and agent identity/version, options, signatures and file hashes,
  with no global export format version. Older manifests are regenerated.
- Require `magma_core[simulation]>=2.0.1,<3.0.0` for the unified contract.

### Fixed

- Reject duplicate graph node identifiers before modifying execution counters.
- Validate graph topology before recursive scoring or writing situation files.
- Clear pending update batches when resetting the graph, and define empty stage
  scores without division by zero.
- Reject empty or zero-target generated requests instead of looping indefinitely;
  zero-target stages remain allowed within requests with a positive total.
- Stop already-created managers and close workers and remote coaching sessions
  if runner initialization fails, preserving the original error.
- Test imports use installed dependencies instead of sibling workspace sources;
  agent and off-policy implementation imports are replaced by deterministic fakes.

### Removed

- The historical human coaching provider, its forced-cache-save path and unused
  imports/debug remnants. Coaching sessions remain exclusively LLM-based;
  manual viewer corrections use the ordinary reinjection path.
- The unimplemented curriculum runner. `--scenarios`/`-s` now fails before startup;
  use `--preset` or `--definition`.
- Legacy graph saves containing `schema_version`: they are explicitly refused,
  and the viewer lists them as unsupported. No automatic conversion is provided.

## [2.0.0b2] - 2026-09-17

### Added

- Added `--agent-timeout`, backed by MAGMA Core's shared top-level agent timeout
  setting for both agent discovery and inference requests.

### Changed

- Restored format coaching for agent responses that contain both a user-facing
  message and tool calls instead of failing during protocol validation.

## [2.0.0b1]

### Added

- Published the first v2 beta.

[Unreleased]: https://github.com/MAGMA-rob/magma-gen/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/MAGMA-rob/magma-gen/compare/v2.0.0b2...v2.0.0
[2.0.0b2]: https://github.com/MAGMA-rob/magma-gen/compare/v2.0.0b1...v2.0.0b2
[2.0.0b1]: https://github.com/MAGMA-rob/magma-gen/releases/tag/v2.0.0b1
