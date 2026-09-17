# Changelog

All notable changes to MAGMA Gen are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/MAGMA-rob/magma-gen/compare/v2.0.0b2...HEAD
[2.0.0b2]: https://github.com/MAGMA-rob/magma-gen/compare/v2.0.0b1...v2.0.0b2
[2.0.0b1]: https://github.com/MAGMA-rob/magma-gen/releases/tag/v2.0.0b1
