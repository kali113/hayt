# Contributing to Hayt

Thank you for contributing to Hayt. Every pull request is held to strict clean-room, reproducibility, and multi-tier testing standards.

## Clean-Room Policy

- **Never commit** title assets, executables, DLLs, shaders, binary dumps, screenshots, retail build numbers, executable hashes, third-party benchmark mod packs/tracks, or local user paths (`/Users/<name>/...`).
- Run `cargo xtask policy` before every commit. It enforces file-size caps, disallowed asset extensions, and leaked local user path checks.
- Normal open-source attribution, license notices, and links to upstream OSS projects belong in `NOTICE` and docs.

## Configuration & Bridge Discipline

- All user-facing `HAYT_*` environment variables must be registered in `crates/hayt-core/src/run_config.rs` with explicit metadata and precedence layer handling.
- Hardware-specific behavior (Apple GPU families 7–10, RAM tiers, macOS versions) must live in `HardwarePolicy` (`crates/hayt-core/src/run_config.rs`), not scattered across shell scripts or ad-hoc `getenv()` checks.
- Bridge-visible configuration fields belong in `BridgeConfig` (`crates/hayt-metal-proto/src/config.rs` and `bridge/metal/bridge-config.h`). Run `sh tools/tests/bridge-abi-parity.sh` whenever touching either file.

## 4-Tier Regression Test Pyramid

| Tier | Scope | Command |
|---|---|---|
| **Tier 1** | Asset/path policy, strict Clippy, workspace unit tests, bench unit tests, Windows cross-check | `cargo xtask policy && cargo clippy -p xtask -p hayt-core -p hayt-metal-proto -p hayt-metal-bridge -p hayt-replay -p hayt-cli -- -D warnings && cargo test --workspace --exclude hayt-gpu --locked` |
| **Tier 2** | Exhaustive 96-case `HostCaps` policy matrix + clean-room synthetic shader-lowering tests | `hayt test --tier2` |
| **Tier 3** | ARM64 Metal bridge build, ABI 42 parity, CLI config resolver, Swift launcher tests + CLT SwiftUI type-check, synthetic Metal tests | `sh tools/tests/run-host.sh` (or `hayt test --tier3`) |
| **Tier 4** | Local interleaved A/B benchmarks, visual SSIM/PSNR/tile diff, burst flicker checks | `hayt bench ab ...` (see [docs/BENCHMARKING.md](docs/BENCHMARKING.md)) |

## PR Triage Labels & Trusted Reviewer Commands

The `main` branch is protected by repository rulesets: all changes require a pull request with CODEOWNER approval, resolved review threads, and passing Linux CI (`.github/workflows/ci.yml`). Tier 3 macOS host verification (`sh tools/tests/run-host.sh`) is run locally on Apple Silicon before merge, with `.github/workflows/macos-ci.yml` kept as a manual `workflow_dispatch` fallback when hosted macOS runner capacity is available.

Trusted reviewers listed in `.github/trusted-reviewers.txt` can comment on a PR with:

- `/review-ok` — adds `reviewed-code`
- `/tested f7-8`, `/tested f9`, `/tested f10` — records verified hardware family test coverage
- `/needs-ab` — requests interleaved A/B benchmark evidence before merge
- `/ready` — marks `ready-for-maintainer`
- `/superseded` — marks the PR superseded

Pushing new commits to a PR (`synchronize`) automatically clears stale `reviewed-code`, `tested-*`, and `ready-for-maintainer` labels and adds `retest-needed`.
