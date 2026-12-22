# ReefVision Edge 1.1.8 · Research Preview · Windows x64

Run local inference on camera feeds or prerecorded video. Record what was captured, which predictions were published and how the observations were timed.

Developed and maintained by **Rafael Del Valle**. Original application code is licensed under **AGPL-3.0-only**. Third-party terms and attribution remain in force.

For Windows 11 x64, get [ReefVision-Edge-1.1.8-preview.1-Setup-x64.exe](https://github.com/Rafael-Del-Valle/ReefVision-Edge/releases/download/v1.1.8-preview.1/ReefVision-Edge-1.1.8-preview.1-Setup-x64.exe) and [follow the installation guide](INSTALL.md). Setup installs CPU support first. Optional CUDA uses the same application. This repository contains the corresponding application source and build controls.

## What you can do

- Register trusted deployment archives or compatible ONNX models with their class definitions.
- Inspect camera inputs, preview overlays and compare raw video against recorded predictions.
- Review timing, recording segments, SQLite observations and Excel exports after a session closes.

## Getting started

See [Quick start](QUICK-START.md), [release notes](RELEASE-NOTES.md), [building](BUILD.md) and [known limitations](KNOWN-LIMITATIONS.md). The earlier 24-hour result belongs to the controlled portable CPU configuration. This installer received short CPU and GPU recording checks. Validate site hardware and timing before unattended use.

## Interpretation

A short MSI CUDA run recorded 38 raw inputs. The inference queue dropped the first three before publication. All 35 published results matched the database and workbook. Preview overlays can lag. Allow a warm-up interval and inspect timing and dropped-frame diagnostics before interpreting a short sample. A missing prediction cannot be counted as zero organisms. A controlled endurance result does not establish field accuracy, uninterrupted GPU inference or support for every camera.

[Known limitations](KNOWN-LIMITATIONS.md) · [Release notes](RELEASE-NOTES.md) · [Build instructions](BUILD.md)

## Citation and reuse

Cite **Rafael Del Valle, ReefVision Edge 1.1.8 (computer software)**. Include the release URL, runtime, model identity, parameters and any workflow-specific references in your methods. See [CITATION.cff](CITATION.cff).

The original software is available under [AGPL-3.0-only](LICENSE). For third-party licenses, source packages and exceptions, see [Third-party notices](THIRD-PARTY-NOTICES.md).

## Reporting problems

Use the repository’s Issues tab for reproducible software defects. Include version, Windows build, runtime, minimal synthetic steps, expected result and actual result. Keep original data, locations, unpublished results, model files, credentials and logs private. See [Support](SUPPORT.md), [Security](SECURITY.md) and [Contributing](CONTRIBUTING.md).

## Related software

[ReefVision](https://github.com/Rafael-Del-Valle/ReefVision) · [ReefVision Synthesis](https://github.com/Rafael-Del-Valle/ReefVision-Synthesis) (proposed repository)
