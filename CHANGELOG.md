> This source preview contains no Windows downloads. References to packaging, test results or installers describe separate builds.

# ReefVision Edge · Release history

Developed and maintained by **Rafael Del Valle**. The original software is licensed under **AGPL-3.0-only**. Third-party components retain their own licenses and attribution.

## 1.1.8 · Research Preview candidate

This build carries forward the pause and observation-detail correction. It reconciles publication at stop and records the distinction between captured frames and published results. A separate CPU endurance run used a corrected pause schedule.

The portable CPU station completed 24 hours (86,400 seconds). All 172,780 scheduled observations were numeric, with zero missing observations and zero uncertain timestamps. Verification covered 2,610,404 decoded video frames and 10,078 clips. Offline registered installation and upgrade and shorter CPU and CUDA controls also passed. The full day applies only to that controlled portable CPU configuration.

This entry describes the current candidate. Refer to earlier releases for historical changes.

## Publication packaging

The Windows launcher now uses remapped Cargo paths. The CPU package omits the local ONNX Runtime installation URL and reconciles its package index. The recording and inference implementations are unchanged.
