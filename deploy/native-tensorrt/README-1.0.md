# Native TensorRT adapter for ReefVision Edge 1.0.0 Field Research Edition

Rafael Del Valle develops and maintains ReefVision Edge. Its original software is licensed under AGPL-3.0-only. Third-party software, models and assets retain their own terms.

Use this optional Windows x64 adapter with a compatible NVIDIA GPU, a trusted local TensorRT engine and matching model metadata. The companion includes the registration tool and the release's exact Edge wheel. The engine, CPython 3.12 environment, NVIDIA libraries and supplementary wheels are supplied separately.

1. Verify the release archive digest and the member hashes in `SHA256SUMS`. Install the release wheel and locked dependencies into a separate environment using the **Prepare the optional runtime** section of [the technical guide](native-tensorrt.md).
2. Stop the station. Select the actual station data directory. The standard installation preserves `%LOCALAPPDATA%\ReefVision-Edge-0.2` so existing deployments retain their records. A portable station may use another location.
3. Register the producer's trusted plan with the supplied script. Enter its expected SHA-256, accompanying Edge metadata and an appropriate VRAM budget. Use **Register the approved engine** in the technical guide for the full command and DLL directories.
4. Start the 1.0 desktop with the matching TensorRT DLL directory inherited by the launcher. For the standard installation use `%LOCALAPPDATA%\Programs\ReefVision-Edge\ReefVision-Edge.exe`. Select the correct model and TensorRT compute option for the camera in Projects. Verify the active provider, observed classes and saved output on a known input.

Keep the engine provenance with the local station backup. The measured release target was an RTX 3090 workstation. Each different GPU, engine, driver and runtime combination requires its own execution check.
