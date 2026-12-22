# ReefPose-S converter for ReefVision Edge 1.0.0 Field Research Edition

Rafael Del Valle develops and maintains ReefVision Edge. Its original software is licensed under AGPL-3.0-only. Third-party software, models and assets retain their own terms.

This Windows x64 companion converts a trusted single-instance ReefPose-S v1 checkpoint to the named Edge pose ONNX contract. It includes the conversion code, anatomy and network definitions, pinned Python requirements, station-source commit and file checksums.

1. Verify the archive digest and member hashes in `SHA256SUMS`. Read [the supported model contract and command reference](conversion.md).
2. Create a separate 64-bit CPython 3.12 environment. Using a local wheelhouse, install the qualified CPU PyTorch 2.15.0 wheel, the packages in `requirements.txt` and `filelock==4.3.3`.
3. Run `convert.py convert` with the producer's expected checkpoint SHA-256, explicit trust confirmation, native width/height and a representative decoded source. Preserve the resulting ONNX, metadata and conversion provenance. Use `verify-source` when checking the acquisition source.
4. Register the graph and its metadata in **Models**. Select the registered pose model and full-frame profile for a matching camera in **Projects**. Check both the landmark names and skeleton against a known frame. Use **Recordings and Data** to inspect saved observations.

Field use requires validation of the anatomical labels, image geometry, missing-landmark policy and relevant operating conditions. The release evidence used a controlled engineering jaw model.
