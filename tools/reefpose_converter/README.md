# ReefPose-S converter 1.0.0 for ReefVision Edge 0.2.0

Rafael Del Valle develops and maintains ReefVision Edge. Its original software is licensed under AGPL-3.0-only. Third-party software, models and assets retain their own terms.

Use this optional command-line tool to convert a trusted, full-frame, single-instance ReefPose-S v1 checkpoint to the Edge pose ONNX contract. Run it separately from the station. The conversion is local and performs no model downloads.

## Supported input

The tested native writer is ReefVision 2.0.0 commit `11e4f8ef1b149894c4e0fc656e3f367e142bc734`. Input must be its weights-only `reefpose-checkpoint-0001` PyTorch ZIP (.pt or .pth), architecture `reefpose-s`, architecture version `1`, and `reefpose-anatomy-0002`. Both anatomy hashes, the ordered slots and all model tensors must match. Repeated landmark names retain their stable landmark ID in the Edge display name. A nonempty `training_config.class_label` is required and supplies the workbook class name.

The input must be RGB, FP32, stride 4, dimensions divisible by 32 from 32 to 1024, base channels 4–64 and FPN channels 4–256. The converter allows up to 256 landmarks, 512 skeleton edges, 4,194,304 heatmap elements and 256 MiB of stored checkpoint data. Use single-frame, full-view inference with no ROI, tiling or crop. Temporal ReefPose, other architectures, multi-instance, training-data ZIPs and differently sized sources need separate adapters.

**Confirm the source size before monitoring.** The negotiated camera or video size must exactly equal the checkpoint input width and height, including orientation. Native ReefPose uses black padding. Edge scales other source shapes and pads them with gray. The ONNX model receives the postprocessed tensor and cannot detect an incorrectly sized original frame. Set the camera dimensions in Projects, run a raw native-resolution probe, confirm capture width and height in Monitor, then start recording. Recheck after reconnecting, changing lenses or camera modes, or replacing source media. A resized browser screenshot is unsuitable as a probe.

## Install and convert

1. Verify the distributed ZIP using its adjacent SHA-256, extract it, then check `SHA256SUMS` inside. The small archive contains converter source, license, this guide and dependency pins.
2. Prepare a separate CPython 3.12 environment. Install PyTorch 2.15.0 from the PyTorch CPU index, then install the remaining pinned dependencies. An offline host can install these same trusted wheels from local media. The station's packaged runtime and GPU dependencies stay independent.

   ```powershell
   py -3.12 -m venv .venv-reefpose
   .venv-reefpose/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
   .venv-reefpose/Scripts/python -m pip install -r requirements.txt
   ```

3. Obtain the checkpoint SHA-256 from a trusted source. Replace the paths, expected hash and dimensions in this example. Provide a native-resolution source frame or short finite video clip. The tool decodes the entire probe and refuses unsupported geometry.

   ```powershell
   .venv-reefpose/Scripts/python convert.py convert --trust-checkpoint --sha256 <trusted-64-digit-sha256> --checkpoint native.pt --source-width 256 --source-height 256 --source-probe raw-camera-frame.png --output converted-reefpose
   ```

4. If desired, set `--keypoint-confidence` to a probability between 0 and 1. It defaults to zero. Visibility also requires native visibility probability of at least 0.5. Exported visible point confidence is the product of native heatmap and visibility confidence. Absent points are represented by (0,0,0). Each qualifying object has one derived box and the average native landmark confidence. Edge's per-project object confidence remains independently adjustable.
5. In Edge **Models**, upload `model.onnx` together with the exact contents of `metadata.json`. Assign the model to the correct full-frame camera in a named project, select CPU or a supported provider and select the desired recording settings. The selected default camera confidence affects counting, so review it against known frames. Keep the original `provenance.json`, its full anatomy schema and `SHA256SUMS` with the project. The provenance links the original trusted checkpoint, source probe, graph, metadata, converter and runtime versions.
6. To recheck a new source sample, run `python convert.py verify-source --provenance converted-reefpose/provenance.json --source-probe next-camera-clip.avi`. Use a fresh, absent directory for new conversion output.

Three native/ORT probe comparisons run before publication. The converter checks output tensors, finite values and numerical agreement on a real probe, a black image and seeded noise. Preserve model-specific validation results for the actual camera and biological task.

## Source and license

The vendored native architecture, anatomy schema and exception definitions in `native/` come from the above ReefVision commit's `apps/api/reefvision/ml/reefpose` package, with local exception imports for standalone use. ReefVision and the adapter are licensed under AGPL-3.0-only; see LICENSE. No third-party checkpoint accompanies this archive.
