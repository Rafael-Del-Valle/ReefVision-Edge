# ReefVision Edge Windows Research Preview third-party notices

Developed and maintained by Rafael Del Valle. Original software is licensed under AGPL-3.0-only. Retain the included copyright and licenses. This release contains the compiled desktop, application resources, setup and scientific code. The CPU, CUDA and converter JSON manifests where applicable describe external downloads. See terms.txt. Third-party downloads remain under their respective licenses.

The legal directory contains historical reference inventories of the qualified environments. Use the package manifests for exact new runtime versions and URLs. Paths in legal/NOTICES.csv resolve under third-party in the installed folder or setup/notices in the source. Upstream notices cover the application build and additional historical inputs. References to frozen packages and bundled dependencies describe the prior distribution. The standalone setup includes no third-party runtime cache.

- Keep the [original component acknowledgments](THIRD_PARTY_NOTICES.md) with this application. ONNX Runtime 1.32.0 provides its license under onnxruntime/LICENSE. The ONNX test files belong to their upstream packages.
- The service uses OpenCV and ONNX Runtime. The converter has separate dependencies including Ultralytics. Inspect CUDA and cuDNN license files before distributing the NVIDIA runtime. Session audit is available through the private Python environment.

The desktop uses Tauri and WebView2. Rust, JavaScript and Python dependencies, fonts, native libraries, codecs and installation prerequisites retain their own terms. Retain copyright notices, source access and modification notices for the exact components you distribute. No warranty is provided.
