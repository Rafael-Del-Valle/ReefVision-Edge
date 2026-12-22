# Third-party notices and provenance

## ReefVision theme reference

ReefVision-Edge's semantic colors and related visual conventions were derived from Rafael Del Valle's ReefVision at commit `e94dad6a3bece7b776bf45776bc5d06cfbc2c0dc`, especially:

- `apps/web/src/main.tsx`
- `apps/web/src/App.tsx`
- `apps/web/src/styles/clarity-overhaul.css`
- `apps/web/src/styles/design-system.css`
- `apps/web/src/styles/app.css`

ReefVision is licensed under the GNU Affero General Public License v3.0 only. ReefVision-Edge is distributed under the same license. Copyright and license terms remain with their respective owners. The full license is in `LICENSE`.

No remote fonts, icons, model weights, or image assets from ReefVision are bundled. The Edge wordmark, CSS layout, and synthetic test imagery are local to this repository.

## Runtime and build dependencies

Python and JavaScript dependencies retain their own licenses. Important runtime components include FastAPI, Starlette, Uvicorn, Pydantic, NumPy, OpenCV, ONNX Runtime, React, and Vite. Consult the installed package metadata and lock file for exact versions and license texts.

The previous frozen Windows CUDA runtime profile included NVIDIA CUDA 13.4 libraries (CUDA Runtime, NVRTC, nvJitLink, cuBLAS, cuFFT, and cuRAND) and NVIDIA cuDNN 9 under their respective NVIDIA license terms. Exact versions and wheel SHA-256 values are recorded in `packaging/windows/runtime-windows-cuda.lock`. These libraries accelerate ONNX Runtime inference only; the required monitor-video baseline remains the OpenCV software encoder.

## COCO polygon mask API

The review exporter implements the rasterization convention specified in the [COCO mask API](https://github.com/cocodataset/cocoapi/blob/master/common/maskApi.c). The original API carries the following notice.

Copyright (c) 2014, Piotr Dollar and Tsung-Yi Lin
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation are those
of the authors and should not be interpreted as representing official policies,
either expressed or implied, of the FreeBSD Project.
