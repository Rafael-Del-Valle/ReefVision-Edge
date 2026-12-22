# Install ReefVision Edge 1.1.8 on Windows 11 x64

**Rafael Del Valle** · Research Preview · AGPL-3.0-only for original application code

## Start on CPU

1. Back up your projects. Use a regular Windows account on a supported x64 PC. Allow at least **5 GiB** free for CPU or **12 GiB** for CUDA, plus space for projects and temporary files. Choose a new local folder, at most 80 characters. Keep data outside it. The default is `%LOCALAPPDATA%\Programs\ReefVision-Edge-RP1`.
2. Use Windows Update for the OS, .NET Framework 4.8.x, UCRT and system curl. If missing, install the [latest supported Visual C++ v14 x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and [WebView2 Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/) directly from Microsoft. Restart if requested. Setup checks presence and then tests runtime functions. It cannot certify every installed component version.
3. Get `ReefVision-Edge-1.1.8-preview.1-Setup-x64.exe` and `SHA256SUMS.txt` from the same [v1.1.8-preview.1 release](https://github.com/Rafael-Del-Valle/ReefVision-Edge/releases/tag/v1.1.8-preview.1). This preview is unsigned. Check the SHA-256 below and use a trusted source. Stop on a mismatch or a policy block. Never disable Windows protections.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath '.\ReefVision-Edge-1.1.8-preview.1-Setup-x64.exe'
```

Expected SHA-256 is `0696a5e630fbb247b0c92e41de3a802f39dc0838043333e21d5a228ebbbd2640`.

4. Open the EXE, select **Prerequisites**, review the linked vendor agreements and notices, then close that dialog. If you agree, leave **Include CUDA acceleration** unchecked and click **Download and install**. User-requested downloads come directly from Python.org, PyPI and PyTorch via HTTPS. Setup verifies the pinned archives before use. Budget about 382 MB for CPU. Leave the installer running during download, extraction, functional checks and file indexing.
5. Open **ReefVision Edge Research Preview** from Start and choose **Start on CPU**. The app uses private CPython 3.12.10 and ONNX Runtime 1.32.0 on CPU or GPU, OpenCV headless 4.14.0.94 and an isolated converter with OpenCV 5.0.0.93. No developer tools, system Python or source build are required. Use a trusted local model and a prerecorded input first. Select the intended provider in the station, start and stop a short session, then reopen the database, video and exported workbook. Check timestamps, class order and missing values. On close, choose **No** when asked whether to keep the station running in the background if you need a complete shutdown.

## Optional CUDA on the same installation

Use a compatible NVIDIA GPU and install the current supported [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) directly. The tested GPU was an RTX 3090 with driver 617.42. The runtime uses CUDA 13.4 runtime and cuDNN 9.28.1. The installer checks the driver and device and performs an execution probe. Hardware presence alone does not guarantee compatibility.

Select **Include CUDA acceleration** during initial setup or choose **Install CUDA** in the Start menu manager after closing the app. This requests up to 1330 MB more from the package publishers. Review the vendor terms first. No separate application, system CUDA Toolkit or silent driver installation is needed. Use **Start with CUDA** for a GPU-capable session. If the launch probe fails, the manager reports the problem and selects CPU. A failure during a running job may require manually restarting on CPU. Keep the CPU environment installed.

## Optional private download folder

The Prerequisites ZIP contains a PowerShell helper, licenses or terms and hash manifests. It contains no runtime payload. For a private installation on a machine with restricted connectivity, extract that ZIP, read `terms.txt`, and run the following in PowerShell 7 from the extracted directory. Place the verified setup EXE alongside the script. Adjust drive letters as needed. Use a new protected folder, keep the files private and observe the vendors’ terms.

```powershell
.\Get-Prerequisites.ps1 -Media D:\RVMedia -AcceptVendorTerms
$p = Start-Process -FilePath '.\ReefVision-Edge-1.1.8-preview.1-Setup-x64.exe' -ArgumentList '--quiet --install --accept --media D:\RVMedia' -Wait -PassThru
$p.ExitCode
```

For GPU media append `-IncludeCuda` to the first command and include `--cuda` inside the argument string. Install Microsoft prerequisites and the optional driver separately before using cached media. Exit code 0 indicates success, 1 an error and 2 a CPU installation with a GPU warning. Do not upload or mirror this download folder or the installed environment.

## Troubleshooting and removal

From the application folder run `Start-Process .\Manage.exe -ArgumentList '--quiet --check' -Wait -PassThru` and inspect ExitCode. Add `--cuda` to the argument string to check the optional environment. Check `%TEMP%\ReefVision-Edge-preview-*.log` locally. Logs may contain private paths. If a download is unavailable or a digest changes, stop and obtain a reviewed release. Do not substitute another wheel. Avoid manually installing packages in these environments.

Close the application and background services. Use Settings → Apps → Installed apps → **ReefVision Edge Research Preview** → Uninstall. Removal checks the managed file index and preserves unmanaged or modified files. Keep project backups. See [rollback guidance](https://github.com/Rafael-Del-Valle/ReefVision-Edge/blob/v1.1.8-preview.1/ROLLBACK.md).

The earlier 24-hour result belongs to the controlled portable CPU configuration. This installer received short CPU and GPU recording checks. Validate site hardware and timing before unattended use. Use the companion Notices and Corresponding-Source archives with this release. Previously built MSI, offline runtime bundles and CUDA installers are outside this installation path.
