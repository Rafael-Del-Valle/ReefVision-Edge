# ReefVision Edge 1.1.8 · Build the Windows preview

The matching application source is `ReefVision-Edge-1.1.8-preview.1-Windows-Source.zip`. Retain the companion Corresponding-Source archive, license, notices, original source attribution and release instructions. For ordinary installations use [INSTALL.md](INSTALL.md).

## Build environment

Use a short, writable local path without spaces for source, output and build account. Start PowerShell 7 in a clean source copy on Windows 11 x64 with the x64 MSVC and Windows SDK build environment available. The reference tools were Visual Studio 2022 Build Tools, Rust and Cargo 1.99.1 on x86_64-pc-windows-msvc, Node 24.11.1, npm 11.6.2, CPython 3.12.10 and the .NET Framework 4.x 64-bit C# compiler supplied on Windows. Use a new output directory outside the source. The build downloads locked crates and npm dependencies. Review third-party terms before acquiring them.

```powershell
.\setup\Build-Preview.ps1 -Output D:\RVBuild\1
```

The script installs web dependencies with `npm ci`, builds the UI, invokes Cargo in release mode with the locked dependencies, and calls `setup/build.py`. That script generates the C# constants, compiles the installer with the application payload and uses the product icon. The desktop uses dynamic CRT settings and path remapping. The qualification build used a prefilled Cargo cache with `--frozen` instead of `--locked`. Input paths, compiler timestamps, IDs and host environment can affect PE bytes. No bit-identical compiler rebuild is claimed.

The executable under `output` is the delivery file. Keep intermediate directories, package caches, generated C#, symbols and the intermediate preview.zip private. A rebuilt executable needs its own checksums and installation tests. Review `setup/Setup.cs`, `setup/runtime.py`, `setup/probe.py`, the JSON pins and `setup/terms.txt` before changing runtime acquisition. Do not bundle vendor files into the installer.

## Source access

The matching release includes this tree, exact source links and hashes for locked build dependencies and the five MPL Cargo archives. The installer acquires separately licensed runtimes only on request. Its prerequisite manifests give the versioned wheel names, origins and SHA-256 values. No paid download or signing key is required to modify and build the application. For modified network services follow AGPL section 13. See [LICENSE](LICENSE).
