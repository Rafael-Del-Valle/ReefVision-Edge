#requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Revision,
    [Parameter(Mandatory)][ValidateSet('Test','Package')][string]$Phase
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-StrictMode -Version Latest
if (-not $IsWindows -or -not [Environment]::Is64BitProcess) { throw 'Use a disposable Windows x64 worker.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repo
if (-not $env:RV_QUALIFICATION_ROOT) { throw 'Set the offline input directory on the private runner.' }
$inputs = (Resolve-Path -LiteralPath $env:RV_QUALIFICATION_ROOT).Path
if ($inputs.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase) -or $inputs -eq $repo) { throw 'Use external inputs.' }
$qa = Join-Path $inputs 'qa/Scripts/python.exe'
$gate = Join-Path $PSScriptRoot 'gate.py'
$baseline = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'baseline.json') -Raw | ConvertFrom-Json
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:PIP_NO_INDEX = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:CARGO_NET_OFFLINE = 'true'
$env:npm_config_offline = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:ULTRALYTICS_OFFLINE = 'true'
$env:PYTHONPATH = ''
if ($env:GITHUB_SHA -and $env:GITHUB_SHA -cne $Revision) { throw 'Runner and reviewed revisions differ.' }
if ($env:PYTHONOPTIMIZE) { throw 'Python assertions must stay enabled.' }
$stamp = if ($env:GITHUB_RUN_ID) { "$($env:GITHUB_RUN_ID)-$($env:GITHUB_RUN_ATTEMPT)" } else { 'local-' + $Revision.Substring(0,12) }
$job = Join-Path $inputs "runs/$stamp"
$received = Join-Path $job 'test-commit.txt'
$web = 'web'
$manifest = 'packaging/windows/launcher/Cargo.toml'
& $qa -I -B $gate source $Revision
if ($Phase -eq 'Test') {
    if (Test-Path -LiteralPath $job) { throw 'Use a new private run directory.' }
    New-Item -ItemType Directory -Path $job | Out-Null
    & $qa -I -B (Join-Path $PSScriptRoot 'advisory_gate.py') (Join-Path $inputs 'review.json') $Revision $env:RV_REVIEW_SHA256
    & $qa -I -B -m ruff check --no-cache --select E9,F63,F7,F82 ci/qualification src
    & gitleaks.exe git --redact=100 --no-banner --log-level error .
    & cargo.exe tree --locked --offline --target x86_64-pc-windows-msvc --edges normal,build --manifest-path $manifest | Out-Null
    & npm.cmd --prefix $web ci --offline --no-audit --no-fund
    & npm.cmd --prefix $web test
    & npm.cmd --prefix $web run build
    $env:TEMP = $job
    $env:TMP = $job
    $env:PYTHONPATH = Join-Path $repo 'src'
    $env:YOLO_CONFIG_DIR = Join-Path $job 'yolo'
    & $qa -B -m pytest -p no:cacheprovider -q --basetemp (Join-Path $job 't') tests/test_config_auth.py tests/test_model_imports.py tests/test_model_registry.py
    & $qa -I -B $gate source $Revision
    & $qa -I -B (Join-Path $PSScriptRoot 'advisory_gate.py') (Join-Path $inputs 'review.json') $Revision $env:RV_REVIEW_SHA256
    Set-Content -LiteralPath $received -Value $Revision -Encoding ascii
    return
}
& $qa -I -B (Join-Path $PSScriptRoot 'advisory_gate.py') (Join-Path $inputs 'review.json') $Revision $env:RV_REVIEW_SHA256
if ((Get-Content -LiteralPath $received -Raw).Trim() -cne $Revision) { throw 'Missing matching test receipt.' }
$dest = Join-Path $job 'manufacture'
if (Test-Path -LiteralPath $dest) { throw 'Refusing to reuse manufacturer output.' }
$wix = Join-Path $env:LOCALAPPDATA 'tauri/WixTools314'
foreach ($tool in 'candle.exe','light.exe','heat.exe') {
    if (-not (Test-Path -LiteralPath (Join-Path $wix $tool) -PathType Leaf)) { throw "Missing WiX tool $tool" }
}
$cpu = Join-Path $inputs 'cpu/Scripts/python.exe'
$cuda = Join-Path $inputs 'cuda/Scripts/python.exe'
$cache = Join-Path $inputs 'cache'
$previous = Join-Path $inputs 'previous'
$converter = Join-Path $inputs 'converter-build'
$webview = Join-Path $cache 'v01-components/Binary/MicrosoftEdgeWebView2RuntimeInstaller.exe'
if ((Get-FileHash -LiteralPath $webview -Algorithm SHA256).Hash -ine $baseline.webview_sha256) { throw 'WebView2 digest mismatch.' }
& $cpu -I -B $gate environment cpu
& $cuda -I -B $gate environment cuda
& git cat-file -e ($baseline.converter_commit + '^{commit}')
& $qa -B scripts/build_private_windows_candidate.py $Revision --cache $cache --previous $previous --converter-build $converter --output $dest --build-python $cuda --cpu-python $cpu
$media = Join-Path $dest ('candidate-' + $Revision.Substring(0,12))
& $qa -I -B $gate media $Revision --folder $media
& $qa -I -B $gate source $Revision
Write-Output 'Private media checked. Signing, installation acceptance and all release decisions remain separate.'
