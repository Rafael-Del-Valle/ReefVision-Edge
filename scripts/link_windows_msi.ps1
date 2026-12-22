param(
    [Parameter(Mandatory)][string]$Backend,
    [Parameter(Mandatory)][string]$Converter,
    [Parameter(Mandatory)][string]$WebView2Installer,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$version = (Get-Content -Raw -LiteralPath (Join-Path $repo 'packaging/windows/launcher/tauri.conf.json') | ConvertFrom-Json).version
if ($version -notmatch '^\d+\.\d+\.\d+$') {throw 'Expected a numeric desktop version'}
$tools = Join-Path $env:LOCALAPPDATA 'tauri\WixTools314'
$target = (Resolve-Path $Output).Path
$backendRoot = (Resolve-Path $Backend).Path
$converterRoot = (Resolve-Path $Converter).Path
$prerequisite = (Resolve-Path $WebView2Installer).Path
if ((Get-FileHash $prerequisite).Hash -ne 'D3CBE8FEDB104282D745FFF106993EFEAD51AE94F5595A4E75804446A974F9C3') {throw 'Offline WebView2 checksum mismatch'}
foreach ($file in @((Join-Path $backendRoot 'reefvision-edge-backend/reefvision-edge-backend.exe'),(Join-Path $converterRoot 'reefvision-edge-model-converter/reefvision-edge-model-converter.exe'),(Join-Path $converterRoot 'converter-licenses/NOTICE.json'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {throw "Missing offline payload: $file"}
}
$wixSource = Join-Path $repo 'packaging/windows/wix/main.wxs'
$launcher = Join-Path $repo 'packaging/windows/launcher/target/release/reefvision-edge-launcher.exe'
$objects = Join-Path $target 'wix'
[IO.Directory]::CreateDirectory($objects)|Out-Null
foreach($part in @('Backend','Converter')) {
    $path = if ($part -eq 'Backend') {$backendRoot} else {$converterRoot}
    & (Join-Path $tools 'heat.exe') dir $path -nologo -gg -sfrag -srd -sreg -scom -platform x64 -dr ($part+'Dir') -cg ($part+'Payload') -var ('var.'+$part+'Source') -out (Join-Path $objects ($part+'.wxs'))
    if ($LASTEXITCODE) {throw "Could not harvest $part"}
}
& (Join-Path $tools 'candle.exe') -nologo -arch x64 "-dProductVersion=$version" "-dLauncherSource=$launcher" "-dBackendSource=$backendRoot" "-dConverterSource=$converterRoot" "-dIconSource=$repo/packaging/windows/launcher/icons/icon.ico" "-dWebView2Installer=$prerequisite" -out ($objects+'\') $wixSource (Join-Path $objects 'Backend.wxs') (Join-Path $objects 'Converter.wxs')
if ($LASTEXITCODE) {throw 'WiX compilation failed'}
$msi = Join-Path $target "ReefVision-Edge-$version-windows-x64.msi"
& (Join-Path $tools 'light.exe') -nologo -spdb -sice:ICE38 -sice:ICE61 -sice:ICE64 -sice:ICE91 -out $msi (Join-Path $objects 'main.wixobj') (Join-Path $objects 'Backend.wixobj') (Join-Path $objects 'Converter.wixobj')
if ($LASTEXITCODE) {throw 'WiX linking failed'}
(Get-FileHash -Algorithm SHA256 -LiteralPath $msi).Hash.ToLower() + '  ' + [IO.Path]::GetFileName($msi) | Set-Content -Encoding ascii -LiteralPath ($msi+'.sha256')
Write-Output $msi

