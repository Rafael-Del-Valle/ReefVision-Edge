[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
$src=(Get-Item -LiteralPath $PSScriptRoot).Parent.FullName
$base=[IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $base) { throw 'Choose an unused build folder outside this source tree.' }
if ($base.StartsWith($src+'\',[StringComparison]::OrdinalIgnoreCase)) {throw 'Build outside the source tree.'}
$null=New-Item -ItemType Directory -Path "$base\tmp"
Set-Location -LiteralPath $src
$env:TMP=$env:TEMP="$base\tmp"
$env:CARGO_HOME="$base\cargo"
$env:CARGO_TARGET_DIR="$base\target"
$env:CARGO_INCREMENTAL='0'
$env:CARGO_BUILD_JOBS='4'
$env:RUSTFLAGS="--remap-path-prefix=$src=/src --remap-path-prefix=$($src.Replace('\','/'))=/src --remap-path-prefix=$env:CARGO_HOME=/cargo --remap-path-prefix=$($env:CARGO_HOME.Replace('\','/'))=/cargo --remap-path-prefix=$env:USERPROFILE=/tools -C target-feature=-crt-static -C link-arg=/PDBALTPATH:%_PDB%"
if ($src.Contains(' ') -or $base.Contains(' ') -or $env:USERPROFILE.Contains(' ')) { throw 'Use short paths and a build account without spaces for Cargo path remapping.' }
function Invoke-CheckedCommand {
 param([string]$Program,[string[]]$Arguments)
 & $Program @Arguments
 if($LASTEXITCODE -ne 0){throw "Build failed in $Program"}
}
$name=(Get-Content -Raw -LiteralPath "$PSScriptRoot\product.txt").Trim()
$web='web'
$feature='tauri/custom-protocol'
switch($name){
 'ReefVision' {$web='apps/web'; $manifest='apps/web/src-tauri/Cargo.toml'}
 'ReefVision-Edge' {$manifest='packaging/windows/launcher/Cargo.toml'}
 'ReefVision-Synthesis' {$manifest='desktop/Cargo.toml'; $feature='custom-protocol'}
 default {throw 'Unknown product'}
}
Invoke-CheckedCommand 'npm.cmd' @('--prefix',$web,'ci','--no-audit','--no-fund')
Invoke-CheckedCommand 'npm.cmd' @('--prefix',$web,'run','build')
Invoke-CheckedCommand 'cargo.exe' @('build','--release','--locked','--manifest-path',$manifest,'--features',$feature)
if ($name -eq 'ReefVision') {
 Invoke-CheckedCommand 'cargo.exe' @('build','--release','--locked','--manifest-path','apps/windows-automation/Cargo.toml')
}
Invoke-CheckedCommand 'python.exe' @('-B',"$PSScriptRoot\build.py","$base\target\release","$base\output")
