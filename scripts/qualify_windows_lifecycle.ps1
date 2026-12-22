param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Commit,
    [Parameter(Mandatory)][string]$Kit,
    [Parameter(Mandatory)][string]$Run,
    [Parameter(Mandatory)][string]$Baseline,
    [string]$Previous
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Resolve-Path -LiteralPath src).Path
$limit = [DateTime]::UtcNow.AddMinutes(90)
function Wait-For([scriptblock]$Condition, [string]$Name) {
    while (-not (& $Condition)) {
        if ([DateTime]::UtcNow -ge $limit) {throw "Timed out waiting for $Name"}
        Start-Sleep -Seconds 3
    }
}
$version = '1.0.0'
$msi = Join-Path $Kit "ReefVision-Edge-$version-windows-x64.msi"
$iso = "$Run.iso"
$serial = Join-Path $Run serial.log
$receipt = "$Run.json"
$media = @()
$verify = @()
if ($Previous) {
    $pred = Get-Content -LiteralPath "$Previous/build-provenance.json" -Raw | ConvertFrom-Json
    if ($pred.version -ne '0.3.0') {throw 'Requires the qualified 0.3.0 predecessor'}
    $media = @('--previous', (Join-Path $Previous $pred.msi))
    $verify = @('--previous', $Previous)
}
Wait-For {Test-Path -LiteralPath "$msi.sha256"} 'MSI link and checksum'
$sum = (Get-Content -LiteralPath "$msi.sha256" -Raw).Trim().Split(' ')[0]
if ((Get-FileHash -LiteralPath $msi).Hash -ne $sum) {throw 'MSI hash mismatch'}
& $Python packaging/windows/qa/media.py --msi $msi --source $Commit --version $version --output $iso @media
Wait-For {Select-String -Quiet -LiteralPath $serial -Pattern '^RVQA_READY'} 'standard-user media agent'
$mouse = Start-Process -FilePath $Python -ArgumentList @('packaging/windows/qa/native_mouse.py', ('"' + $Run + '"')) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Run/native-mouse.log" -RedirectStandardError "$Run/native-mouse-error.log"
& $Python packaging/windows/qa/guest.py mount $Run --iso $iso
Wait-For {Select-String -Quiet -LiteralPath $serial -Pattern '^EDGE_RESULT '} 'guest lifecycle'
& $Python packaging/windows/qa/guest.py result $Run | Out-Null
Wait-For {Test-Path -LiteralPath "$Kit/build-provenance.json"} 'sealed build manifest'
$record = Get-Content -LiteralPath "$Kit/build-provenance.json" -Raw | ConvertFrom-Json
if ($record.source_commit -ne $Commit -or $record.version -ne $version -or $record.msi_sha256 -ne $sum) {
    throw 'Manifest differs from mounted qualification media'
}
$mouse.WaitForExit(15000) | Out-Null
& $Python scripts/verify_field_windows_guest.py $Run $Kit $iso $Baseline $receipt @verify
& $Python packaging/windows/qa/guest.py quit $Run
Write-Output "Verified $receipt"
