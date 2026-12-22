[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][string]$Media,
 [switch]$IncludeCuda,
 [switch]$AcceptVendorTerms
)
$ErrorActionPreference='Stop'
if (!$AcceptVendorTerms) {throw 'Read terms.txt and the linked vendor agreements first. To request the downloads, specify -AcceptVendorTerms.'}
$cache=[IO.Path]::GetFullPath($Media)
if (!(Test-Path -LiteralPath $cache)) { $null=New-Item -ItemType Directory -Path $cache }
$manifests=@('cpu.json')
if(Test-Path -LiteralPath "$PSScriptRoot\converter.json") {$manifests+='converter.json'}
if($IncludeCuda) {$manifests+='cuda.json'}
foreach($file in $manifests){
 foreach($item in (Get-Content -LiteralPath "$PSScriptRoot\$file" -Raw |ConvertFrom-Json)){
  $url=[Uri]$item.url
  if($url.Scheme -ne 'https' -or $url.Host -notin @('www.python.org','files.pythonhosted.org','download.pytorch.org','download-r2.pytorch.org')) {throw 'Unexpected upstream host'}
  if([IO.Path]::GetFileName($item.file) -cne $item.file -or $item.file.Contains(':')){throw 'Invalid file name'}
  $path=Join-Path $cache $item.file
  if(!(Test-Path -LiteralPath $path)){
   Write-Output "Retrieving $($item.file)"
   $part=Join-Path $cache ([Guid]::NewGuid().ToString('N')+'.part')
   & "$env:SystemRoot\System32\curl.exe" -q --fail --location --proto '=https' --proto-redir '=https' --retry 2 --output $part $item.url
   if ($LASTEXITCODE) {throw "Download failed for $($item.file)"}
   if((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ine $item.sha256){throw "Digest mismatch for $($item.file)"}
   Move-Item -LiteralPath $part -Destination $path
  }
  if((Get-Item -LiteralPath $path).Length -ne [long]$item.size -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ine $item.sha256){throw "Invalid cached file $($item.file)"}
 }
}
Write-Output 'Media verified for your private installation. Keep all downloads out of public releases.'
