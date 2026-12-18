[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$V161Directory,
    [Parameter(Mandatory = $true)][string]$PreviewDirectory
)

$ErrorActionPreference = 'Stop'
$old = Get-Item -LiteralPath $V161Directory
$new = Get-Item -LiteralPath $PreviewDirectory
if (!$old.PSIsContainer -or !$new.PSIsContainer -or !$old.FullName -or !$new.FullName -or
    $old.FullName -ieq $new.FullName -or
    ($old.Attributes -band [IO.FileAttributes]::ReparsePoint) -or ($new.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Specify separate local folders for the extracted 1.6.1 package and the Lean OCR preview build.'
}
$exe = Join-Path $new.FullName 'DrawingRenamer.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'The target does not contain a Lean OCR preview executable. No files copied.'
}
$product = [Diagnostics.FileVersionInfo]::GetVersionInfo($exe).ProductVersion
if (!$product -or ($product -cne '1.16.0-adaptive.2' -and !$product.StartsWith('1.16.0-adaptive.2+', [StringComparison]::Ordinal))) {
    throw 'The executable is not the expected Lean OCR preview build. No files copied.'
}

$official = Join-Path $new.FullName 'ppocr-official'
$expected = [ordered]@{
    'eslav_PP-OCRv5_rec_mobile.onnx' = '08705D6721849B1347D26187F15A5E362C431963A2A62BFFF4FEAC578C489AAB'
    'en_PP-OCRv5_rec_mobile.onnx' = 'C3461ADD59BB4323ECBA96A492AB75E06DDA42467C9E3D0C18DB5D1D21924BE8'
}
$sourceModels = Join-Path $old.FullName 'ppocr'
if ((Test-Path -LiteralPath $official) -and
    ((Get-Item -LiteralPath $official).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'The preview model directory must not be a junction or symbolic link.'
}
foreach ($name in $expected.Keys) {
    $source = Join-Path $sourceModels $name
    $target = Join-Path $official $name
    if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -cne $expected[$name]) {
        throw "Unexpected model in the extracted reference package: $name. No files copied."
    }
    if ((Test-Path -LiteralPath $target) -and
        (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -cne $expected[$name]) {
        throw "A different file already exists in the experimental folder: $name. No files copied."
    }
}
$launcherName = 'DRenamer-Lean-Preview-Start.cmd'
$launcher = Join-Path $PSScriptRoot $launcherName
$targetLauncher = Join-Path $new.FullName $launcherName
$launcherHash = (Get-FileHash -LiteralPath $launcher -Algorithm SHA256).Hash
if ((Test-Path -LiteralPath $targetLauncher) -and
    (Get-FileHash -LiteralPath $targetLauncher -Algorithm SHA256).Hash -cne $launcherHash) {
    throw 'A different launcher already exists in the experimental folder. No files copied.'
}

if (!(Test-Path -LiteralPath $official -PathType Container)) {
    New-Item -ItemType Directory -Path $official | Out-Null
}
foreach ($name in $expected.Keys) {
    $target = Join-Path $official $name
    if (!(Test-Path -LiteralPath $target)) {
        [IO.File]::Copy((Join-Path $sourceModels $name), $target, $false)
    }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -cne $expected[$name]) {
        throw "Copied model did not verify: $name. Do not start the preview."
    }
}
if (!(Test-Path -LiteralPath $targetLauncher)) {
    [IO.File]::Copy($launcher, $targetLauncher, $false)
}
$profileMarker = Join-Path $new.FullName 'DRenamer.LeanPreview'
if (!(Test-Path -LiteralPath $profileMarker)) {
    $stream = [IO.File]::Open($profileMarker, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    try { $stream.WriteByte(49) } finally { $stream.Dispose() }
}
if (!(Test-Path -LiteralPath $profileMarker -PathType Leaf)) {
    throw 'The preview profile marker could not be verified. Do not start the preview.'
}
'Lean OCR preview staged. The original executable and default models were not changed.'
