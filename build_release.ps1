param(
    [switch]$RefreshManifest
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$evaluated = Get-Content -LiteralPath (Join-Path $root 'testing/evaluated_manifest.json') -Raw | ConvertFrom-Json
$manifestPath = Join-Path $root 'manifest.json'
$added = @(
    'LICENSE',
    'NOTICE',
    'BENCHMARK.md',
    'benchmark_mphdc_inference.py',
    'build_release.ps1',
    'testing/evaluated_manifest.json'
)

function Get-ReleasePath([string]$relative) {
    if ($relative -match '(^|/|\\)\.\.($|/|\\)' -or [IO.Path]::IsPathRooted($relative)) {
        throw "Unsafe manifest path: $relative"
    }
    $path = [IO.Path]::GetFullPath((Join-Path $root ($relative -replace '/', [IO.Path]::DirectorySeparatorChar)))
    if (-not $path.StartsWith($root + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path escapes release: $relative"
    }
    return $path
}

if ($RefreshManifest) {
    $names = @($evaluated.files.PSObject.Properties.Name | Where-Object { $_ -notlike 'native/msvc_redist/*' }) + $added
    $files = [ordered]@{}
    $total = [long]0
    foreach ($relative in ($names | Sort-Object -Unique)) {
        $path = Get-ReleasePath $relative
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing release file: $relative" }
        $size = (Get-Item -LiteralPath $path).Length
        $files[$relative] = [ordered]@{
            bytes = $size
            sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        $total += $size
    }
    $data = [ordered]@{ format = 'mphdc-inference-manifest-v1'; files = $files; total_bytes = $total }
    $json = ConvertTo-Json -InputObject $data -Depth 10
    [IO.File]::WriteAllText($manifestPath, $json + "`n", [Text.UTF8Encoding]::new($false))
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.format -ne 'mphdc-inference-manifest-v1') { throw 'Unexpected manifest format' }
$total = [long]0
foreach ($entry in $manifest.files.PSObject.Properties) {
    $path = Get-ReleasePath $entry.Name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $($entry.Name)" }
    $file = Get-Item -LiteralPath $path
    $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($file.Length -ne $entry.Value.bytes -or $hash -ne $entry.Value.sha256) {
        throw "Integrity failure: $($entry.Name)"
    }
    $total += $file.Length
}
if ($total -ne $manifest.total_bytes) { throw 'Manifest byte total is wrong' }

$release = Get-Content -LiteralPath (Join-Path $root 'release.json') -Raw | ConvertFrom-Json
foreach ($property in $release.critical_sha256.PSObject.Properties) {
    if ($manifest.files.($property.Name).sha256 -ne $property.Value) {
        throw "Critical model hash changed: $($property.Name)"
    }
    if ($evaluated.files.($property.Name).sha256 -ne $property.Value) {
        throw "Model differs from evaluated distribution: $($property.Name)"
    }
}

$dist = Join-Path $root 'dist'
New-Item -ItemType Directory -Path $dist -Force | Out-Null
$zipPath = Join-Path $dist 'MP-HDC_V20_windows_x64.zip'
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath }
Add-Type -AssemblyName System.IO.Compression
$stream = [IO.File]::Open($zipPath, [IO.FileMode]::CreateNew)
try {
    $zip = [IO.Compression.ZipArchive]::new($stream, [IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        foreach ($relative in @('manifest.json') + @($manifest.files.PSObject.Properties.Name)) {
            $source = Get-ReleasePath $relative
            $item = $zip.CreateEntry($relative, [IO.Compression.CompressionLevel]::Optimal)
            $input = [IO.File]::OpenRead($source)
            try {
                $output = $item.Open()
                try { $input.CopyTo($output) } finally { $output.Dispose() }
            } finally { $input.Dispose() }
        }
    } finally { $zip.Dispose() }
} finally { $stream.Dispose() }

$checksum = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$readStream = [IO.File]::OpenRead($zipPath)
try {
    $checkZip = [IO.Compression.ZipArchive]::new($readStream, [IO.Compression.ZipArchiveMode]::Read, $false)
    try {
        $expected = @('manifest.json') + @($manifest.files.PSObject.Properties.Name)
        $actual = @($checkZip.Entries | ForEach-Object FullName)
        if (@(Compare-Object $expected $actual).Count -ne 0) { throw 'ZIP contents differ from manifest' }
        foreach ($entry in $checkZip.Entries) {
            $input = $entry.Open()
            try {
                $hasher = [Security.Cryptography.SHA256]::Create()
                try { $hash = [Convert]::ToHexString($hasher.ComputeHash($input)).ToLowerInvariant() }
                finally { $hasher.Dispose() }
            } finally { $input.Dispose() }
            $source = Get-ReleasePath $entry.FullName
            if ($hash -ne (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()) {
                throw "ZIP entry corrupted: $($entry.FullName)"
            }
        }
    } finally { $checkZip.Dispose() }
} finally { $readStream.Dispose() }
$checksumPath = Join-Path $dist 'SHA256SUMS.txt'
[IO.File]::WriteAllText($checksumPath, "$checksum  MP-HDC_V20_windows_x64.zip`n", [Text.UTF8Encoding]::new($false))
Write-Output "Verified $(@($manifest.files.PSObject.Properties).Count) files ($total bytes)"
Write-Output "Created $zipPath"
Write-Output "SHA-256 $checksum"
