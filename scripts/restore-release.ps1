[CmdletBinding()]
param(
    [string]$Tag = 'full-dataset-2026-12-04',
    [string]$Repository = 'ITheMythicI/U5_Proyecto_Agente',
    [string]$Destination = (Split-Path -Parent $PSScriptRoot),
    [string]$ArchivePath,
    [string]$ChecksumPath,
    [switch]$VerifyOnly,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$archiveName = 'u5-datos-modelos-2026-12-04.zip'
$root = [System.IO.Path]::GetFullPath($Destination)
$manifestInGit = Join-Path $PSScriptRoot '..\publication\snapshot-manifest.json'

function Test-SnapshotFiles {
    param([object]$Manifest, [string]$Base)
    if ($Manifest.schema_version -ne 1) { throw 'Versión de manifiesto no compatible.' }
    $checked = 0
    foreach ($item in $Manifest.files) {
        $relative = [string]$item.path
        if ($relative -match '(^/|^[A-Za-z]:|\\|(^|/)\.\.(/|$))' -or $relative -notmatch '^(data|models)/') {
            throw "Ruta no permitida en manifiesto: $relative"
        }
        $path = [System.IO.Path]::GetFullPath((Join-Path $Base ($relative.Replace('/', [System.IO.Path]::DirectorySeparatorChar))))
        if (-not $path.StartsWith(($Base.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar), [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Ruta fuera del destino: $relative"
        }
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Falta archivo: $relative" }
        $file = Get-Item -LiteralPath $path
        if ($file.Length -ne [int64]$item.size_bytes) { throw "Tamaño incorrecto: $relative" }
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
        if ($hash -ine [string]$item.sha256) { throw "SHA-256 incorrecto: $relative" }
        $checked++
    }
    Write-Host "Verificados $checked archivos de datos y modelos en $Base"
}

if ($VerifyOnly) {
    if (-not (Test-Path -LiteralPath $manifestInGit -PathType Leaf)) { throw 'Falta publication/snapshot-manifest.json.' }
    $manifest = Get-Content -LiteralPath $manifestInGit -Raw | ConvertFrom-Json
    Test-SnapshotFiles -Manifest $manifest -Base $root
    return
}

$tempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\', '/')
$temp = [System.IO.Path]::GetFullPath((Join-Path $tempRoot ('u5-restore-' + [guid]::NewGuid().ToString('N'))))
if (-not $temp.StartsWith(($tempRoot + [System.IO.Path]::DirectorySeparatorChar), [System.StringComparison]::OrdinalIgnoreCase) -or (Split-Path -Leaf $temp) -notmatch '^u5-restore-[0-9a-f]{32}$') { throw 'Directorio temporal inseguro.' }
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    if (-not $ArchivePath) {
        $ArchivePath = Join-Path $temp $archiveName
        $baseUrl = "https://github.com/$Repository/releases/download/$Tag"
        Invoke-WebRequest -Uri "$baseUrl/$archiveName" -OutFile $ArchivePath
    }
    $ArchivePath = [System.IO.Path]::GetFullPath($ArchivePath)
    if (-not $ChecksumPath) {
        if ($ArchivePath.StartsWith($temp, [System.StringComparison]::OrdinalIgnoreCase)) {
            $ChecksumPath = Join-Path $temp ($archiveName + '.sha256')
            Invoke-WebRequest -Uri "$baseUrl/$archiveName.sha256" -OutFile $ChecksumPath
        } else {
            $ChecksumPath = $ArchivePath + '.sha256'
        }
    }
    if (-not (Test-Path -LiteralPath $ChecksumPath -PathType Leaf)) { throw 'Falta el archivo SHA-256 del ZIP.' }
    $checksumText = Get-Content -LiteralPath $ChecksumPath -Raw
    if ($checksumText -notmatch '^([0-9a-fA-F]{64})') { throw 'Formato SHA-256 inválido.' }
    $expected = $Matches[1]
    $actual = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash
    if ($actual -ine $expected) { throw 'El SHA-256 del ZIP no coincide.' }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        $entryNames = @{}
        foreach ($entry in $zip.Entries) {
            $name = $entry.FullName
            if ($name -match '(^/|^[A-Za-z]:|\\|(^|/)\.\.(/|$))') { throw "Ruta insegura en ZIP: $name" }
            if ($name.EndsWith('/')) { continue }
            if ($entryNames.ContainsKey($name)) { throw "Entrada duplicada en ZIP: $name" }
            $entryNames[$name] = $true
        }
        if (-not $entryNames.ContainsKey('snapshot-manifest.json')) { throw 'Falta el manifiesto interno.' }
    } finally { $zip.Dispose() }

    $stage = Join-Path $temp 'extracted'
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ArchivePath, $stage)
    $manifest = Get-Content -LiteralPath (Join-Path $stage 'snapshot-manifest.json') -Raw | ConvertFrom-Json
    if ($entryNames.Count -ne ($manifest.files.Count + 1)) { throw 'El ZIP contiene archivos no registrados en el manifiesto.' }
    foreach ($item in $manifest.files) {
        if (-not $entryNames.ContainsKey([string]$item.path)) { throw "Archivo ausente del ZIP: $($item.path)" }
    }
    Test-SnapshotFiles -Manifest $manifest -Base $stage

    foreach ($item in $manifest.files) {
        $target = Join-Path $root ([string]$item.path).Replace('/', [System.IO.Path]::DirectorySeparatorChar)
        if ((Test-Path -LiteralPath $target) -and -not $Force) {
            throw "Ya existe $($item.path). Para sustituir archivos, vuelva a ejecutar con -Force."
        }
    }
    foreach ($item in $manifest.files) {
        $relative = ([string]$item.path).Replace('/', [System.IO.Path]::DirectorySeparatorChar)
        $source = Join-Path $stage $relative
        $target = Join-Path $root $relative
        New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
        Copy-Item -LiteralPath $source -Destination $target -Force:$Force
    }
    Test-SnapshotFiles -Manifest $manifest -Base $root
    Write-Host 'Restauración terminada.'
} finally {
    if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
}
