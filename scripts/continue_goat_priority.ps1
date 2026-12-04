param(
    [int]$PollSeconds = 30,
    [int]$BatchSize = 25
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot 'venv\Scripts\python.exe'
$progressPath = Join-Path $projectRoot 'reports\goat_bulk_ingest_progress.json'

function Get-LatestEndpointRun([string]$Endpoint) {
    $progress = Get-Content -Raw -LiteralPath $progressPath | ConvertFrom-Json
    $matching = @($progress.runs.PSObject.Properties |
        ForEach-Object { $_.Value } |
        Where-Object { $_.endpoints -contains $Endpoint } |
        Sort-Object started_at_utc)
    if ($matching.Count -eq 0) { return $null }
    return $matching[-1]
}

function Wait-ForEndpoint([string]$Endpoint) {
    while ($true) {
        $run = Get-LatestEndpointRun $Endpoint
        if ($null -eq $run) { throw "No existe ejecución registrada para $Endpoint." }
        if ($run.status -eq 'completed') { return }
        if ($run.status -eq 'completed_with_errors') { throw "$Endpoint terminó con errores; no se inicia el siguiente endpoint." }
        Start-Sleep -Seconds $PollSeconds
    }
}

Set-Location $projectRoot
Wait-ForEndpoint 'team_match_stats'
foreach ($endpoint in @('player_match_stats', 'match_lineups', 'match_events')) {
    & $python -m src.run_goat_bulk_ingest --endpoints $endpoint --batch-size $BatchSize
    if ($LASTEXITCODE -ne 0) { throw "$endpoint terminó con código $LASTEXITCODE." }
}
