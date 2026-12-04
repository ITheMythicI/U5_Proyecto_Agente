[CmdletBinding()]
param(
    [switch]$RebuildImage,
    [switch]$ValidateOnly,
    [switch]$O6Final,
    [int]$MaxConfigurations = 26,
    [int]$MaxMinutes = 35
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$image = if($O6Final) { 'u5-deterministic-ml:o6final' } else { 'u5-deterministic-ml:o5fast' }
$dockerfile = if($O6Final) { 'docker/deterministic/Dockerfile.o6final' } else { 'docker/deterministic/Dockerfile.o5fast' }
$baseImage = 'u5-deterministic-ml:o4d'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$input = Join-Path $root 'data\experimental\o5'
$output = if($O6Final) { Join-Path $root "reports\experimental_phase_ml\o6_final\runs\$stamp" } else { Join-Path $root "reports\experimental_phase_ml\o5_fast\runs\$stamp" }
$inventory = Join-Path $input 'operational_models_inventory.json'

function Hash-OperationalModels {
    param([string]$InventoryPath)
    $items = Get-Content -Raw -LiteralPath $InventoryPath | ConvertFrom-Json
    $out = [ordered]@{}
    foreach($item in $items) {
        $relative = [string]$item.relative_path
        $file = Join-Path $root $relative
        if(-not (Test-Path -LiteralPath $file)) { throw "Modelo operativo ausente: $relative" }
        $out[$relative] = [ordered]@{ size_bytes = (Get-Item -LiteralPath $file).Length; sha256 = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() }
    }
    return $out
}

function Assert-EqualHashes {
    param($Before, $After)
    $left = $Before | ConvertTo-Json -Compress -Depth 6
    $right = $After | ConvertTo-Json -Compress -Depth 6
    if($left -ne $right) { throw 'Discrepancia en modelos operativos: se preservan los resultados y se detiene O5-FAST.' }
}

function Assert-InventoryReference {
    param([string]$InventoryPath, $Current)
    $reference = Get-Content -Raw -LiteralPath $InventoryPath | ConvertFrom-Json
    foreach($item in $reference) {
        $relative = [string]$item.relative_path
        if(-not $Current.Contains($relative)) { throw "Modelo operativo no inventariado: $relative" }
        $expectedHash = ([string]$item.sha256).ToLowerInvariant()
        $actualHash = ([string]$Current[$relative].sha256).ToLowerInvariant()
        if($expectedHash -ne $actualHash -or [int64]$item.size_bytes -ne [int64]$Current[$relative].size_bytes) {
            throw "El modelo operativo no coincide con el inventario de referencia: $relative"
        }
    }
}

if($MaxConfigurations -lt 1 -or $MaxConfigurations -gt 100) { throw 'MaxConfigurations debe estar entre 1 y 100.' }
$allowedMinutes = if($O6Final) { 105 } else { 35 }
if($MaxMinutes -lt 1 -or $MaxMinutes -gt $allowedMinutes) { throw "MaxMinutes debe estar entre 1 y $allowedMinutes." }
Push-Location $root
try {
    if((git branch --show-current).Trim() -ne 'rick') { throw 'La rama activa debe ser rick.' }
    if((Get-PSDrive C).Free -lt 12GB) { throw 'Espacio libre inferior a 12 GiB.' }
    & .\venv\Scripts\python.exe -c "from src.o5_service import O5Service; O5Service().preflight(); print('O5 family preflight passed')"
    if($LASTEXITCODE -ne 0) { throw 'Falló el preflight de familias O5.' }
    $before = Hash-OperationalModels $inventory
    Assert-InventoryReference $inventory $before
    New-Item -ItemType Directory -Force -Path $output | Out-Null
    [IO.File]::WriteAllText((Join-Path $output 'operational_models_before.json'), ($before | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding($false)))
    & docker image inspect $baseImage | Out-Null
    if($LASTEXITCODE -ne 0) { throw "No existe la imagen local autorizada $baseImage." }
    if($RebuildImage) {
        & docker build --pull=false --network=none -f $dockerfile -t $image docker/deterministic
        if($LASTEXITCODE -ne 0) { throw 'Falló la reconstrucción offline de O5-FAST.' }
    }
    & docker image inspect $image | Out-Null
    if($LASTEXITCODE -ne 0) { throw "No existe $image. Ejecuta una vez con -RebuildImage." }
    $capabilities = & docker run --rm --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 32 --memory 512m --cpus 1 --tmpfs /tmp:rw,noexec,nosuid,size=32m --entrypoint python $image -c "import importlib.util, json; print(json.dumps({x: bool(importlib.util.find_spec(x)) for x in ['sklearn','lightgbm','flaml','xgboost']}))"
    if($LASTEXITCODE -ne 0) { throw 'No se pudo comprobar la capacidad de la imagen O5-FAST.' }
    Write-Host "Capacidades locales: $capabilities"
    if($O6Final) {
        & .\venv\Scripts\python.exe -m pytest tests\test_o5_fast_runner.py tests\test_o6_final_runner.py -q
    } else {
        & .\venv\Scripts\python.exe -m pytest tests\test_o5_engine.py tests\test_o5_fast_runner.py -q
    }
    if($LASTEXITCODE -ne 0) { throw 'Fallaron las pruebas O5-FAST; no se inicia la ejecución.' }
    if($ValidateOnly) {
        Write-Host "O5-FAST VALIDADO: $image"
        return
    }
    $seconds = $MaxMinutes * 60
    if($O6Final) {
        $containerName = "u5-o6-final-$stamp"
        $deadline = [Math]::Min($seconds, 6300)
        $runnerJob = Start-Job -ArgumentList @($containerName,$input,$output,$image,$MaxConfigurations,$deadline) -ScriptBlock {
            param($name,$source,$destination,$containerImage,$configCount,$limit)
            & docker run --rm --name $name --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --memory 8g --cpus 6 --tmpfs /tmp:rw,noexec,nosuid,size=256m --mount "type=bind,src=$source,dst=/input,readonly" --mount "type=bind,src=$destination,dst=/output" $containerImage --input-dir /input --output-dir /output --max-configurations $configCount --max-seconds $limit --seed 20261130
            if($LASTEXITCODE -ne 0) { throw "Docker devolvió $LASTEXITCODE" }
        }
        $finished = Wait-Job -Job $runnerJob -Timeout $deadline
        if(-not $finished) {
            & docker stop --time 10 $containerName | Out-Null
            $code = 124
        } else {
            try { Receive-Job -Job $runnerJob -ErrorAction Stop | Out-Host } catch { Write-Warning $_.Exception.Message }
            $code = if($runnerJob.State -eq 'Completed') { 0 } else { 1 }
        }
        $after = Hash-OperationalModels $inventory
        [IO.File]::WriteAllText((Join-Path $output 'operational_models_after.json'), ($after | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding($false)))
        Assert-EqualHashes $before $after
        if(Test-Path (Join-Path $output 'results.json')) {
            & .\venv\Scripts\python.exe -m scripts.verify_o6_predictions $output
            if($LASTEXITCODE -ne 0) { throw 'La verificación independiente de predicciones falló.' }
        }
    } else {
        & docker run --rm --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --memory 8g --cpus 6 --tmpfs /tmp:rw,noexec,nosuid,size=256m --mount "type=bind,src=$input,dst=/input,readonly" --mount "type=bind,src=$output,dst=/output" $image --input-dir /input --output-dir /output --max-configurations $MaxConfigurations --max-seconds $seconds --seed 20261130
        $code = $LASTEXITCODE
    }
    if(-not $O6Final) {
        $after = Hash-OperationalModels $inventory
        [IO.File]::WriteAllText((Join-Path $output 'operational_models_after.json'), ($after | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding($false)))
        Assert-EqualHashes $before $after
    }
    if($code -ne 0) { throw "El runner O5-FAST devolvió código $code. Consulta $output." }
    Write-Host "O5-FAST FINALIZADO: $output"
} finally {
    Pop-Location
}
