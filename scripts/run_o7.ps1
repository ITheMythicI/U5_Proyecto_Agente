[CmdletBinding()] param([switch]$ValidateOnly,[switch]$O8Advanced,[switch]$O9Final,[switch]$O10Final,[switch]$O11Final,[switch]$O12Final,[int]$MaxMinutes=50)
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$image=if($O12Final){'u5-deterministic-ml:o12'}elseif($O11Final){'u5-deterministic-ml:o11'}elseif($O10Final){'u5-deterministic-ml:o10'}elseif($O9Final){'u5-deterministic-ml:o9'}elseif($O8Advanced){'u5-deterministic-ml:o8'}else{'u5-deterministic-ml:o7'}
$input=if($O12Final){Join-Path $root 'data\experimental\o12_lr_position'}elseif($O11Final){Join-Path $root 'data\experimental\o11_lr_context'}elseif($O10Final -or $O9Final){Join-Path $root 'data\experimental\o9_lr_advanced'}elseif($O8Advanced){Join-Path $root 'data\experimental\o8_lr_advanced'}else{Join-Path $root 'data\experimental\o7_lr_balanced'}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$output=if($O12Final){Join-Path $root "reports\experimental_phase_ml\o12_lr_position\runs\$stamp"}elseif($O11Final){Join-Path $root "reports\experimental_phase_ml\o11_lr_context\runs\$stamp"}elseif($O10Final){Join-Path $root "reports\experimental_phase_ml\o10_lr_final\runs\$stamp"}elseif($O9Final){Join-Path $root "reports\experimental_phase_ml\o9_lr_advanced\runs\$stamp"}elseif($O8Advanced){Join-Path $root "reports\experimental_phase_ml\o8_lr_advanced\runs\$stamp"}else{Join-Path $root "reports\experimental_phase_ml\o7_lr_balanced\runs\$stamp"}
function Inventory {
    $reference=Get-Content (Join-Path $root 'data\experimental\o5\operational_models_inventory.json') -Raw | ConvertFrom-Json
    $result=@{}
    foreach($item in $reference) {
        $file=Join-Path $root $item.relative_path
        if(-not (Test-Path $file)) { throw "Archivo operativo ausente: $($item.relative_path)" }
        $hash=(Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()
        $size=(Get-Item $file).Length
        if($hash -ne $item.sha256.ToLowerInvariant() -or $size -ne $item.size_bytes) { throw "Integridad operativa fallida: $($item.relative_path)" }
        $result[$item.relative_path]=@{sha256=$hash;size_bytes=$size}
    }
    if($result.Count -ne 16) { throw 'Inventario incompleto' }
    return $result
}
$limit=if($O12Final){10}elseif($O11Final){15}elseif($O10Final){20}elseif($O9Final){25}elseif($O8Advanced){30}else{50}
if($MaxMinutes -lt 1 -or $MaxMinutes -gt $limit) { throw "Máximo permitido: $limit minutos." }
if($O9Final -or $O10Final -or $O11Final -or $O12Final) {
    # O6 began at 2026-12-01 03:54:01 UTC; this budget does not restart.
    $globalDeadline=[datetime]::Parse('2026-12-01T05:54:01Z').ToUniversalTime()
    $available=[Math]::Floor(($globalDeadline-[datetime]::UtcNow).TotalMinutes)-15
    if($available -lt 1) { throw 'Presupuesto global agotado o sin reserva de 15 minutos para evidencias.' }
    $MaxMinutes=[Math]::Min($MaxMinutes,[int]$available)
}
Push-Location $root
try {
    if((git branch --show-current).Trim() -ne 'rick') { throw 'Rama incorrecta' }
    if((Get-PSDrive C).Free -lt 12GB) { throw 'Reserva de disco insuficiente' }
    $before=Inventory
    if($O12Final){& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py tests\test_o12_runner.py -q}
    elseif($O11Final){& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py tests\test_o11_runner.py -q}
    elseif($O10Final){& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py tests\test_o9_runner.py tests\test_o10_runner.py -q}
    elseif($O9Final){& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py tests\test_o9_runner.py -q}
    elseif($O8Advanced){& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py tests\test_o8_runner.py -q}
    else{& .\venv\Scripts\python.exe -m pytest tests\test_o7_runner.py -q}
    if($LASTEXITCODE -ne 0) { throw 'Pruebas O7 fallidas' }
    & docker image inspect 'u5-deterministic-ml:o4d' | Out-Null
    if($LASTEXITCODE -ne 0) { throw 'Imagen base no disponible' }
    $dockerfile=if($O12Final){'docker/deterministic/Dockerfile.o12'}elseif($O11Final){'docker/deterministic/Dockerfile.o11'}elseif($O10Final){'docker/deterministic/Dockerfile.o10'}elseif($O9Final){'docker/deterministic/Dockerfile.o9'}elseif($O8Advanced){'docker/deterministic/Dockerfile.o8'}else{'docker/deterministic/Dockerfile.o7'}
    & docker build --pull=false --network=none -f $dockerfile -t $image docker/deterministic
    if($LASTEXITCODE -ne 0) { throw 'Build offline fallido' }
    $check=if($O12Final){"import o7_runner,o12_runner; assert all(o7_runner.model(c)[-1].class_weight == 'balanced' for c in o12_runner.configs()); print('O12 BALANCED ONLY')"}elseif($O11Final){"import o7_runner,o11_runner; assert all(o7_runner.model(c)[-1].class_weight == 'balanced' for c in o11_runner.configs()); print('O11 BALANCED ONLY')"}elseif($O10Final){"import o7_runner,o10_runner; assert all(o7_runner.model(c)[-1].class_weight == 'balanced' for c in o10_runner.configs(44)); print('O10 BALANCED ONLY')"}else{"import o7_runner; assert all(o7_runner.model(c)[-1].class_weight == 'balanced' for c in o7_runner.configs()); print('BALANCED ONLY')"}
    & docker run --rm --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 32 --memory 512m --cpus 1 --tmpfs /tmp:rw,noexec,nosuid,size=32m --entrypoint python $image -c $check
    if($LASTEXITCODE -ne 0) { throw 'La imagen O7 no pasó la prueba de algoritmo único' }
    if($ValidateOnly) { Write-Host 'O7 VALIDADO'; return }
    New-Item -ItemType Directory -Force $output | Out-Null
    $before | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $output 'operational_before.json')
    $container="u5-o7-$stamp"
    $seconds=$MaxMinutes*60
    $job=Start-Job -ArgumentList @($container,$input,$output,$image,$seconds) -ScriptBlock {
        param($name,$source,$destination,$containerImage,$limit)
        & docker run --rm --name $name --pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --memory 8g --cpus 6 --tmpfs /tmp:rw,noexec,nosuid,size=256m --mount "type=bind,src=$source,dst=/input,readonly" --mount "type=bind,src=$destination,dst=/output" $containerImage --input /input --output /output --max-seconds $limit
        if($LASTEXITCODE -ne 0) { throw "Docker exit $LASTEXITCODE" }
    }
    $done=Wait-Job $job -Timeout $seconds
    if(-not $done) { & docker stop --time 10 $container | Out-Null }
    else { try { Receive-Job $job -ErrorAction Stop | Out-Host } catch { Write-Warning $_.Exception.Message } }
    $after=Inventory
    $after | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $output 'operational_after.json')
    foreach($key in $before.Keys) {
        if(-not $after.ContainsKey($key) -or $before[$key].sha256 -ne $after[$key].sha256 -or $before[$key].size_bytes -ne $after[$key].size_bytes) { throw "Modelo operativo cambió: $key" }
    }
    if(Test-Path (Join-Path $output 'results.json')) {
        & .\venv\Scripts\python.exe -m scripts.verify_o7 $output | Out-Null
        if($LASTEXITCODE -ne 0) { throw 'Verificación independiente O7 fallida' }
        if($O8Advanced -or $O9Final -or $O10Final -or $O11Final -or $O12Final) {
            & .\venv\Scripts\python.exe -m scripts.o8_double_chance $output | Out-Null
            if($LASTEXITCODE -ne 0) { throw 'Double Chance O8 fallida' }
        }
        if($O9Final -or $O10Final -or $O11Final -or $O12Final) {
            & .\venv\Scripts\python.exe -m scripts.o9_finalize $output | Out-Null
            if($LASTEXITCODE -ne 0) { throw 'Informe O9 fallido' }
        }
    }
    Write-Host "O7 resultados: $output"
} finally { Pop-Location }
