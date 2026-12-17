# Measure split ideas in a running Metro level, without restarting it: the
# layer re-reads its settings file while the game runs.
# Plan: a JSON list of { "name": ..., "settings": { split settings } }.
# For each: write settings, settle, play a fixed movement pattern while
# sampling split-stats.json, then report medians.
param(
    [Parameter(Mandatory)] [string]$Plan,
    [int]$SettleSec = 6,
    [int]$MeasureSec = 20,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\input.ps1"
$root = Resolve-Path "$PSScriptRoot\..\.."
$stats = Join-Path $root "target\live\split-stats.json"
$settingsFile = Join-Path $root "target\release\unison-settings.json"
$base = @{ enabled_games = @("metro.exe"); twin = "igpu" }

$status = Join-Path $root "target\live\status.json"
# Without a twin there are no split stats: fall back to the layer's fps.
function Read-Stats {
    try { Get-Content $stats -Raw -ErrorAction Stop | ConvertFrom-Json }
    catch {
        try { $x = Get-Content (Join-Path $root "target\live\game-stats.json") -Raw -ErrorAction Stop | ConvertFrom-Json; [pscustomobject]@{ t = $x.frame; fps = $x.fps; frac = 0; late_ms = 0; exchange_ms = 0; psnr = $null; width = 0; height = 0 } } catch { $null }
    }
}
function Median($xs) { $a = @($xs | Sort-Object); if ($a.Count -eq 0) { return $null }; $a[[int][Math]::Floor($a.Count / 2)] }

# The same movement every time: strafe right and left, look right and back.
function Invoke-Pattern([int]$Seconds, [scriptblock]$Sample) {
    $end = (Get-Date).AddSeconds($Seconds)
    $i = 0
    while ((Get-Date) -lt $end) {
        switch ($i % 4) {
            0 { [void](Assert-MetroFront); [UnisonInput]::Key($Scan.D, $false); 1..3 | ForEach-Object { Start-Sleep -Milliseconds 400; & $Sample }; [UnisonInput]::Key($Scan.D, $true) }
            1 { [void](Assert-MetroFront); [UnisonInput]::Key($Scan.A, $false); 1..3 | ForEach-Object { Start-Sleep -Milliseconds 400; & $Sample }; [UnisonInput]::Key($Scan.A, $true) }
            2 { Send-Look 300 600; & $Sample }
            3 { Send-Look -300 600; & $Sample }
        }
        $i++
    }
}

$results = @()
foreach ($c in (Get-Content $Plan -Raw | ConvertFrom-Json)) {
    $s = $base.Clone()
    foreach ($pr in $c.settings.PSObject.Properties) { $s[$pr.Name] = $pr.Value }
    ($s | ConvertTo-Json -Compress) | Out-File -Encoding ascii $settingsFile
    Write-Host ("== {0}: {1}" -f $c.name, ($c.settings | ConvertTo-Json -Compress))
    Start-Sleep -Seconds $SettleSec
    $samples = New-Object System.Collections.Generic.List[object]
    $lastT = -1
    $sample = { $x = Read-Stats; if ($x -and $x.t -ne $script:lastT) { $script:lastT = $x.t; $samples.Add($x) } }
    Invoke-Pattern $MeasureSec $sample
    if (-not (Get-Process metro -ErrorAction SilentlyContinue)) { Write-Host "Metro exited"; break }
    $r = [pscustomobject]@{
        name = $c.name
        fps = [Math]::Round((Median ($samples | ForEach-Object { $_.fps })), 1)
        late_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.late_ms })), 2)
        band = [Math]::Round(100 * (Median ($samples | ForEach-Object { $_.frac })), 1)
        exchange_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.exchange_ms })), 2)
        psnr = [Math]::Round((Median ($samples | Where-Object { $_.psnr } | ForEach-Object { $_.psnr })), 1)
        sync_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.sync_ms })), 2)
        submit_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.submit_ms })), 2)
        cmd_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.cmd_ms })), 2)
        drain_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.drain_ms })), 2)
        worker_ms = [Math]::Round((Median ($samples | ForEach-Object { $_.worker_ms })), 2)
        res = "$($samples[-1].width)x$($samples[-1].height)"
        samples = $samples.Count
    }
    $r | Format-Table -AutoSize | Out-String | Write-Host
    $results += $r
}
Write-Host "==== summary"
$results | Format-Table name, res, fps, late_ms, band, exchange_ms, sync_ms, submit_ms, cmd_ms, drain_ms, worker_ms, psnr, samples -AutoSize | Out-String | Write-Host
if ($Out) { $results | ConvertTo-Json | Out-File -Encoding utf8 $Out }
