# Whole-race A/B for SuperTuxKart: one profile race per settings variant,
# scored by the layer's whole-run average fps (from 10 s in, no loading).
param([Parameter(Mandatory)] [string]$Plan, [int]$Laps = 2, [string]$Size = "2560x1440", [string]$Out = "")
$root = "C:\src\unison"
$cfg = Join-Path $root "target\release\unison-settings.json"
$gs = Join-Path $root "target\live\game-stats.json"
$p = Get-Content $Plan -Raw | ConvertFrom-Json
$results = @()
foreach ($v in $p.variants) {
    $s = @{}
    foreach ($pr in $p.base.PSObject.Properties) { $s[$pr.Name] = $pr.Value }
    foreach ($pr in $v.settings.PSObject.Properties) { $s[$pr.Name] = $pr.Value }
    ($s | ConvertTo-Json -Compress) | Out-File -Encoding ascii $cfg
    Remove-Item $gs -ErrorAction SilentlyContinue
    $last = $null
    $proc = Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File $root\tools\run-stk-unison.ps1 -Laps $Laps -Size $Size -TimeoutSec 900" -PassThru -WindowStyle Hidden
    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 500
        try { $last = Get-Content $gs -Raw -ErrorAction Stop | ConvertFrom-Json } catch {}
    }
    $r = [pscustomobject]@{ name = $v.name; avg_fps = [Math]::Round($last.run_avg_fps, 1); run_s = [Math]::Round($last.run_s, 1); frames = $last.frame }
    Write-Host ($r | Format-Table -HideTableHeaders | Out-String).Trim()
    $results += $r
}
$results | Format-Table -AutoSize | Out-String | Write-Host
if ($Out) { $results | ConvertTo-Json | Out-File -Encoding utf8 $Out }
