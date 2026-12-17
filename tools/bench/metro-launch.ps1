# Start Metro: Last Light Redux with Unison and get into the level.
# Closes a running Metro normally first (it saves its settings that way).
# Prints READY when the level runs (pipeline creation has stopped and frames
# flow), FAILED otherwise.
param(
    [string]$Settings = '{ "enabled_games": ["metro.exe"], "twin": "igpu", "split": 0.25 }',
    [int]$TimeoutSec = 1200
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\input.ps1"
$root = Resolve-Path "$PSScriptRoot\..\.."
$live = Join-Path $root "target\live"
$stats = Join-Path $live "split-stats.json"

$gstats = Join-Path $live "game-stats.json"
$script:noTwin = $false
# With a twin: split-stats.json. Without: game-stats.json (shader modules for
# the load burst, render passes per frame scaled to the twin's command scale:
# a level draws ~33 passes, menus a few).
function Read-Stats {
    try { return Get-Content $stats -Raw -ErrorAction Stop | ConvertFrom-Json } catch {}
    try {
        $g = Get-Content $gstats -Raw -ErrorAction Stop | ConvertFrom-Json
        $script:noTwin = $true
        [pscustomobject]@{ frame = $g.frame; fps = $g.fps; pipelines = $g.pipelines; cmds_per_frame = 30 * $g.passes_per_frame; width = 0; height = 0 }
    } catch { $null }
}

# 1. Close a running Metro the normal way (window close), so it saves.
$p = Get-Process metro -ErrorAction SilentlyContinue
if ($p) {
    Write-Host "Closing Metro (pid $($p.Id)) normally"
    [void]$p.CloseMainWindow()
    if (-not $p.WaitForExit(20000)) {
        Write-Host "  still running after 20 s; stopping it"
        Stop-Process -Id $p.Id -Force
        Start-Sleep -Seconds 3
    }
}

# 2. Settings for the layer, then launch through Steam.
# "keep": use the settings file as it is (JSON on a powershell.exe command
# line loses its quotes, so callers write the file themselves).
if ($Settings -ne "keep") { $Settings | Out-File -Encoding ascii (Join-Path $root "target\release\unison-settings.json") }
try { Get-Content (Join-Path $root "target\release\unison-settings.json") -Raw | ConvertFrom-Json | Out-Null } catch { Write-Host "FAILED: settings file is not valid JSON"; exit 1 }
Remove-Item $stats, $gstats, (Join-Path $live "layer.log") -ErrorAction SilentlyContinue
Start-Process "steam://run/287390"
$t0 = Get-Date
Write-Host "Launched at $($t0.ToString('HH:mm:ss'))"

# 3. Logos, title and menu: Enter skips the publisher logos, passes "press
#    any key" and picks Continue. Pressed every 5 s until the level load
#    starts (a burst of new pipelines), at most 20 times.
while (-not (Read-Stats) -or (Read-Stats).frame -lt 20) {
    if (((Get-Date) - $t0).TotalSeconds -gt 300) { Write-Host "FAILED: no frames"; exit 1 }
    Start-Sleep -Seconds 1
}
$p0 = (Read-Stats).pipelines
$loading = $false
foreach ($i in 1..20) {
    Start-Sleep -Seconds 5
    $s = Read-Stats
    $burst = if ($script:noTwin) { 100 } else { 300 }
    if ($s.pipelines - $p0 -gt $burst) { $loading = $true; Write-Host "Level load started ($($s.pipelines - $p0) new pipelines)"; break }
    Write-Host "Enter $i"
    Send-Key Enter
}
if (-not $loading) { Write-Host "FAILED: the level load did not start"; exit 1 }
$cont = Get-Date

# 4. Loading: many new pipelines. When pipeline creation has been flat for
#    20 s, the loading screen waits for a key: Space. In the level, the
#    twin records far more commands per frame than on menus or loading
#    screens; READY when that holds for 10 s.
$hist = New-Object System.Collections.Generic.List[object]
$spaced = $false
$inLevel = $null
while ($true) {
    Start-Sleep -Seconds 2
    $s = Read-Stats
    if (-not (Get-Process metro -ErrorAction SilentlyContinue)) { Write-Host "FAILED: Metro exited"; exit 1 }
    if ($s) { $hist.Add([pscustomobject]@{ t = (Get-Date); p = $s.pipelines }); Write-Host ("  pipelines {0}, {1:N1} fps, {2:N0} commands/frame" -f $s.pipelines, $s.fps, $s.cmds_per_frame) }
    $old = $hist | Where-Object { ((Get-Date) - $_.t).TotalSeconds -ge 20 } | Select-Object -Last 1
    $flat = $old -and $s -and ($s.pipelines - $old.p) -lt 10
    if ($flat -and -not $spaced) {
        Write-Host "Load finished: Space"
        Send-Key Space 120
        $spaced = $true
        Start-Sleep -Seconds 4
        continue
    }
    if ($spaced -and $s.cmds_per_frame -gt 400) {
        if (-not $inLevel) { $inLevel = Get-Date }
        if (((Get-Date) - $inLevel).TotalSeconds -ge 10) {
            Write-Host ("READY after {0:N0} s: {1}x{2}, {3:N1} fps, {4:N0} commands per frame" -f ((Get-Date) - $t0).TotalSeconds, $s.width, $s.height, $s.fps, $s.cmds_per_frame)
            exit 0
        }
    } else {
        $inLevel = $null
        # Still a loading screen after Space: press it again now and then.
        if ($spaced -and $flat -and ((Get-Date).Second % 15 -lt 2)) { Send-Key Space 120 }
    }
    if (((Get-Date) - $t0).TotalSeconds -gt $TimeoutSec) { Write-Host "FAILED: level not ready in $TimeoutSec s"; exit 1 }
}
