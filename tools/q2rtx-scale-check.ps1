# Check that Quake II RTX renders more pixels at drs scale 130 than 100:
# short timedemo runs with the Unison layer, GPU work per frame from the trace.
$dir = "C:\src\unison\games\q2rtx"
$env:UNISON_WARMUP_FRAMES = "150"; $env:UNISON_CAPTURE_FRAMES = "60"
foreach ($scale in 100, 130) {
    $a = "+set vid_fullscreen 1 +set vid_vsync 0 +set cl_maxfps 1000 +set r_maxfps 1000 +set drs_enable 1 +set drs_minscale $scale +set drs_maxscale $scale +set timedemo 1 +demo q2demo1"
    $job = Start-Job -ScriptBlock { param($d, $a) & powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\src\unison\tools\run-game-unison.ps1 -Exe "$d\q2rtx.exe" -Game "Quake II RTX" -GameArgs $a -TimeoutSec 40 } -ArgumentList $dir, $a
    $deadline = (Get-Date).AddSeconds(35)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 500
        $st = Get-Content C:\src\unison\target\live\status.json -ErrorAction SilentlyContinue | ConvertFrom-Json
        if ($st -and $st.trace_path) { break }
    }
    Get-Process q2rtx -ErrorAction SilentlyContinue | Stop-Process
    Receive-Job $job -Wait | Out-Null
    $trace = Get-Content C:\src\unison\target\live\trace.json -Raw | ConvertFrom-Json
    $sum = 0; foreach ($f in $trace.frames) { foreach ($p in $f.passes) { $sum += $p.gpu_ms } }
    $big = ($trace.resources | Sort-Object { $_.width * $_.height } -Descending | Select-Object -First 1)
    "scale $scale : GPU {0:N2} ms/frame, swapchain {1}x{2}, largest image {3}x{4}, capture fps {5:N0}, CPU {6:N2} ms" -f ($sum / $trace.frames.Count), $trace.width, $trace.height, $big.width, $big.height, $st.capture_fps, $st.cpu_ms
}
