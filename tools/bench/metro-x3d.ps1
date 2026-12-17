# Launch Metro (bench launcher) and pin it to the 9950X3D's V-Cache die
# (logical processors 0-15, mask 0xFFFF; tools/cpu-l3.py) at high priority.
$launch = Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File C:\src\unison\tools\bench\metro-launch.ps1 -Settings keep" -PassThru -WindowStyle Hidden -RedirectStandardOutput C:\src\unison\target\live\launch.log
$t0 = Get-Date
while (-not ($m = Get-Process metro -ErrorAction SilentlyContinue) -and ((Get-Date) - $t0).TotalSeconds -lt 120) { Start-Sleep -Milliseconds 500 }
if ($m) { $m.ProcessorAffinity = [IntPtr]0xFFFF; $m.PriorityClass = 'High'; "metro pid $($m.Id) pinned to V-Cache die (0xFFFF), priority High" } else { "metro did not start" }
$launch.WaitForExit()
Start-Sleep 15
. C:\src\unison\tools\bench\input.ps1; [void](Assert-MetroFront); Send-Key Space
"launcher done"
