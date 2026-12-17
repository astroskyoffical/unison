# Open Unison on each page in turn and save a screenshot of each.
param([string] $Exe = "C:\src\unison\target\debug\unison.exe", [string] $OutDir = "C:\src\unison\shots")
$names = "overview", "gpus", "rendering", "games", "diagnostics"
for ($i = 0; $i -lt $names.Count; $i++) {
    $env:UNISON_START_PAGE = "$i"
    $p = Start-Process -FilePath $Exe -WorkingDirectory "C:\src\unison" -PassThru
    Start-Sleep -Seconds 3
    & "$PSScriptRoot\capture-window.ps1" -ProcessName unison -Out (Join-Path $OutDir "$($names[$i]).png")
    Stop-Process -Id $p.Id
    Start-Sleep -Milliseconds 500
}
Remove-Item Env:UNISON_START_PAGE
