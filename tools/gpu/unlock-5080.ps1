# Undo lock-5080.ps1: restore the RTX 5080's default clock behaviour.
$smi = "nvidia-smi"
$gpu = (& $smi --query-gpu=index,name --format=csv,noheader) | Where-Object { $_ -match "RTX 5080" } | ForEach-Object { ($_ -split ",")[0].Trim() } | Select-Object -First 1
if ($null -eq $gpu) { Write-Output "RTX 5080 not found"; exit 1 }
& $smi -i $gpu -rgc; Write-Output "reset graphics clock exit $LASTEXITCODE"
& $smi -i $gpu -rmc; Write-Output "reset memory clock exit $LASTEXITCODE"
& $smi -i $gpu --query-gpu=clocks.gr,clocks.mem --format=csv
