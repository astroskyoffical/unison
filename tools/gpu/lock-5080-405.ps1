# Slow the RTX 5080 down for matched-pair tests (Unison split lab).
# Locks graphics and memory clocks; undo with unlock-5080.ps1 (or a reboot).
param([int]$Core = 180, [int]$Mem = 405)
$smi = "nvidia-smi"
$gpu = (& $smi --query-gpu=index,name --format=csv,noheader) | Where-Object { $_ -match "RTX 5080" } | ForEach-Object { ($_ -split ",")[0].Trim() } | Select-Object -First 1
if ($null -eq $gpu) { Write-Output "RTX 5080 not found"; exit 1 }
Write-Output "GPU index $gpu"
& $smi -i $gpu -lgc "$Core,$Core"; Write-Output "lock graphics clock exit $LASTEXITCODE"
& $smi -i $gpu -lmc "$Mem,$Mem"; Write-Output "lock memory clock exit $LASTEXITCODE"
& $smi -i $gpu --query-gpu=clocks.gr,clocks.mem --format=csv

