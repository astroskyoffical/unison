# Core clock locked (180 MHz), memory clock back to default: tells whether
# the slowed 5080 is limited by memory bandwidth.
$smi = "nvidia-smi"
$gpu = (& $smi --query-gpu=index,name --format=csv,noheader) | Where-Object { $_ -match "RTX 5080" } | ForEach-Object { ($_ -split ",")[0].Trim() } | Select-Object -First 1
& $smi -i $gpu -rmc; Write-Output "reset memory clock exit $LASTEXITCODE"
& $smi -i $gpu -lgc "180,180"; Write-Output "lock graphics clock exit $LASTEXITCODE"
