# Switch Metro between the owner's own settings and the GPU-max test setup.
#   -Mode gpu-max : 3440x1440 windowed, Very High, 4x SSAA (the game's max),
#                   tessellation, SSGI, motion blur high (games/metro-user.cfg.gpu-max)
#   -Mode owner   : the owner's settings (backup taken before the GPU-max test)
# Close Metro first (it writes its settings on exit).
param([Parameter(Mandatory)][ValidateSet("gpu-max", "owner")] [string]$Mode)
$cfg = "C:\Users\astro\AppData\Local\4A Games\Metro Last Light\1100001176e5619\user.cfg"
if (Get-Process metro -ErrorAction SilentlyContinue) { "Close Metro first"; exit 1 }
$src = if ($Mode -eq "gpu-max") { "C:\src\unison\games\metro-user.cfg.gpu-max" } else { "C:\src\unison\games\metro-appdata-user.cfg.before-maxgpu-20261217-172350" }
Copy-Item $src $cfg -Force
"Metro settings: $Mode"; Get-Content $cfg | Select-String '^r_res_|^r_supersample|^r_quality_level|^r_fullscreen'
