# SuperTuxKart (Vulkan) for one AI-driven profile lap, with the Unison layer.
param([int] $Laps = 1, [string] $Track = "lighthouse", [int] $TimeoutSec = 300, [string] $Size = "1600x900")
$bin = "C:\src\unison\games\stk\SuperTuxKart-1.5-win\stk-code\build-x86_64\bin"
$log = "C:\src\unison\target\stk-logs"
New-Item -ItemType Directory -Force $log | Out-Null
$args = "--render-driver=vulkan --track=$Track --profile-laps=$Laps --numkarts=4 --no-start-screen --screensize=$Size --no-sound --stdout-dir=$log --stdout=stk-unison.log"
& "$PSScriptRoot\run-game-unison.ps1" -Exe "$bin\supertuxkart.exe" -Game "SuperTuxKart" -GameArgs $args -TimeoutSec $TimeoutSec
