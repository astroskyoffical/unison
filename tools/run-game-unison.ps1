# Run a Vulkan game with the Unison layer loaded for that process only.
# Nothing is installed: the layer manifest is written next to the DLL and the
# Vulkan loader is pointed at it through environment variables of the child.
param(
    [Parameter(Mandatory)] [string] $Exe,
    [string] $GameArgs = "",
    [string] $Game = "",
    [string] $Identity = "Unison (RTX 5080 + Radeon iGPU)",
    [string] $OutDir = "C:\src\unison\target\live",
    [string] $LayerDll = "C:\src\unison\target\release\VkLayer_unison.dll",
    [int] $TimeoutSec = 600
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$layerDir = Split-Path $LayerDll
$manifest = @{
    file_format_version = "1.2.0"
    layer = @{
        name = "VK_LAYER_UNISON_split"
        type = "GLOBAL"
        library_path = $LayerDll
        api_version = "1.3.0"
        implementation_version = "1"
        description = "Unison multi-GPU layer"
    }
} | ConvertTo-Json -Depth 4
[IO.File]::WriteAllText((Join-Path $layerDir "VkLayer_unison.json"), $manifest)

if (-not $Game) { $Game = [IO.Path]::GetFileNameWithoutExtension($Exe) }
$live = Join-Path $OutDir "status.json"
$trace = Join-Path $OutDir "trace.json"
Remove-Item $live, $trace -ErrorAction SilentlyContinue

$psi = New-Object System.Diagnostics.ProcessStartInfo $Exe
$psi.WorkingDirectory = Split-Path $Exe
$psi.UseShellExecute = $false
$psi.Arguments = $GameArgs
$psi.EnvironmentVariables["VK_ADD_LAYER_PATH"] = $layerDir
$psi.EnvironmentVariables["VK_INSTANCE_LAYERS"] = "VK_LAYER_UNISON_split"
$psi.EnvironmentVariables["UNISON_LIVE"] = $live
$psi.EnvironmentVariables["UNISON_TRACE_OUT"] = $trace
$psi.EnvironmentVariables["UNISON_GAME"] = $Game
$psi.EnvironmentVariables["UNISON_IDENTITY"] = $Identity
$p = [Diagnostics.Process]::Start($psi)
"started $Game, pid $($p.Id)"
if (-not $p.WaitForExit($TimeoutSec * 1000)) { "still running after $TimeoutSec s" } else { "exit code $($p.ExitCode)" }
