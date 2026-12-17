# Keyboard and mouse input for the bench (Windows SendInput, scancodes:
# games read scancodes, not virtual keys). Dot-source this file.
if (-not ("UnisonInput" -as [type])) {
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class UnisonInput {
    [StructLayout(LayoutKind.Sequential)] struct MOUSEINPUT { public int dx, dy; public uint data, flags, time; public IntPtr extra; }
    [StructLayout(LayoutKind.Sequential)] struct KEYBDINPUT { public ushort vk, scan; public uint flags, time; public IntPtr extra; }
    [StructLayout(LayoutKind.Explicit)] struct UNION { [FieldOffset(0)] public MOUSEINPUT mi; [FieldOffset(0)] public KEYBDINPUT ki; }
    [StructLayout(LayoutKind.Sequential)] struct INPUT { public uint type; public UNION u; }
    [DllImport("user32.dll")] static extern uint SendInput(uint n, INPUT[] inputs, int size);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
    const uint KEYEVENTF_KEYUP = 2, KEYEVENTF_SCANCODE = 8, MOUSEEVENTF_MOVE = 1;
    public static void Key(ushort scan, bool up) {
        var i = new INPUT[1];
        i[0].type = 1;
        i[0].u.ki.scan = scan;
        i[0].u.ki.flags = KEYEVENTF_SCANCODE | (up ? KEYEVENTF_KEYUP : 0);
        SendInput(1, i, Marshal.SizeOf(typeof(INPUT)));
    }
    public static void Move(int dx, int dy) {
        var i = new INPUT[1];
        i[0].type = 0;
        i[0].u.mi.dx = dx; i[0].u.mi.dy = dy;
        i[0].u.mi.flags = MOUSEEVENTF_MOVE;
        SendInput(1, i, Marshal.SizeOf(typeof(INPUT)));
    }
    // Windows lets a process bring a window to the front after a key event.
    public static bool Front(IntPtr h) {
        keybd_event(0x12, 0, 0, UIntPtr.Zero);
        keybd_event(0x12, 0, 2, UIntPtr.Zero);
        ShowWindow(h, 9);
        return SetForegroundWindow(h);
    }
}
'@
}

$Scan = @{ Enter = 0x1C; Esc = 0x01; W = 0x11; A = 0x1E; S = 0x1F; D = 0x20; Space = 0x39 }

function Get-MetroWindow {
    $p = Get-Process metro -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($p -and $p.MainWindowHandle -ne 0) { return $p.MainWindowHandle }
    return [IntPtr]::Zero
}

# Input only goes to Metro: if it is not in front, bring it there first.
function Assert-MetroFront {
    $h = Get-MetroWindow
    if ($h -eq [IntPtr]::Zero) { throw "Metro has no window" }
    if ([UnisonInput]::GetForegroundWindow() -ne $h) {
        [void][UnisonInput]::Front($h)
        Start-Sleep -Milliseconds 400
    }
    return ([UnisonInput]::GetForegroundWindow() -eq $h)
}

function Send-Key([string]$Name, [int]$HoldMs = 80) {
    if (-not (Assert-MetroFront)) { Write-Host "  (Metro not in front; key $Name not sent)"; return }
    [UnisonInput]::Key($Scan[$Name], $false)
    Start-Sleep -Milliseconds $HoldMs
    [UnisonInput]::Key($Scan[$Name], $true)
}

# Turn the view: total dx pixels over ms milliseconds.
function Send-Look([int]$Dx, [int]$Ms) {
    if (-not (Assert-MetroFront)) { return }
    $steps = [Math]::Max(1, [int]($Ms / 16))
    for ($i = 0; $i -lt $steps; $i++) { [UnisonInput]::Move([int]($Dx / $steps), 0); Start-Sleep -Milliseconds 16 }
}
