"""Write a minidump (thread stacks + memory) of a running process.
Usage: python minidump.py <process name> <out.dmp>"""
import ctypes, ctypes.wintypes as w, sys, subprocess
name, out = sys.argv[1], sys.argv[2]
pid = int(subprocess.check_output(['powershell', '-NoProfile', '-Command', f'(Get-Process {name.removesuffix(".exe")}).Id']).split()[0])
k = ctypes.WinDLL('kernel32', use_last_error=True); dbg = ctypes.WinDLL('dbghelp', use_last_error=True)
k.OpenProcess.restype = w.HANDLE
k.CreateFileW.restype = w.HANDLE
dbg.MiniDumpWriteDump.argtypes = [w.HANDLE, w.DWORD, w.HANDLE, w.DWORD, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = k.OpenProcess(0x0410 | 0x0040, False, pid)  # QUERY_INFORMATION | VM_READ | DUP_HANDLE
f = k.CreateFileW(out, 0x40000000, 0, None, 2, 0x80, None)
ok = dbg.MiniDumpWriteDump(h, pid, f, 0x1 | 0x4 | 0x800, None, None, None)  # WithDataSegs | WithHandleData | WithThreadInfo
k.CloseHandle(f)
print('ok' if ok else f'failed {ctypes.get_last_error()}', pid, out)
