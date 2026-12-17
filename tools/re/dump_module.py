"""Dump a running process's main module image (decrypted in memory) to a file.
Usage: python dump_module.py <process name> <out file>"""
import ctypes, ctypes.wintypes as w, sys, subprocess
name, out = sys.argv[1], sys.argv[2]
pid = int(subprocess.check_output(['powershell', '-NoProfile', '-Command', f'(Get-Process {name.removesuffix(".exe")}).Id']).split()[0])
k = ctypes.WinDLL('kernel32', use_last_error=True); ps = ctypes.WinDLL('psapi')
k.OpenProcess.restype = w.HANDLE
k.ReadProcessMemory.argtypes = [w.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
ps.EnumProcessModulesEx.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD), w.DWORD]
ps.GetModuleInformation.argtypes = [w.HANDLE, w.HMODULE, ctypes.c_void_p, w.DWORD]
h = k.OpenProcess(0x0410, False, pid)  # QUERY_INFORMATION | VM_READ
mods = (w.HMODULE * 1)(); need = w.DWORD()
ps.EnumProcessModulesEx(h, mods, ctypes.sizeof(mods), ctypes.byref(need), 3)
class MI(ctypes.Structure): _fields_ = [('base', ctypes.c_void_p), ('size', w.DWORD), ('entry', ctypes.c_void_p)]
mi = MI(); ps.GetModuleInformation(h, mods[0], ctypes.byref(mi), ctypes.sizeof(mi))
buf = bytearray(mi.size); page = 0x1000
for off in range(0, mi.size, page):
    b = (ctypes.c_char * page)(); n = ctypes.c_size_t()
    if k.ReadProcessMemory(h, ctypes.c_void_p(mi.base + off), b, page, ctypes.byref(n)):
        buf[off:off + page] = b.raw
open(out, 'wb').write(buf)
print(f'pid {pid} base {mi.base:#x} size {mi.size:#x} -> {out}')
