"""Print the call stack of every thread of a running process (x64).

Usage: python stacks.py <process name> [symbol path] [max frames]

Each thread is suspended only while its stack is walked, then resumed.
Uses dbghelp (StackWalk64 + SymFromAddr); our layer's PDB is found next to
its DLL or on the symbol path. For hangs: shows who waits on what.
"""
import ctypes
import ctypes.wintypes as w
import subprocess
import sys

name = sys.argv[1]
sympath = sys.argv[2] if len(sys.argv) > 2 else None
maxf = int(sys.argv[3]) if len(sys.argv) > 3 else 24
pid = int(subprocess.check_output(['powershell', '-NoProfile', '-Command', f'(Get-Process {name.removesuffix(".exe")}).Id']).split()[0])

k = ctypes.WinDLL('kernel32', use_last_error=True)
d = ctypes.WinDLL('dbghelp', use_last_error=True)
k.OpenProcess.restype = w.HANDLE
k.OpenThread.restype = w.HANDLE
k.CreateToolhelp32Snapshot.restype = w.HANDLE

class THREADENTRY32(ctypes.Structure):
    _fields_ = [('dwSize', w.DWORD), ('cntUsage', w.DWORD), ('th32ThreadID', w.DWORD), ('th32OwnerProcessID', w.DWORD),
                ('tpBasePri', w.LONG), ('tpDeltaPri', w.LONG), ('dwFlags', w.DWORD)]

# x64 CONTEXT: 1232 bytes, 16-byte aligned; offsets of the registers we need.
CONTEXT_SIZE = 1232
CONTEXT_FULL = 0x10000B  # AMD64 | CONTROL | INTEGER | FLOATING_POINT
OFF_FLAGS, OFF_RSP, OFF_RBP, OFF_RIP = 0x30, 0x98, 0xA0, 0xF8

class ADDRESS64(ctypes.Structure):
    _fields_ = [('Offset', ctypes.c_uint64), ('Segment', w.WORD), ('Mode', ctypes.c_int)]

class KDHELP64(ctypes.Structure):
    _fields_ = [('f', ctypes.c_uint64 * 20)]

class STACKFRAME64(ctypes.Structure):
    _fields_ = [('AddrPC', ADDRESS64), ('AddrReturn', ADDRESS64), ('AddrFrame', ADDRESS64), ('AddrStack', ADDRESS64),
                ('AddrBStore', ADDRESS64), ('FuncTableEntry', ctypes.c_void_p), ('Params', ctypes.c_uint64 * 4),
                ('Far', w.BOOL), ('Virtual', w.BOOL), ('Reserved', ctypes.c_uint64 * 3), ('KdHelp', KDHELP64)]

class SYMBOL_INFO(ctypes.Structure):
    _fields_ = [('SizeOfStruct', w.ULONG), ('TypeIndex', w.ULONG), ('Reserved', ctypes.c_uint64 * 2), ('Index', w.ULONG),
                ('Size', w.ULONG), ('ModBase', ctypes.c_uint64), ('Flags', w.ULONG), ('Value', ctypes.c_uint64),
                ('Address', ctypes.c_uint64), ('Register', w.ULONG), ('Scope', w.ULONG), ('Tag', w.ULONG),
                ('NameLen', w.ULONG), ('MaxNameLen', w.ULONG), ('Name', ctypes.c_char * 512)]

d.SymInitialize.argtypes = [w.HANDLE, ctypes.c_char_p, w.BOOL]
d.SymFunctionTableAccess64.argtypes = [w.HANDLE, ctypes.c_uint64]
d.SymFunctionTableAccess64.restype = ctypes.c_void_p
d.SymGetModuleBase64.argtypes = [w.HANDLE, ctypes.c_uint64]
d.SymGetModuleBase64.restype = ctypes.c_uint64
d.StackWalk64.argtypes = [w.DWORD, w.HANDLE, w.HANDLE, ctypes.POINTER(STACKFRAME64), ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
d.SymFromAddr.argtypes = [w.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SYMBOL_INFO)]
d.SymGetModuleInfo64.argtypes = [w.HANDLE, ctypes.c_uint64, ctypes.c_void_p]
d.SymSetOptions(0x2 | 0x4 | 0x10)  # UNDNAME | DEFERRED_LOADS | LOAD_LINES

hp = k.OpenProcess(0x1F0FFF, False, pid)
if not hp:
    sys.exit(f'OpenProcess failed: {ctypes.get_last_error()}')
d.SymInitialize(hp, sympath.encode() if sympath else None, True)

snap = k.CreateToolhelp32Snapshot(0x4, 0)
te = THREADENTRY32()
te.dwSize = ctypes.sizeof(te)
tids = []
ok = k.Thread32First(snap, ctypes.byref(te))
while ok:
    if te.th32OwnerProcessID == pid:
        tids.append(te.th32ThreadID)
    ok = k.Thread32Next(snap, ctypes.byref(te))

mod_name_buf = {}

def module_of(addr):
    base = d.SymGetModuleBase64(hp, addr)
    if not base:
        return '?'
    if base not in mod_name_buf:
        buf = ctypes.create_unicode_buffer(260)
        ps = ctypes.WinDLL('psapi')
        ps.GetModuleBaseNameW.argtypes = [w.HANDLE, ctypes.c_void_p, ctypes.c_wchar_p, w.DWORD]
        ps.GetModuleBaseNameW(hp, ctypes.c_void_p(base), buf, 260)
        mod_name_buf[base] = buf.value or hex(base)
    return mod_name_buf[base]

def sym(addr):
    si = SYMBOL_INFO()
    si.SizeOfStruct = 88
    si.MaxNameLen = 500
    disp = ctypes.c_uint64()
    m = module_of(addr)
    if d.SymFromAddr(hp, addr, ctypes.byref(disp), ctypes.byref(si)):
        return f'{m}!{si.Name.decode(errors="replace")}+{disp.value:#x}'
    return f'{m}+{addr:#x}'

for tid in tids:
    ht = k.OpenThread(0x1FFFFF, False, tid)
    if not ht:
        continue
    k.SuspendThread(ht)
    raw = ctypes.create_string_buffer(CONTEXT_SIZE + 16)
    off = (16 - ctypes.addressof(raw) % 16) % 16
    ctx = ctypes.c_void_p(ctypes.addressof(raw) + off)
    ctypes.c_uint32.from_address(ctx.value + OFF_FLAGS).value = CONTEXT_FULL
    frames = []
    if k.GetThreadContext(ht, ctx):
        sf = STACKFRAME64()
        sf.AddrPC.Offset = ctypes.c_uint64.from_address(ctx.value + OFF_RIP).value
        sf.AddrStack.Offset = ctypes.c_uint64.from_address(ctx.value + OFF_RSP).value
        sf.AddrFrame.Offset = ctypes.c_uint64.from_address(ctx.value + OFF_RBP).value
        for a in (sf.AddrPC, sf.AddrStack, sf.AddrFrame):
            a.Mode = 3  # flat
        fta = ctypes.cast(d.SymFunctionTableAccess64, ctypes.c_void_p)
        gmb = ctypes.cast(d.SymGetModuleBase64, ctypes.c_void_p)
        for _ in range(maxf):
            if not d.StackWalk64(0x8664, hp, ht, ctypes.byref(sf), ctx, None, fta, gmb, None) or sf.AddrPC.Offset == 0:
                break
            frames.append(sym(sf.AddrPC.Offset))
    k.ResumeThread(ht)
    k.CloseHandle(ht)
    print(f'--- thread {tid}')
    for f in frames:
        print('   ', f)
