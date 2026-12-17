"""Print each L3 cache's size and logical-processor mask (finds the X3D V-Cache die)."""
import ctypes, ctypes.wintypes as w
k = ctypes.WinDLL('kernel32')
n = w.DWORD(0)
k.GetLogicalProcessorInformationEx(2, None, ctypes.byref(n))  # RelationCache
buf = ctypes.create_string_buffer(n.value)
k.GetLogicalProcessorInformationEx(2, buf, ctypes.byref(n))
off = 0
while off < n.value:
    rel, size = ctypes.c_uint32.from_buffer(buf, off).value, ctypes.c_uint32.from_buffer(buf, off + 4).value
    level = buf.raw[off + 8]
    cache_size = ctypes.c_uint32.from_buffer(buf, off + 12).value
    mask = ctypes.c_uint64.from_buffer(buf, off + 8 + 32).value
    if level == 3:
        print(f'L3 {cache_size // (1024*1024)} MB, logical processors mask {mask:#x}')
    off += size
