"""Inventory of the Vulkan API for the Unison mirroring generator."""
import os, re, sys, glob
import xml.etree.ElementTree as ET


def _is_vk(e):
    """vk.xml marks Vulkan entries api="vulkan" or a list such as "vulkan,vulkanbase"."""
    a = e.get("api")
    return a is None or "vulkan" in a.split(",")

VKXML = os.path.join(os.environ["VULKAN_SDK"], "share", "vulkan", "registry", "vk.xml")
ASH = glob.glob(os.path.expanduser(r"~/.cargo/registry/src/*/ash-0.38.0+1.3.281/src/vk"))[0]

root = ET.parse(VKXML).getroot()
ash_src = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ASH, "*.rs")))
ash_pfn = set(re.findall(r"pub type PFN_(vk\w+)\s*=", ash_src))

# Handles: dispatchable or not.
handles = {}
for t in root.iter("type"):
    if t.get("category") == "handle":
        name = t.get("name") or (t.find("name").text if t.find("name") is not None else None)
        if name is None:
            continue
        kind = t.find("type").text if t.find("type") is not None else None
        handles[name] = kind  # VK_DEFINE_HANDLE = dispatchable
dispatchable = {n for n, k in handles.items() if k == "VK_DEFINE_HANDLE"}
nondispatch = {n for n, k in handles.items() if k == "VK_DEFINE_NON_DISPATCHABLE_HANDLE"}

# Structs and which contain handles (directly or via nested structs / pNext).
structs = {}
for t in root.iter("type"):
    if t.get("category") in ("struct", "union"):
        members = []
        for m in t.findall("member"):
            mt = m.find("type").text
            mn = m.find("name").text
            members.append((mt, mn, "".join(m.itertext())))
        structs[t.get("name")] = members
def has_handle(s, seen=None):
    seen = seen or set()
    if s in seen or s not in structs: return False
    seen.add(s)
    return any(mt in nondispatch or (mt in structs and has_handle(mt, seen)) for mt, _, _ in structs[s])
handle_structs = {s for s in structs if has_handle(s)}

# Commands (with aliases resolved).
cmds = {}
aliases = {}
for c in root.find("commands"):
    if c.get("alias"):
        aliases[c.get("name")] = c.get("alias"); continue
    proto = c.find("proto")
    name = proto.find("name").text
    params = [(p.find("type").text, p.find("name").text, "".join(p.itertext())) for p in c.findall("param") if _is_vk(p)]
    cmds[name] = params
for a, b in aliases.items():
    cmds[a] = cmds.get(b, [])

def level(params):
    first = params[0][0] if params else None
    if first in ("VkDevice", "VkQueue", "VkCommandBuffer"): return "device"
    if first in ("VkInstance", "VkPhysicalDevice"): return "instance"
    return "global"

dev = {n: p for n, p in cmds.items() if level(p) == "device"}
in_ash = {n for n in dev if n in ash_pfn}
cmd_buf = [n for n in in_ash if n.startswith("vkCmd")]
creates = [n for n in in_ash if re.match(r"vk(Create|Allocate)", n)]
destroys = [n for n in in_ash if re.match(r"vk(Destroy|Free)", n)]
translating = [n for n in in_ash if any(pt in nondispatch or pt in handle_structs for pt, _, _ in dev[n][1:])]
print(f"vk.xml: {len(cmds)} commands, {len(structs)} structs, {len(handles)} handle types ({len(nondispatch)} non-dispatchable)")
print(f"device-level commands: {len(dev)}, of which in ash 0.38: {len(in_ash)}")
print(f"  vkCmd*: {len(cmd_buf)}, create/allocate: {len(creates)}, destroy/free: {len(destroys)}")
print(f"  need handle translation (handle params or handle-carrying structs): {len(translating)}")
print(f"structs carrying handles (directly or nested): {len(handle_structs)}")
