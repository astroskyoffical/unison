"""Generate the Unison mirroring layer code from vk.xml + ash 0.38 sources.

Outputs (Rust, into crates/unison-layer/src/gen/):
  fns.rs        DeviceFns: every device-level function ash 0.38 knows.
  translate.rs  tr_<struct>(): copy a struct, swap every handle for the
                twin's handle (arrays, nested structs and pNext chains too).
  hooks.rs      hook_<command>(): forward to the game's GPU, then mirror the
                call on the twin GPU with translated handles; plus
                `lookup()` mapping a command name to its hook.

The exact Rust signatures and field names come from ash's own sources, so
nothing is guessed; vk.xml supplies what ash does not encode: which
parameters are handles, array lengths, outputs and pNext extension structs.
Commands in SPECIAL are hand-written in twin.rs and skipped here.
"""
import glob, os, re, sys
import xml.etree.ElementTree as ET


def _is_vk(e):
    """vk.xml marks Vulkan entries api="vulkan" or a list such as "vulkan,vulkanbase"."""
    a = e.get("api")
    return a is None or "vulkan" in a.split(",")

VKXML = os.path.join(os.environ["VULKAN_SDK"], "share", "vulkan", "registry", "vk.xml")
ASH = glob.glob(os.path.expanduser(r"~/.cargo/registry/src/*/ash-0.38.0+1.3.281/src/vk"))[0]
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "unison-layer", "src", "gen")

# Commands whose mirroring needs real thought: memory, addresses, sync,
# swapchain, queues, command buffers, device lifetime. See twin.rs.
SPECIAL = {
    "vkGetDeviceProcAddr", "vkDestroyDevice", "vkGetDeviceQueue", "vkGetDeviceQueue2",
    "vkAllocateMemory", "vkFreeMemory", "vkMapMemory", "vkUnmapMemory", "vkMapMemory2KHR", "vkUnmapMemory2KHR",
    "vkFlushMappedMemoryRanges", "vkInvalidateMappedMemoryRanges",
    "vkBindBufferMemory", "vkBindImageMemory", "vkBindBufferMemory2", "vkBindImageMemory2",
    "vkBindBufferMemory2KHR", "vkBindImageMemory2KHR", "vkBindAccelerationStructureMemoryNV",
    "vkAllocateCommandBuffers", "vkFreeCommandBuffers", "vkBeginCommandBuffer", "vkEndCommandBuffer",
    "vkResetCommandBuffer", "vkCmdExecuteCommands",
    "vkQueueSubmit", "vkQueueSubmit2", "vkQueueSubmit2KHR", "vkQueueWaitIdle", "vkQueueBindSparse",
    "vkQueuePresentKHR", "vkDeviceWaitIdle",
    "vkCreateSwapchainKHR", "vkDestroySwapchainKHR", "vkGetSwapchainImagesKHR", "vkAcquireNextImageKHR",
    "vkAcquireNextImage2KHR", "vkCreateSharedSwapchainsKHR",
    "vkWaitForFences", "vkResetFences", "vkGetFenceStatus", "vkWaitSemaphores", "vkWaitSemaphoresKHR",
    "vkSignalSemaphore", "vkSignalSemaphoreKHR", "vkGetSemaphoreCounterValue", "vkGetSemaphoreCounterValueKHR",
    "vkGetBufferDeviceAddress", "vkGetBufferDeviceAddressKHR", "vkGetBufferDeviceAddressEXT",
    "vkGetAccelerationStructureDeviceAddressKHR",
    "vkCmdBuildAccelerationStructuresKHR", "vkCmdBuildAccelerationStructuresIndirectKHR",
    "vkBuildAccelerationStructuresKHR",
    "vkCreateRayTracingPipelinesKHR", "vkGetRayTracingShaderGroupHandlesKHR",
    "vkCmdTraceRaysKHR", "vkCmdTraceRaysIndirectKHR", "vkCmdTraceRaysIndirect2KHR",
    "vkGetQueryPoolResults", "vkGetEventStatus",
}

def snake_ok(s):
    return s

root = ET.parse(VKXML).getroot()

# ---- vk.xml model -----------------------------------------------------------
handles, dispatchable = set(), set()
for t in root.iter("type"):
    if t.get("category") == "handle" and t.find("name") is not None:
        n = t.find("name").text
        if t.find("type").text == "VK_DEFINE_HANDLE":
            dispatchable.add(n)
        else:
            handles.add(n)

class Member:
    def __init__(self, el):
        self.type = el.find("type").text
        self.name = el.find("name").text
        text = "".join(el.itertext())
        self.ptr = text.count("*")
        self.const = text.strip().startswith("const")
        self.len = el.get("len")
        self.values = el.get("values")
        self.fixed = re.search(r"\[(\w+)\]", text)

structs, unions, stype_of, extends = {}, set(), {}, {}
for t in root.iter("type"):
    cat = t.get("category")
    if cat in ("struct", "union"):
        n = t.get("name")
        if t.get("alias"):
            continue
        structs[n] = [Member(m) for m in t.findall("member") if _is_vk(m)]
        if cat == "union":
            unions.add(n)
        for m in structs[n]:
            if m.name == "sType" and m.values:
                stype_of[n] = m.values

memo = {}
QF = ("queueFamilyIndex", "srcQueueFamilyIndex", "dstQueueFamilyIndex", "pQueueFamilyIndices")
def carries(s, seen=()):
    if s in memo:
        return memo[s]
    if s not in structs or s in seen or s in unions:
        return False
    r = False
    for m in structs[s]:
        if m.name in QF and s not in ("VkDeviceQueueCreateInfo", "VkDeviceQueueInfo2", "VkQueueFamilyProperties"):
            r = True
        if m.type in handles and not m.fixed:
            r = True
        elif m.type in structs and m.type not in unions and carries(m.type, seen + (s,)):
            r = True
    memo[s] = r
    return r

cmds, aliases = {}, {}
for c in root.find("commands"):
    if c.get("alias"):
        aliases[c.get("name")] = c.get("alias")
        continue
    if not _is_vk(c):
        continue
    name = c.find("proto").find("name").text
    cmds[name] = [Member(p) for p in c.findall("param") if _is_vk(p)]
for a, b in aliases.items():
    if b in cmds:
        cmds[a] = cmds[b]

# ---- ash model ----------------------------------------------------------------
ash_src = {f: open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ASH, "*.rs"))}
allsrc = "\n".join(ash_src.values())

pfn = {}
for m in re.finditer(r"pub type PFN_(vk\w+)\s*=\s*unsafe extern \"system\" fn\((.*?)\)(\s*->\s*([\w:<>]+))?;", allsrc, re.S):
    params = []
    body = m.group(2).strip().rstrip(",")
    depth, cur = 0, ""
    for ch in body:
        if ch in "<([": depth += 1
        if ch in ">)]": depth -= 1
        if ch == "," and depth == 0:
            params.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        params.append(cur.strip())
    parsed = []
    for p in params:
        n, ty = p.split(":", 1)
        parsed.append((n.strip(), ty.strip()))
    pfn[m.group(1)] = (parsed, (m.group(4) or "").strip())

ash_structs = {}
for m in re.finditer(r"pub (?:struct|union) (\w+)(<'a>)?\s*\{(.*?)\n\}", allsrc, re.S):
    fields = re.findall(r"pub (\w+):\s*([^,\n]+),", m.group(3))
    ash_structs[m.group(1)] = (bool(m.group(2)), fields)
ash_stypes = set(re.findall(r"pub const (\w+): Self = Self\(-?[\d_]+\);", allsrc))

# Structure types promoted to core (for example in Vulkan 1.4) keep their old
# KHR/EXT names as aliases in vk.xml; ash 0.38 may only know an old name.
stype_alias = {}
for e in root.iter("enum"):
    if e.get("alias") and (e.get("name") or "").startswith("VK_STRUCTURE_TYPE_"):
        stype_alias.setdefault(e.get("alias"), []).append(e.get("name"))

def ash_stype(st):
    """ash 0.38's constant name for a vk.xml VK_STRUCTURE_TYPE_*, or None."""
    for cand in [st] + stype_alias.get(st, []):
        n = cand.replace("VK_STRUCTURE_TYPE_", "")
        if n in ash_stypes:
            return n
    return None

type_alias = {}
for t in root.iter("type"):
    if t.get("alias") and t.get("name"):
        type_alias.setdefault(t.get("alias"), []).append(t.get("name"))

def ash_name(vkname):
    """ash's name for a vk.xml type: the type itself, or one of its aliases
    when ash 0.38 only knows the older (for example KHR) name."""
    base = vkname[2:] if vkname.startswith("Vk") else vkname
    if base in ash_structs or vkname not in type_alias:
        return base
    for a in type_alias[vkname]:
        if a[2:] in ash_structs:
            return a[2:]
    return base

def ty(vkname):
    n = ash_name(vkname)
    lt = ash_structs.get(n, (False,))[0]
    return f"vk::{n}<'static>" if lt else f"vk::{n}"

def tyl(vkname):
    """Type with the generic lifetime 'a when ash gives it one."""
    n = ash_name(vkname)
    lt = ash_structs.get(n, (False,))[0]
    return f"vk::{n}<'a>" if lt else f"vk::{n}"

def field_names(s):
    """vk.xml members -> ash field names, aligned by position."""
    a = ash_structs.get(ash_name(s))
    if a is None:
        return None
    fields = [f for f, _ in a[1] if f != "_marker"]
    mem = structs[s]
    if len(fields) != len(mem):
        return None
    return fields

# ---- translate.rs ---------------------------------------------------------------
out_tr = ["// Generated by tools/vkgen/gen.py. Do not edit.",
          "#![allow(clippy::all, unused_unsafe, unused_variables, dead_code, non_snake_case)]",
          "use ash::vk;", "use ash::vk::Handle;", "use crate::twin::{Arena, Map};", ""]
translatable = {}
for s in sorted(structs):
    if not carries(s):
        continue
    fn = field_names(s)
    if fn is None:
        continue
    translatable[s] = fn

def count_expr(c, m, fn_idx):
    """Rust expression for the length of array member m inside struct copy `c`."""
    if not m.len:
        return None
    ln = m.len.split(",")[0]
    names = [x.name for x in structs_cur]
    if ln in names:
        return f"(c.{fn_idx[ln]} as usize)"
    return None

body_tr = []
for s, fns in translatable.items():
    global structs_cur
    structs_cur = structs[s]
    fn_idx = {m.name: f for m, f in zip(structs[s], fns)}
    lines = []
    names_here = [x.name for x in structs[s]]
    if "sharingMode" in names_here and "pQueueFamilyIndices" in names_here:
        sm, cnt, arr = fn_idx["sharingMode"], fn_idx.get("queueFamilyIndexCount"), fn_idx["pQueueFamilyIndices"]
        lines.append(f"    if c.{sm} == vk::SharingMode::CONCURRENT {{ c.{sm} = vk::SharingMode::EXCLUSIVE; c.{arr} = std::ptr::null(); " + (f"c.{cnt} = 0; " if cnt else "") + "}")
    for m, f in zip(structs[s], fns):
        if m.name in ("queueFamilyIndex", "srcQueueFamilyIndex", "dstQueueFamilyIndex") and m.ptr == 0:
            lines.append(f"    c.{f} = map.qf(c.{f});")
            continue
        if m.name == "pNext":
            lines.append(f"    c.{f} = crate::gen::translate::tr_chain(map, ar, c.{f} as *const std::ffi::c_void) as _;")
        elif m.type in handles and m.ptr == 0 and not m.fixed:
            lines.append(f"    c.{f} = map.get(c.{f});")
        elif m.type in handles and m.ptr == 1 and m.const:
            cnt = count_expr(None, m, fn_idx)
            if cnt:
                lines.append(f"    if !c.{f}.is_null() {{ c.{f} = ar.map_handles(c.{f}, {cnt}, map); }}")
        elif m.type in translatable and m.ptr == 0 and not m.fixed:
            lines.append(f"    tr_in_{m.type}(map, ar, &mut c.{f});")
        elif m.type in translatable and m.ptr == 1 and m.const:
            cnt = count_expr(None, m, fn_idx)
            if cnt:
                lines.append(f"    if !c.{f}.is_null() {{ c.{f} = tr_slice_{m.type}(map, ar, c.{f}, {cnt}); }}")
            else:
                lines.append(f"    if !c.{f}.is_null() {{ c.{f} = tr_{m.type}(map, ar, c.{f}); }}")
        elif m.ptr == 1 and m.const and m.type not in handles:
            # Data that needs no translation. Copying pass (async replay):
            # deep-copy it too, or the worker would read the game's memory
            # after the call returned (measured: a stale pRegions spun the
            # driver forever).
            cnt = count_expr(None, m, fn_idx)
            if m.type == "char":
                lines.append(f"    if map.deep() && !c.{f}.is_null() {{ let b = std::ffi::CStr::from_ptr(c.{f}).to_bytes_with_nul(); c.{f} = ar.copy_slice(b.as_ptr(), b.len()).as_ptr() as _; }}")
            elif m.type == "void":
                if cnt:
                    lines.append(f"    if map.deep() && !c.{f}.is_null() {{ c.{f} = ar.copy_slice(c.{f} as *const u8, {cnt}).as_ptr() as _; }}")
            elif cnt:
                if m.type in structs and any(x.name == "pNext" for x in structs[m.type]):
                    lines.append(f"    if map.deep() && !c.{f}.is_null() && {cnt} > 0 {{ let v = ar.copy_slice(c.{f}, {cnt}); for e in v.iter_mut() {{ e.p_next = crate::gen::translate::tr_chain(map, ar, e.p_next as *const std::ffi::c_void) as _; }} c.{f} = v.as_ptr(); }}")
                else:
                    lines.append(f"    if map.deep() && !c.{f}.is_null() && {cnt} > 0 {{ c.{f} = ar.copy_slice(c.{f}, {cnt}).as_ptr(); }}")
            elif not m.len:
                if m.type in structs and any(x.name == "pNext" for x in structs[m.type]):
                    lines.append(f"    if map.deep() && !c.{f}.is_null() {{ let e = ar.copy(c.{f}); e.p_next = crate::gen::translate::tr_chain(map, ar, e.p_next as *const std::ffi::c_void) as _; c.{f} = e; }}")
                else:
                    lines.append(f"    if map.deep() && !c.{f}.is_null() {{ c.{f} = ar.copy(c.{f}); }}")
    T = tyl(s)
    body_tr.append(f"pub unsafe fn tr_in_{s}<'a>(map: &Map, ar: &mut Arena, c: &mut {T}) {{")
    body_tr += lines
    body_tr.append("}")
    body_tr.append(f"pub unsafe fn tr_{s}<'a>(map: &Map, ar: &mut Arena, s: *const {T}) -> *const {T} {{")
    body_tr.append("    if s.is_null() { return s; }")
    body_tr.append(f"    let c: &mut {T} = ar.copy(s);")
    body_tr.append(f"    tr_in_{s}(map, ar, c);")
    body_tr.append("    c")
    body_tr.append("}")
    body_tr.append(f"pub unsafe fn tr_slice_{s}<'a>(map: &Map, ar: &mut Arena, s: *const {T}, n: usize) -> *const {T} {{")
    body_tr.append("    if s.is_null() || n == 0 { return s; }")
    body_tr.append(f"    let v: &mut [{T}] = ar.copy_slice(s, n);")
    body_tr.append(f"    for c in v.iter_mut() {{ tr_in_{s}(map, ar, c); }}")
    body_tr.append("    v.as_ptr()")
    body_tr.append("}")

# pNext chain: copy every element (size by sType), translate the ones that carry handles.
chain = ["/// Copy a pNext chain for the twin GPU; elements that carry handles are",
         "/// translated. Elements ash 0.38 does not know (the loader's own link",
         "/// structures, newer extensions) are dropped: the twin cannot use them.",
         "pub unsafe fn tr_chain(map: &Map, ar: &mut Arena, p: *const std::ffi::c_void) -> *const std::ffi::c_void {",
         "    if p.is_null() { return p; }",
         "    let base = p as *const vk::BaseInStructure<'static>;",
         "    let next = tr_chain(map, ar, (*base).p_next as *const std::ffi::c_void);",
         "    let st = (*base).s_type;",
         "    let out: *mut vk::BaseOutStructure<'static> = match st {"]
for s, st in sorted(stype_of.items()):
    stn = ash_stype(st)
    if stn is None or ash_name(s) not in ash_structs or s in unions:
        continue
    T = ty(s)
    if s in translatable:
        chain.append(f"        vk::StructureType::{stn} => {{ let c: &mut {T} = ar.copy(p as *const {T}); tr_in_{s}(map, ar, c); c as *mut {T} as *mut _ }}")
    else:
        chain.append(f"        vk::StructureType::{stn} => ar.copy(p as *const {T}) as *mut {T} as *mut _,")
chain += ["        _ => return next,",
          "    };",
          "    (*out).p_next = next as *mut _;",
          "    out as *const std::ffi::c_void",
          "}"]
sizes = ["/// Size in bytes of the struct with this sType (0 when ash 0.38 does not know it).",
         "pub fn struct_size(st: vk::StructureType) -> usize {",
         "    match st {"]
for s_, st in sorted(stype_of.items()):
    stn = ash_stype(st)
    if stn is None or ash_name(s_) not in ash_structs or s_ in unions:
        continue
    sizes.append(f"        vk::StructureType::{stn} => std::mem::size_of::<{ty(s_)}>(),")
sizes += ["        _ => 0,", "    }", "}"]
out_tr += chain + [""] + sizes + [""] + body_tr

# ---- fns.rs + hooks.rs ------------------------------------------------------------
def level(params):
    return params[0].type if params else None

dev_cmds = sorted(n for n, p in cmds.items() if level(p) in ("VkDevice", "VkQueue", "VkCommandBuffer") and n in pfn)
out_fns = ["// Generated by tools/vkgen/gen.py. Do not edit.",
           "#![allow(non_snake_case, dead_code)]",
           "use ash::vk;", "",
           "/// Every device-level function, loaded through one vkGetDeviceProcAddr.",
           "#[derive(Clone, Copy)]", "pub struct DeviceFns {"]
for n in dev_cmds:
    out_fns.append(f"    pub {n}: Option<vk::PFN_{n}>,")
out_fns += ["}", "", "impl DeviceFns {",
            "    pub unsafe fn load(gdpa: vk::PFN_vkGetDeviceProcAddr, dev: vk::Device) -> DeviceFns {",
            "        DeviceFns {"]
alias_of = {}
for a_, b_ in aliases.items():
    alias_of.setdefault(b_, []).append(a_)
for n in dev_cmds:
    tries = [n] + sorted(alias_of.get(n, []))
    expr = f"gdpa(dev, c\"{tries[0]}\".as_ptr())" + "".join(f".or_else(|| gdpa(dev, c\"{t}\".as_ptr()))" for t in tries[1:])
    out_fns.append(f"            {n}: {expr}.map(|f| std::mem::transmute(f)),")
out_fns += ["        }", "    }", "}"]


def pnext_only(t):
    """A struct whose only pointer is pNext (copyable when pNext is null)."""
    return t in structs and any(m.name == "pNext" for m in structs[t]) and not any(m.ptr and m.name != "pNext" for m in structs[t])

def has_pointers(t):
    """A struct type whose copy would still point into the game's memory."""
    return t in structs and any(m.ptr or m.name == "pNext" for m in structs[t])

CONDS = []

def copy_expr(pn, pt, m, params, vkp):
    """Expression that copies parameter pn for the async worker (into keep),
    or None when it cannot be copied safely (the hook then drains instead)."""
    names = [x.name for x in vkp]
    is_ptr = pt.strip().startswith("*") or m.ptr
    if not is_ptr:
        return pn
    if "*mut" in pt:
        return None
    def count():
        if not m.len:
            return None
        ln = m.len.split(",")[0]
        if ln not in names:
            return None
        idx = names.index(ln)
        deref = "*" if vkp[idx].ptr else ""
        return f"({deref}{params[idx][0]}) as usize"
    cnt = count()
    if m.type in handles:
        return f"keep.map_handles({pn}, {cnt}, &idm)" if cnt else None
    if m.type in translatable:
        if cnt:
            return f"tr_slice_{m.type}(&idm, &mut keep, {pn}, {cnt})"
        if m.len:
            return None
        return f"tr_{m.type}(&idm, &mut keep, {pn})"
    if m.type == "char" or (m.len and "null-terminated" in m.len):
        return None
    if pnext_only(m.type):
        # Copied with its pNext chain (the chain copier keeps every struct
        # ash knows; measured: DXVK chains VkDepthBiasRepresentationInfoEXT
        # into vkCmdSetDepthBias2EXT ~15 times a frame).
        if cnt:
            return (f"(if {pn}.is_null() || {cnt} == 0 {{ {pn} }} else {{ let v = keep.copy_slice({pn}, {cnt}); "
                    f"for e in v.iter_mut() {{ e.p_next = crate::gen::translate::tr_chain(&idm, &mut keep, e.p_next as *const std::ffi::c_void) as _; }} v.as_ptr() }})")
        if m.len:
            return None
        return (f"(if {pn}.is_null() {{ {pn} }} else {{ let c = keep.copy({pn}); "
                f"c.p_next = crate::gen::translate::tr_chain(&idm, &mut keep, c.p_next as *const std::ffi::c_void) as _; c as *const _ }})")
    if has_pointers(m.type):
        return None
    if m.type == "void":
        return f"(if {pn}.is_null() {{ {pn} }} else {{ keep.copy_slice({pn} as *const u8, {cnt}).as_ptr() as *const c_void }})" if cnt else None
    if cnt:
        return f"(if {pn}.is_null() || {cnt} == 0 {{ {pn} }} else {{ keep.copy_slice({pn}, {cnt}).as_ptr() }})"
    if m.len:
        return None
    return f"(if {pn}.is_null() {{ {pn} }} else {{ let c = keep.copy({pn}); c as *const _ }})"

def defer_cmd(n, lines, params, vkp, sig, args, first):
    """Split a command hook: the twin part becomes twin_<n>, which the hook
    either calls now or queues for the replay worker with copied data."""
    assert lines[3].startswith("    if let Some(tw) = tw {") and lines[-3] == "    }}", n
    body = lines[4:-3]
    copies = []
    ok = True
    CONDS.clear()
    for (pn, pt), m in zip(params, vkp):
        if pn == first:
            copies.append((pn, pn))
            continue
        e = copy_expr(pn, pt, m, params, vkp)
        if e is None:
            ok = False
            break
        copies.append((pn, e))
    out = lines[:3]
    out.append("    if let Some(tw) = tw {" + (f" if crate::afr::skip_twin({first}.as_raw()) {{ return; }}" if "skip_twin" in lines[3] else ""))
    cond = " && ".join(["crate::replay::deferring()"] + list(CONDS)) if ok else "crate::replay::deferring()"
    out.append(f"        if {cond} {{")
    if ok:
        out.append("            let mut keep = Arena::default();")
        out.append("            let idm = twin::Map::identity();")
        for pn, e in copies:
            out.append(f"            let c_{pn} = {e};")
        cargs = ", ".join(f"c_{pn}" for pn, _ in copies)
        out.append(f"            crate::replay::push(c_{first}.as_raw(), \"{n}\", move || {{ let _keep = keep; twin_{n}(tw, {cargs}); }});")
    else:
        out.append(f"            crate::replay::drain_at(\"{n}\");")
        out.append(f"            twin_{n}(tw, {args});")
    if ok and CONDS:
        out.append(f"        }} else if crate::replay::deferring() {{ crate::replay::drain_at(\"{n}\"); twin_{n}(tw, {args}); }} else {{ twin_{n}(tw, {args}); }}")
    else:
        out.append(f"        }} else {{ twin_{n}(tw, {args}); }}")
    out.append("    }")
    out.append(lines[-2])
    out.append("}")
    out.append("")
    out.append(f"pub unsafe fn twin_{n}(tw: &'static twin::Twin, {sig}) {{")
    out.append("    {")
    # Command translation only reads the map: a read lock, so several replay
    # workers translate at once.
    body = [b.replace("let mut map = tw.map.lock().unwrap();", "crate::replay::phase(1); let map = tw.map.read().unwrap(); crate::replay::phase(0);")
             .replace("{ let _drv = twin::timer(&twin::DRV_NS); f(", "{ drop(map); let _drv = twin::timer(&twin::DRV_NS); crate::replay::phase(2); f(") for b in body]
    out += body
    out.append("    }")
    out.append("}")
    return out

def classify(n):
    if n in SPECIAL:
        return "special"
    if n.startswith("vkCmd"):
        return "cmd"
    if re.match(r"vk(Create|Allocate)", n):
        return "create"
    if re.match(r"vk(Destroy|Free)", n):
        return "destroy"
    if re.match(r"vk(Get|Enumerate)", n):
        return "query"
    return "both"

out_hk = ["// Generated by tools/vkgen/gen.py. Do not edit.",
          "#![allow(non_snake_case, unused_variables, unused_mut, clippy::all)]",
          "use ash::vk;", "use ash::vk::*;", "use ash::vk::Handle;", "use std::ffi::{c_char, c_int, c_void};",
          "use crate::twin::{self, Arena};", "use crate::gen::translate::*;", ""]
lookup = []
stats = {}
for n in dev_cmds:
    cls = classify(n)
    stats[cls] = stats.get(cls, 0) + 1
    if cls in ("special", "query"):
        continue
    params, ret = pfn[n]
    vkp = cmds[n]
    if len(vkp) != len(params):
        stats["skipped_mismatch"] = stats.get("skipped_mismatch", 0) + 1
        continue
    sig = ", ".join(f"{pn}: {pt}" for pn, pt in params)
    rett = f" -> {ret}" if ret else ""
    args = ", ".join(pn for pn, _ in params)
    first = params[0][0]
    # Arguments for the twin call.
    targs, pre, post = [], [], []
    out_handle = None
    for (pn, pt), m in zip(params, vkp):
        if pn == first:
            targs.append("tw_first")
            continue
        if m.type in handles and m.ptr == 0:
            # Pipeline creation without a cache uses the twin's own on-disk
            # cache, so the second GPU compiles each pipeline once, ever.
            targs.append(f"twin::cache_or(tw, map.get({pn}))" if m.type == "VkPipelineCache" else f"map.get({pn})")
        elif m.type in handles and m.ptr == 1 and m.const and m.len:
            ln = m.len.split(",")[0]
            idx = [x.name for x in vkp].index(ln) if ln in [x.name for x in vkp] else None
            if idx is not None:
                cnt = params[idx][0]
                deref = "*" if vkp[idx].ptr else ""
                targs.append(f"ar.map_handles({pn}, ({deref}{cnt}) as usize, &map)")
            else:
                targs.append(pn)
        elif m.type in handles and m.ptr == 1 and not m.const:
            # Output handle(s) from a create / allocate call.
            pre.append(f"let mut tw_out_{pn} = vec![std::mem::zeroed(); {('(*' + m.len + ') as usize') if False else '64'}];")
            targs.append(f"tw_out_{pn}.as_mut_ptr()")
            out_handle = (pn, m)
        elif m.type in translatable and m.ptr == 1 and m.const:
            if m.len and m.len.split(",")[0] in [x.name for x in vkp]:
                ln = m.len.split(",")[0]
                idx = [x.name for x in vkp].index(ln)
                deref = "*" if vkp[idx].ptr else ""
                targs.append(f"tr_slice_{m.type}(&map, &mut ar, {pn}, ({deref}{params[idx][0]}) as usize)")
            else:
                targs.append(f"tr_{m.type}(&map, &mut ar, {pn})")
        elif m.name == "pAllocator":
            targs.append("std::ptr::null()")
        else:
            targs.append(pn)
    if out_handle:
        pn, m = out_handle
        cnt = "1"
        if m.len:
            ln = m.len.split("::")[-1].split(",")[0]
            for (qn, _), qm in zip(params, vkp):
                if qm.name == ln:
                    cnt = f"(*{qn}) as usize" if qm.ptr else f"({qn}) as usize"
                    break
            if "->" in m.len or "." in m.len:
                # e.g. pAllocateInfo->descriptorSetCount
                info, fld = re.split(r"->|\.", m.len)
                src = [qn for (qn, _), qm in zip(params, vkp) if qm.name == info]
                if src:
                    fs = field_names(next(qm.type for qm in vkp if qm.name == info))
                    mem = structs[next(qm.type for qm in vkp if qm.name == info)]
                    fname = dict(zip([x.name for x in mem], fs or []))
                    if fs and fld in fname:
                        cnt = f"((*{src[0]}).{fname[fld]}) as usize"
        pre = [f"let n_out = {cnt};", f"let mut tw_out_{pn} = vec![std::mem::zeroed(); n_out.max(1)];"]
        post.append(f"for i in 0..n_out {{ map.put((*{pn}.add(i)).as_raw(), tw_out_{pn}[i].as_raw()); }}")
    is_create = cls == "create"
    is_destroy = cls == "destroy"
    destroy_unmap = []
    if is_destroy:
        # vkFree* with an array (vkFreeDescriptorSets): the array's handles go,
        # never the pool/parent named before it.
        arr = [(pn, m) for (pn, pt), m in zip(params[1:], vkp[1:]) if m.type in handles and m.ptr == 1 and m.len]
        if arr:
            pn, m = arr[0]
            cnt = dict(zip([x.name for x in vkp], [q for q, _ in params]))[m.len.split(",")[0]]
            destroy_unmap.append(f"for i in 0..({cnt}) as usize {{ map.remove((*{pn}.add(i)).as_raw()); }}")
        else:
            for (pn, pt), m in zip(params[1:], vkp[1:]):
                if m.type in handles and m.ptr == 0:
                    destroy_unmap.append(f"map.remove({pn}.as_raw());")
                    break
    first_tw = {"VkDevice": "tw.device", "VkQueue": "tw.queue(map.get_dispatch(" + first + ".as_raw()))",
                "VkCommandBuffer": "vk::CommandBuffer::from_raw(map.get_dispatch(" + first + ".as_raw()))"}[vkp[0].type]
    is_draw = n.startswith("vkCmdDraw")
    lines = [f"pub unsafe extern \"system\" fn hook_{n}({sig}){rett} {{",
             f"    let (a, tw) = twin::context({first});",
             # AFR (split lab): the GPU that does not own the frame skips draws.
             (f"    let r = if crate::afr::skip_game({first}.as_raw()) {{ }} else {{ (a.{n}.unwrap())({args}) }};" if is_draw else f"    let r = (a.{n}.unwrap())({args});")]
    ok = "r == vk::Result::SUCCESS" if ret in ("vk::Result", "Result") else "true"
    lines.append(f"    if let Some(tw) = tw {{ if {ok} {{" + (f" if crate::afr::skip_twin({first}.as_raw()) {{ return; }}" if is_draw else ""))
    if vkp[0].type == "VkCommandBuffer":
        lines.append("        let _cost = twin::timer(&twin::CMD_NS);")
    lines.append("        let mut map = tw.map.lock().unwrap();")
    lines.append("        let mut ar = Arena::default();")
    if vkp[0].type == "VkCommandBuffer":
        lines.append(f"        if map.get_dispatch({first}.as_raw()) == 0 {{ twin::count_no_cb(\"{n}\"); }} else {{ twin::count_cmd();")
    else:
        lines.append("        {")
    lines.append(f"        let tw_first = {first_tw};")
    # Handles with no twin counterpart (for example the game's memory objects,
    # which the twin replaces by its own allocations): skip the twin call.
    hchecks = [pn for (pn, pt), m in zip(params[1:], vkp[1:]) if m.type in handles and m.ptr == 0 and not is_destroy]
    if hchecks:
        cond = " && ".join(f"({h}.as_raw() == 0 || map.get({h}).as_raw() != 0)" for h in hchecks)
        lines.append(f"        if !({cond}) {{ twin::note_skip(\"{n}\"); }} else {{")
    else:
        lines.append("        {")
    lines.append("        map.clear_missing();")
    for p in pre:
        lines.append("        " + p)
    lines.append(f"        if let Some(f) = tw.fns.{n} {{")
    # Translate every argument first, then call only if every game handle
    # found its twin (a null in its place can crash the second GPU's driver).
    for i, t in enumerate(targs):
        lines.append(f"            let t{i} = {t};")
    tn = ", ".join(f"t{i}" for i in range(len(targs)))
    guard = "" if is_destroy else f"if map.missing() > 0 {{ twin::note_skip(\"{n}\"); }} else "
    if ret in ("vk::Result", "Result"):
        lines.append(f"            {guard}{{ let rb = f({tn}); if rb != vk::Result::SUCCESS {{ twin::note_mismatch(\"{n}\", rb); }} }}")
    elif ret:
        lines.append(f"            {guard}{{ let _ = f({tn}); }}")
    elif vkp[0].type == "VkCommandBuffer":
        lines.append(f"            {guard}{{ let _drv = twin::timer(&twin::DRV_NS); f({tn}); }}")
    else:
        lines.append(f"            {guard}{{ f({tn}); }}")
    lines.append("        }")
    for p in post:
        lines.append("        " + p)
    for p in destroy_unmap:
        lines.append("        " + p)
    lines.append("        }")
    lines.append("        }")
    lines.append("    }}")
    lines.append("    r" if ret else "    let _ = r;")
    lines.append("}")
    if cls == "cmd":
        lines = defer_cmd(n, lines, params, vkp, sig, args, first)
    out_hk += lines + [""]
    lookup.append(n)

out_hk += ["/// Hook for a device-level command, if it is mirrored.",
           "pub fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {",
           "    unsafe {", "        let f: *const () = match name {"]
for n in lookup:
    names = [n] + sorted(a for a, b in aliases.items() if b == n and a not in lookup)
    pat = " | ".join(f"b\"{x}\"" for x in names)
    out_hk.append(f"            {pat} => hook_{n} as *const (),")
out_hk += ["            _ => return None,", "        };",
           "        Some(std::mem::transmute::<*const (), unsafe extern \"system\" fn()>(f))", "    }", "}"]

os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "translate.rs"), "w", encoding="utf-8").write("\n".join(out_tr) + "\n")
open(os.path.join(OUT, "fns.rs"), "w", encoding="utf-8").write("\n".join(out_fns) + "\n")
open(os.path.join(OUT, "hooks.rs"), "w", encoding="utf-8").write("\n".join(out_hk) + "\n")
open(os.path.join(OUT, "mod.rs"), "w", encoding="utf-8").write("// Generated by tools/vkgen/gen.py.\npub mod fns;\npub mod hooks;\npub mod translate;\n")
print("device commands:", len(dev_cmds), "| by kind:", stats, "| hooks generated:", len(lookup), "| translatable structs:", len(translatable))
