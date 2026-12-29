"""Hardware detection with only the Python standard library.

Works on Linux, macOS (including old Intel Macs) and Windows. Every probe is
best-effort: if something cannot be detected we fall back to safe values
instead of crashing.
"""

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import List, Optional

GB = 1024 ** 3


@dataclass
class Hardware:
    os_name: str
    os_version: str
    arch: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    cpu_flags: List[str] = field(default_factory=list)
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    gpu: str = "none"            # "vulkan"/"cuda": a graphics card that can take model layers;
                                 # "metal": Apple Silicon (always used); "none"
    gpu_name: str = ""
    gpu_vram_gb: float = 0.0
    gpu_kind: str = ""           # "discrete" (its own memory) or "integrated" (built in, shares RAM)
    gpu_offload: bool = False    # the person chose to let Tlav use the graphics card
    gpu_vram_free_gb: float = 0.0   # of the card's memory, what other programs leave now (0: not known)
    gpu_factor: float = 1.0      # how fast the card really was against the estimate (the speed test)

    @property
    def offload_capable(self) -> bool:
        """A real graphics card with enough of its own memory to hold part of a model, on a system
        Tlav has a GPU engine for (Vulkan works with NVIDIA, AMD and Intel cards)."""
        return (self.gpu in ("vulkan", "cuda") and self.gpu_kind != "integrated" and self.gpu_vram_gb >= 1.9
                and self.os_name in ("Windows", "Linux") and self.arch == "x86_64")

    @property
    def uses_gpu(self) -> bool:
        return self.gpu_offload and self.offload_capable

    @property
    def simd(self) -> str:
        """Best SIMD level the CPU offers; drives llama.cpp build flags."""
        for f in ("avx512f", "avx2", "avx", "neon"):
            if f in self.cpu_flags:
                return f
        return "baseline"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["simd"] = self.simd
        return d

    def summary(self) -> str:
        if self.gpu == "metal":
            accel = "Apple Metal (used)"
        elif self.offload_capable:
            accel = "graphics card: used" if self.gpu_offload else "graphics card: not used (tlav setup asks)"
        elif self.gpu_kind == "integrated":
            accel = "built-in graphics: not used (shares RAM, not faster than the processor)"
        else:
            accel = "CPU only"
        lines = [
            f"OS:        {self.os_name} {self.os_version} ({self.arch})",
            f"CPU:       {self.cpu_model}",
            f"Cores:     {self.physical_cores} physical / {self.logical_cores} logical",
            f"SIMD:      {self.simd.upper()}",
            f"RAM:       {self.ram_total_gb:.1f} GB total, {self.ram_available_gb:.1f} GB available",
            f"Disk free: {self.disk_free_gb:.1f} GB",
            f"GPU:       {self.gpu_name or 'n/a'} -> {accel}",
        ]
        if self.gpu_vram_gb:
            lines.append(f"VRAM:      {self.gpu_vram_gb:.1f} GB")
        return "\n".join(lines)


def _int(text: str) -> int:
    """A number from a tool's output; 0 when the answer is empty or odd (never a crash)."""
    try:
        return int(text.strip() or 0)
    except ValueError:
        return 0


def _sysfs_cores() -> int:
    """Physical cores from Linux's own topology files: also right on ARM boards (a Raspberry Pi),
    whose /proc/cpuinfo has no core ids."""
    import glob
    seen = set()
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
        try:
            pkg = open(os.path.join(d, "physical_package_id")).read().strip()
            core = open(os.path.join(d, "core_id")).read().strip()
        except OSError:
            continue
        seen.add((pkg, core))
    return len(seen)


def _run(cmd: List[str], timeout: int = 10) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- parsers
# Kept as pure functions so they can be unit-tested with captured output.

def parse_meminfo(text: str) -> tuple:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", vals.get("MemFree", 0) + vals.get("Cached", 0))
    return total / GB, avail / GB


def parse_cpuinfo(text: str) -> tuple:
    model, flags, cores = "", set(), set()
    phys_id = "0"
    for line in text.splitlines():
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key in ("model name", "Model", "Hardware") and not model:
            model = val
        elif key in ("flags", "Features"):
            flags.update(val.lower().split())
        elif key == "physical id":
            phys_id = val
        elif key == "core id":
            cores.add((phys_id, val))
    if "asimd" in flags:
        flags.add("neon")
    return model, sorted(flags), len(cores)


def parse_mac_features(text: str) -> List[str]:
    """`sysctl machdep.cpu.features machdep.cpu.leaf7_features` -> flag list."""
    flags = {f.lower().replace(".", "_") for f in text.split()}
    # sysctl names AVX as AVX1.0
    if "avx1_0" in flags:
        flags.add("avx")
    return sorted(flags)


def parse_cgroup_limit(limit: str, usage: str = "") -> Optional[tuple]:
    """A container's memory limit (cgroup v2 `memory.max` or v1 `memory.limit_in_bytes`) and what it
    already uses, in GB. None when there is no limit ("max", or v1's near-2**63 "unlimited")."""
    limit = (limit or "").strip()
    if not limit.isdigit() or int(limit) >= 1 << 60:
        return None
    used = int(usage.strip()) if (usage or "").strip().isdigit() else 0
    return int(limit) / GB, used / GB


def _without_cache(used: str, stat: str) -> str:
    """What a container uses without the files the system keeps in memory (it drops those when needed: after a
    download the whole RAM looked full)."""
    if not (used or "").strip().isdigit():
        return used
    vals = dict(re.findall(r"^(\w+) (\d+)$", stat, re.M))
    cache = sum(int(vals.get("total_" + k, vals.get(k, 0))) for k in ("inactive_file", "active_file"))
    return str(max(0, int(used) - cache))


def _cgroup_dirs(text: str) -> List[tuple]:
    """From /proc/self/cgroup: (limit file, usage file) for this process's memory group and each parent
    up to the root, for cgroup v2 ("0::/path") and v1 (a line naming the memory controller)."""
    out = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            base, lim, use = "/sys/fs/cgroup", "memory.max", "memory.current"
        elif "memory" in parts[1].split(","):
            base, lim, use = "/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        path = parts[2].strip().strip("/")
        while True:
            d = os.path.join(base, path) if path else base
            out.append((os.path.join(d, lim), os.path.join(d, use)))
            if not path:
                break
            path = os.path.dirname(path)
    return out


def _cgroup_limit() -> Optional[tuple]:
    """The tightest memory limit on this process's groups (a container, a systemd service...)."""
    try:
        with open("/proc/self/cgroup") as f:
            dirs = _cgroup_dirs(f.read())
    except OSError:
        dirs = []
    best = None
    for lim, use in dirs:
        try:
            with open(lim) as f:
                text = f.read()
        except OSError:
            continue
        try:
            with open(use) as f:
                used = f.read()
        except OSError:
            used = ""
        try:
            with open(os.path.join(os.path.dirname(use), "memory.stat")) as f:
                used = _without_cache(used, f.read())
        except OSError:
            pass
        got = parse_cgroup_limit(text, used)
        if got and (best is None or got[0] - got[1] < best[0] - best[1]):
            best = got
    return best


# ---------------------------------------------------------------- probes

def _ram() -> tuple:
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/meminfo") as f:
                total, avail = parse_meminfo(f.read())
        except OSError:
            pass
        else:
            # in a container (Docker --memory, Kubernetes) /proc/meminfo shows the whole host: a model
            # planned for that gets the container killed. Its own limit counts.
            box = _cgroup_limit()
            if box and box[0] < total:
                total, avail = box[0], max(0.0, min(avail, box[0] - box[1]))
            return total, avail
    elif system == "Darwin":
        total = _int(_run(["sysctl", "-n", "hw.memsize"]))
        vm = _run(["vm_stat"])
        page = 4096
        m = re.search(r"page size of (\d+)", vm)
        if m:
            page = int(m.group(1))
        free = 0
        for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(k + r":\s+(\d+)", vm)
            if m:
                free += int(m.group(1)) * page
        # these pages leave out a lot macOS frees at once (files kept in memory): its own figure counts too
        level = _int(_run(["sysctl", "-n", "kern.memorystatus_level"]))
        if 0 < level <= 100:
            free = max(free, total * level // 100)
        return total / GB, (free or total * 0.5) / GB
    elif system == "Windows":
        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMSTAT()
        st.dwLength = ctypes.sizeof(MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return st.ullTotalPhys / GB, st.ullAvailPhys / GB
    return 4.0, 2.0  # conservative guess


def _cpu() -> tuple:
    system = platform.system()
    logical = os.cpu_count() or 1
    model, flags, physical = platform.processor() or platform.machine(), [], 0
    if system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                m, flags, physical = parse_cpuinfo(f.read())
                model = m or model
        except OSError:
            pass
        if not physical:
            physical = _sysfs_cores()
    elif system == "Darwin":
        model = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or model
        physical = _int(_run(["sysctl", "-n", "hw.physicalcpu"]))
        flags = parse_mac_features(_run(["sysctl", "-n", "machdep.cpu.features"]) + " "
                                   + _run(["sysctl", "-n", "machdep.cpu.leaf7_features"]))
        if platform.machine() == "arm64":
            flags = sorted(set(flags) | {"neon"})
    elif system == "Windows":
        model = _run(["powershell", "-NoProfile", "-Command",
                      "(Get-CimInstance Win32_Processor).Name"]) or model
        cores = _run(["powershell", "-NoProfile", "-Command",
                      "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"])
        physical = int(cores) if cores.isdigit() else 0
        try:
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX_INSTRUCTIONS_AVAILABLE = 39 (Win10+)
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            if k32.IsProcessorFeaturePresent(39):
                flags.append("avx")
            if k32.IsProcessorFeaturePresent(40):
                flags.append("avx2")
            if k32.IsProcessorFeaturePresent(41):
                flags.append("avx512f")
        except Exception:
            pass
    if not physical:
        # unknown: ARM chips have no hyper-threads (every logical core is a real one); others usually do
        arm = platform.machine().lower() in ("aarch64", "arm64") or platform.machine().lower().startswith("arm")
        physical = logical if arm or logical <= 2 else max(1, logical // 2)
    return model.strip(), min(physical, logical), logical, flags


# Built-in graphics: shares the computer's RAM and is rarely faster than its processor.
_INTEGRATED = re.compile(r"intel.*\b(hd|uhd|iris)\b|intel\(r\) graphics|microsoft basic|basic display|"
                         r"radeon\(tm\)\s*graphics|radeon\s+(r[2-7]|vega\s*\d+)\s+graphics|radeon\s+graphics|"
                         r"radeon\s*(\(tm\)\s*)?\d{3}m\b|\b(renoir|cezanne|lucienne|barcelo|rembrandt|phoenix\d?|hawk point\d?|"
                         r"raphael|granite ridge|strix( halo)?|krackan|picasso|raven ridge|van gogh|mendocino)\b|"
                         r"mali|adreno|vmware|virtualbox|llvmpipe|parallels", re.I)
# Intel puts "Arc" on both: a card is called A380, B580, Pro A40...; "Arc(TM) Graphics" and "Arc(TM) 140V"
# are built into the processor
_ARC_CARD = re.compile(r"\barc\b.*\b[ab]\d{2,3}m?\b", re.I)


_DISCRETE = re.compile(r"geforce|quadro|\brtx\b|\bgtx\b|tesla|radeon\s+(rx|pro)\b|\barc\b|nvidia", re.I)


def classify_gpu(name: str, vram_gb: float) -> str:
    if not name:
        return ""
    if re.search(r"\barc\b", name, re.I):
        return "discrete" if _ARC_CARD.search(name) else "integrated"
    if _INTEGRATED.search(name):
        return "integrated"
    if _DISCRETE.search(name):
        return "discrete"           # a real card even when its memory couldn't be read
    return "discrete" if vram_gb >= 0.9 else "integrated"


def parse_windows_gpus(text: str) -> List[tuple]:
    """Lines 'name|qwMemorySize|MemorySize|AdapterRAM' (and "|now" for a card Windows sees now) -> [(name, vram GB)]. The registry's 64-bit
    size is the reliable one: AdapterRAM stops at 4 GB."""
    out, now = {}, set()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if not parts or not parts[0]:
            continue
        if parts[-1] == "now":
            now.add(parts[0])
        best = 0
        for v in parts[1:]:
            if v.isdigit():
                best = max(best, int(v))
        name = parts[0]
        out[name] = max(out.get(name, 0), best)
    # the registry keeps a card that was taken out: only what Windows sees now counts (when it says so)
    return [(n, b / GB) for n, b in out.items() if n in now or not now]


def _windows_gpus() -> List[tuple]:
    ps = (r"$k='HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}';"
          r"Get-ChildItem $k -ErrorAction SilentlyContinue | ForEach-Object {"
          r" $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue;"
          r" if ($p.DriverDesc) { '{0}|{1}|{2}|' -f $p.DriverDesc, $p.'HardwareInformation.qwMemorySize',"
          r" ($(if ($p.'HardwareInformation.MemorySize' -is [array]) { '' } else { $p.'HardwareInformation.MemorySize' })) } };"
          r"Get-CimInstance Win32_VideoController | ForEach-Object { '{0}|||{1}|now' -f $_.Name, $_.AdapterRAM }")
    return parse_windows_gpus(_run(["powershell", "-NoProfile", "-Command", ps], timeout=20))


def _linux_gpus() -> List[tuple]:
    found = []
    import glob
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            vendor = open(os.path.join(card, "vendor")).read().strip()
        except OSError:
            continue
        vram = 0.0
        try:
            vram = int(open(os.path.join(card, "mem_info_vram_total")).read().strip()) / GB
        except (OSError, ValueError):
            pass
        slot = os.path.basename(os.path.realpath(card))
        name = _run(["lspci", "-mm", "-s", slot]).split('"')
        label = name[5] if len(name) > 5 else {"0x1002": "AMD graphics", "0x10de": "NVIDIA graphics",
                                                 "0x8086": "Intel graphics"}.get(vendor, "graphics")
        if vendor == "0x10de":
            if _nvidia_cards():
                continue                  # NVIDIA: nvidia-smi knows its memory
            vram = 0.0                    # no NVIDIA driver tools: the card is there, its memory unknown
        if vendor == "0x8086" and "arc" not in label.lower():
            vram = 0.0                    # Intel built-in graphics
        found.append((label, vram))
    return found


_NVIDIA = None


def _nvidia_cards() -> list:
    """[(name, GB)] from nvidia-smi. A driver that doesn't answer prints a sentence instead ("NVIDIA-SMI has
    failed because it couldn't communicate with the NVIDIA driver"): that is no card, and the card found
    on the bus is kept instead."""
    global _NVIDIA
    if _NVIDIA is None:
        _NVIDIA = []
        if shutil.which("nvidia-smi"):
            out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            for line in out.splitlines():
                name, _, mem = line.partition(",")
                try:
                    _NVIDIA.append((name.strip(), float(mem) / 1024))
                except ValueError:
                    continue
    return _NVIDIA


def parse_vram_free(text: str, name: str) -> float:
    """GB free on the card called `name`, from nvidia-smi's "name, free MiB" lines; 0 when it isn't there."""
    for line in text.splitlines():
        n, _, mem = line.rpartition(",")
        if n.strip() == name:
            try:
                return float(mem) / 1024
            except ValueError:
                return 0.0
    return 0.0


def _vram_free(name: str, vram_gb: float) -> float:
    """What other programs leave of the card's memory, in GB: NVIDIA everywhere, AMD on Linux; 0 when not known.
    The model Tlav runs now gives its part back, so it counts as free."""
    if vram_gb <= 0:
        return 0.0
    free = 0.0
    if shutil.which("nvidia-smi"):
        free = parse_vram_free(_run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"]), name)
    if not free and platform.system() == "Linux":
        import glob
        for f in glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_used"):
            try:
                total = int(open(f.replace("_used", "_total")).read()) / GB
                if abs(total - vram_gb) < 0.1:
                    free = total - int(open(f).read()) / GB
            except (OSError, ValueError):
                continue
    if not free:
        return 0.0
    try:
        from . import config, server
        st = config.load_state()
        if server.pid_alive(st.get("server_pid")) and server.is_engine(st["server_pid"]):
            free += float((st.get("gpu_report") or {}).get("gb") or 0)
    except Exception:  # noqa: BLE001 - only makes the figure more careful
        pass
    return min(vram_gb, free)


def _gpu(system: str, arch: str) -> tuple:
    """(kind, name, VRAM GB, discrete/integrated) for the best graphics card in this computer."""
    cards = list(_nvidia_cards())
    if system == "Windows":
        cards += [c for c in _windows_gpus() if c[0] not in {n for n, _ in cards}]
    elif system == "Linux":
        cards += _linux_gpus()
    if cards and system != "Darwin":
        name, vram = max(cards, key=lambda c: (classify_gpu(*c) == "discrete", c[1]))
        kind = classify_gpu(name, vram)
        return ("vulkan" if kind == "discrete" else "none"), name, vram, kind
    if system == "Darwin":
        info = _run(["system_profiler", "SPDisplaysDataType"], timeout=20)
        m = re.search(r"Chipset Model:\s*(.+)", info)
        name = m.group(1).strip() if m else ""
        # Metal in llama.cpp is only worthwhile on Apple Silicon. Old Intel Mac
        # GPUs (GeForce 7xxM, Iris, Radeon) are slower than the CPU path or crash.
        if arch == "arm64":
            return "metal", name or "Apple GPU", 0.0, "integrated"
        return "none", name, 0.0, "integrated" if name else ""
    return "none", "", 0.0, ""


def _own_model_gb() -> float:
    """RAM the model Tlav runs now would give back (it stops before another one starts)."""
    try:
        from . import config, server
        st = config.load_state()
        pid = st.get("server_pid")
        if not pid or not server.pid_alive(pid) or not server.is_engine(pid):
            return 0.0
        mem = server.memory_gb(pid)
        if os.name == "nt" or sys.platform == "darwin":
            return (mem.get("used") or 0.0) + (mem.get("cache") or 0.0)     # Windows: its mapped file isn't "available" either
        locked = ((st.get("active") or {}).get("settings") or {}).get("mlock")
        return (mem.get("used") or 0.0) + ((mem.get("cache") or 0.0) if locked else 0.0)
    except Exception:  # noqa: BLE001 - only makes the figure more careful
        return 0.0


def detect() -> Hardware:
    system = platform.system()
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    elif arch in ("aarch64", "arm64"):
        arch = "arm64"
    if system == "Darwin":
        version = platform.mac_ver()[0]
    elif system == "Windows":
        version = platform.version()
    else:
        version = platform.release()
    total, avail = _ram()
    avail = min(total, avail + _own_model_gb())
    model, physical, logical, flags = _cpu()
    gpu, gpu_name, vram, kind = _gpu(system, arch)
    try:
        from . import config
        offload = bool(config.load_state().get("gpu_offload"))
        factor = float(config.load_state().get("gpu_calibration") or 1.0)
    except Exception:  # noqa: BLE001
        offload, factor = False, 1.0
    try:
        from . import config
        disk = shutil.disk_usage(str(config.home())).free / GB
    except OSError:
        disk = 0.0
    return Hardware(
        os_name={"Darwin": "macOS"}.get(system, system), os_version=version, arch=arch,
        cpu_model=model, physical_cores=physical, logical_cores=logical, cpu_flags=flags,
        ram_total_gb=round(total, 2), ram_available_gb=round(avail, 2), disk_free_gb=round(disk, 1),
        gpu=gpu, gpu_name=gpu_name, gpu_vram_gb=round(vram, 1), gpu_kind=kind, gpu_offload=offload,
        gpu_factor=factor, gpu_vram_free_gb=round(_vram_free(gpu_name, vram), 2) if kind == "discrete" else 0.0,
    )


def graphics_again(hw: Hardware) -> Hardware:
    """The graphics card looked for once more (a driver or a card may have come since setup)."""
    import dataclasses
    global _NVIDIA
    _NVIDIA = None
    gpu, name, vram, kind = _gpu(platform.system(), hw.arch)
    return dataclasses.replace(hw, gpu=gpu, gpu_name=name, gpu_vram_gb=round(vram, 1), gpu_kind=kind)


def simulated(ram_gb: float, cores: int = 4, simd: str = "avx2", gpu: str = "none",
              os_name: str = "macOS", vram_gb: float = 0.0, disk_gb: float = 200.0) -> Hardware:
    """A fake machine profile, used by `tlav recommend --ram ...` and tests."""
    flags = {"avx512f": ["avx", "avx2", "avx512f"], "avx2": ["avx", "avx2"], "avx": ["avx"],
             "neon": ["neon"]}.get(simd, [])
    card = gpu in ("cuda", "vulkan")
    return Hardware(os_name=("Windows" if card and os_name == "macOS" else os_name), os_version="simulated",
                    arch="arm64" if simd == "neon" else "x86_64",
                    cpu_model=f"Simulated {cores}-core CPU", physical_cores=cores, logical_cores=cores * 2,
                    cpu_flags=flags, ram_total_gb=ram_gb, ram_available_gb=ram_gb * 0.7,
                    disk_free_gb=disk_gb, gpu=gpu, gpu_vram_gb=vram_gb,
                    gpu_kind="discrete" if card else ("integrated" if gpu == "metal" else ""),
                    gpu_offload=card)


def from_dict(d: Optional[dict]) -> Optional[Hardware]:
    """A Hardware from what a worker sent. Tolerates other Tlav versions: unknown fields are
    ignored and missing ones get safe defaults (a cluster can mix versions)."""
    if not d:
        return None
    import dataclasses
    fields = {f.name: f for f in dataclasses.fields(Hardware)}
    defaults = {"os_name": "Linux", "os_version": "", "arch": "x86_64", "cpu_model": "", "physical_cores": 2,
                "logical_cores": 4, "cpu_flags": [], "ram_total_gb": 8.0, "ram_available_gb": 5.0,
                "disk_free_gb": 0.0, "gpu": "none", "gpu_name": "", "gpu_vram_gb": 0.0}
    kw = {k: v for k, v in d.items() if k in fields}
    for name, f in fields.items():
        if name not in kw and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            kw[name] = defaults.get(name, "")
    try:
        return Hardware(**kw)
    except TypeError:
        return None
