"""Hardware layer: NVML (power, clocks, temps) + NVAPI (voltage/frequency curve).

Every curve write goes through Gpu.write_offsets(), which bounds-checks, writes and
reads back. Nothing here can touch the VBIOS, raise voltage above the stock range or
raise the power limit above the board default. All settings vanish on reboot.

NVAPI curve calls are undocumented; layouts come from the nvapi-rs project and were
checked against MSI Afterburner's own saved curve on an RTX 3080.
"""
import ctypes as C
import time

N_CORE = 127                 # core V/F points on Ampere; anything else is refused
MAX_OFFSET_MHZ = 300         # hard ceiling on any positive offset, regardless of CLI flags
MIN_OFFSET_MHZ = -1000       # driver's own lower bound
MAX_MEM_MHZ = 1500           # hard ceiling on the memory offset
STEP = 15                    # MHz, the driver's clock granularity


class GpuError(RuntimeError):
    pass


class DriverReset(GpuError):
    """The GPU hung and Windows reset the driver. This process's driver handles no longer
    work afterwards, so the tune has to continue in a new process."""


class StuckSlow(GpuError):
    """After a reset the driver can stay in a low-power state (about 780 MHz) even under full
    load. Results measured like that mean nothing."""


class SafetyAbort(RuntimeError):
    """A limit was hit. The caller must stop load and restore the original settings."""


class _ClockOffset(C.Structure):
    _fields_ = [("version", C.c_uint), ("type", C.c_uint), ("pstate", C.c_uint),
                ("offset", C.c_int), ("min", C.c_int), ("max", C.c_int)]


class _Nvml:
    def __init__(self):
        self.dll = C.CDLL(r"C:\Windows\System32\nvml.dll")
        self.call("nvmlInit_v2")
        count = C.c_uint()
        self.call("nvmlDeviceGetCount_v2", C.byref(count))
        if count.value != 1:
            raise GpuError(f"Expected exactly one NVIDIA GPU, found {count.value}.")
        self.h = C.c_void_p()
        self.call("nvmlDeviceGetHandleByIndex_v2", 0, C.byref(self.h))

    def call(self, name, *args):
        r = getattr(self.dll, name)(*args)
        if r:
            hint = " (run as Administrator)" if r == 4 else ""
            raise GpuError(f"{name} failed: NVML error {r}{hint}")

    def uint(self, name, *pre):
        v = C.c_uint()
        self.call(name, self.h, *pre, C.byref(v))
        return v.value

    def text(self, name):
        b = C.create_string_buffer(96)
        self.call(name, self.h, b, 96)
        return b.value.decode()


class _Nvapi:
    IDS = dict(init=0x0150E828, enum=0xE5AC921F, vf_info=0x507B4B59, vf_status=0x21537AD4,
               vf_get=0x23F1B133, vf_set=0x0733E009, volt=0x465F9BCF, therm=0x65FE3AAD)

    def __init__(self):
        dll = C.CDLL(r"C:\Windows\System32\nvapi64.dll")
        q = dll.nvapi_QueryInterface
        q.restype, q.argtypes = C.c_void_p, [C.c_uint32]
        self.f = {}
        for name, fid in self.IDS.items():
            p = q(fid)
            if not p:
                raise GpuError(f"This driver does not expose NVAPI '{name}'.")
            args = [] if name == "init" else [C.c_void_p, C.c_void_p]
            self.f[name] = C.CFUNCTYPE(C.c_int, *args)(p)
        if self.f["init"]():
            raise GpuError("NVAPI failed to initialise.")
        handles, n = (C.c_void_p * 64)(), C.c_uint32()
        if self.f["enum"](handles, C.byref(n)) or n.value != 1:
            raise GpuError("NVAPI did not report exactly one GPU.")
        self.h = handles[0]

    @staticmethod
    def buf(size, ver):
        b = (C.c_uint32 * (size // 4))()
        b[0] = size | ver << 16
        return b

    def call(self, name, b):
        r = self.f[name](self.h, b)
        if r:
            hint = " (run as Administrator)" if r == -137 else ""
            raise GpuError(f"NVAPI '{name}' failed with status {r}{hint}")
        return b


class Gpu:
    def __init__(self):
        self.nvml, self.nvapi = _Nvml(), _Nvapi()
        self.name = self.nvml.text("nvmlDeviceGetName")
        self.uuid = self.nvml.text("nvmlDeviceGetUUID")
        self.power_default = self.nvml.uint("nvmlDeviceGetPowerManagementDefaultLimit") / 1000
        lo, hi = C.c_uint(), C.c_uint()
        self.nvml.call("nvmlDeviceGetPowerManagementLimitConstraints", self.nvml.h, C.byref(lo), C.byref(hi))
        self.power_min = lo.value / 1000
        self.max_clock = self.nvml.uint("nvmlDeviceGetMaxClockInfo", 0)
        self._check_layout()

    def _check_layout(self):
        """Refuse to run if the undocumented structures don't look exactly as expected."""
        info = self.nvapi.call("vf_info", self.nvapi.buf(6188, 1))
        self.mask = list(info[1:9])
        if self.mask[:4] != [0xFFFFFFFF] * 4:
            raise GpuError("Unexpected V/F point mask: this GPU is not supported.")
        # word 17+6i is 0 for core points and 1 for memory points
        if any(info[17 + 6 * i] for i in range(N_CORE)) or info[17 + 6 * N_CORE] != 1:
            raise GpuError("Unexpected V/F point types: this GPU is not supported.")
        mv = [v for v, _ in self.read_curve()]
        if mv != sorted(set(mv)) or not (400 <= mv[0] <= 600 and 1100 <= mv[-1] <= 1300):
            raise GpuError("Voltage table looks wrong: refusing to continue.")
        self.mv = mv

    # ---- V/F curve ---------------------------------------------------------------
    def _masked(self, name, size):
        b = self.nvapi.buf(size, 1)
        for k in range(8):
            b[1 + k] = self.mask[k]
        return self.nvapi.call(name, b)

    def read_curve(self):
        """[(mV, MHz)] as it is right now, including offsets and driver smoothing."""
        s = self._masked("vf_status", 7208)
        return [(s[19 + 7 * i] / 1000, s[18 + 7 * i] / 1000) for i in range(N_CORE)]

    def read_offsets(self):
        c = self._masked("vf_get", 9248)
        return [C.c_int32(c[22 + 9 * i]).value / 1000 for i in range(N_CORE)]

    def write_offsets(self, offsets):
        """The only function that changes the curve."""
        if len(offsets) != N_CORE:
            raise SafetyAbort("Refusing to write a curve of the wrong length.")
        for o in offsets:
            if not (MIN_OFFSET_MHZ <= o <= MAX_OFFSET_MHZ):     # also false for NaN
                raise SafetyAbort(f"Refusing out-of-range offset {o} MHz.")
        # Start from the driver's own table so unknown fields go back untouched.
        c = self._masked("vf_get", 9248)
        for k in range(8):
            c[1 + k] = 0
        for i, o in enumerate(offsets):
            c[1 + i // 32] |= 1 << (i % 32)                     # core points only, never memory
            c[22 + 9 * i] = C.c_uint32(round(o * 1000)).value
        self.nvapi.call("vf_set", c)
        if any(abs(a - b) > 1 for a, b in zip(self.read_offsets(), offsets)):
            raise SafetyAbort("The curve read back differently from what was written.")

    def apply_stock(self):
        self.write_offsets([0] * N_CORE)

    def apply_cap(self, stock, idx, offset):
        self.write_offsets(cap_offsets(stock, idx, offset))
        allowed = stock[idx][1] + offset + 2 * STEP          # tolerance for temperature drift
        for _ in range(10):
            top = max(mhz for _, mhz in self.read_curve())
            if top <= allowed:
                return
            time.sleep(0.1)
        self.apply_stock()
        raise SafetyAbort(f"The live curve reaches {top:.0f} MHz, above the {allowed:.0f} MHz allowed.")

    # ---- power -------------------------------------------------------------------
    def get_power_limit(self):
        return self.nvml.uint("nvmlDeviceGetPowerManagementLimit") / 1000

    def set_power_limit(self, watts):
        if not (self.power_min <= watts <= self.power_default):
            raise SafetyAbort(f"{watts} W is outside {self.power_min:.0f}-{self.power_default:.0f} W.")
        self.nvml.call("nvmlDeviceSetPowerManagementLimit", self.nvml.h, C.c_uint(round(watts * 1000)))
        if abs(self.get_power_limit() - watts) > 1:
            raise SafetyAbort("The driver did not accept the power limit.")

    # ---- memory clock ---------------------------------------------------------------
    # NVML counts memory offsets in transfers: 2 units = 1 MHz of memory clock.
    mem_mode = None                 # how to make compute loads run memory at game speed

    def _mem_offset(self, pstate, units=None):
        c = _ClockOffset(C.sizeof(_ClockOffset) | 1 << 24, 2, pstate, units or 0)
        self.nvml.call("nvmlDeviceGetClockOffsets" if units is None else "nvmlDeviceSetClockOffsets",
                       self.nvml.h, C.byref(c))
        return c.offset

    def read_mem(self):
        return [self._mem_offset(0), self._mem_offset(2)]

    def set_mem(self, mhz, testing=False):
        """Offset for games (P0). Compute loads run in P2, whose memory clock is 250 MHz lower,
        so when testing P2 gets that much extra: the clock under test is then the game clock."""
        if not 0 <= mhz <= MAX_MEM_MHZ:
            raise SafetyAbort(f"Refusing memory offset {mhz} MHz.")
        curve = self.read_offsets()          # the driver wipes the core curve on every memory change
        extra = self.MEM_GAP if testing else 0
        p0 = mhz + (extra if self.mem_mode == "shared" else 0)
        self._mem_offset(0, round(2 * p0))
        if self.mem_mode != "shared":
            self._mem_offset(2, round(2 * (mhz + extra)))
        if self.read_offsets() != curve:
            self.write_offsets(curve)
        if abs(self._mem_offset(0) - 2 * p0) > 2:
            raise SafetyAbort("The driver did not accept the memory offset.")

    MEM_BASE, MEM_GAP = 9501, 250

    # ---- snapshot / restore --------------------------------------------------------
    def snapshot(self):
        return {"uuid": self.uuid, "offsets": self.read_offsets(), "power": self.get_power_limit(),
                "mem": self.read_mem()}

    def restore(self, snap):
        """Put everything back. Falls back to the stock curve if the saved one won't go in."""
        if snap["uuid"] != self.uuid:
            raise GpuError("Snapshot belongs to a different GPU.")
        for attempt in range(10):
            try:
                mem = snap.get("mem")
                if mem and self.read_mem() != mem:       # first: this wipes the core curve
                    for pstate, units in zip((0, 2), mem):
                        self._mem_offset(pstate, units)
                try:
                    self.write_offsets(snap["offsets"])
                except SafetyAbort:
                    self.apply_stock()
                if mem and self.read_mem() != mem:
                    raise GpuError("The memory setting did not go back.")
                if abs(self.get_power_limit() - snap["power"]) > 1:
                    self.set_power_limit(min(snap["power"], self.power_default))
                return
            except GpuError:
                if attempt == 9:
                    raise
                time.sleep(2)            # the driver may still be recovering from a reset

    # ---- telemetry ----------------------------------------------------------------
    def sample(self):
        n = self.nvml
        reasons = C.c_ulonglong()
        n.call("nvmlDeviceGetCurrentClocksThrottleReasons", n.h, C.byref(reasons))
        v = self.nvapi.call("volt", self.nvapi.buf(76, 1))
        hotspot = memory = None
        try:
            t = self.nvapi.buf(168, 2)
            t[1] = 0x3FF
            self.nvapi.call("therm", t)
            hot, mem = (C.c_int32(t[k]).value / 256 for k in (11, 19))
            hotspot = hot if 0 < hot < 150 else None
            memory = mem if 0 < mem < 150 else None
        except GpuError:
            pass                         # optional sensors; core temperature is mandatory
        return {"power": n.uint("nvmlDeviceGetPowerUsage") / 1000,
                "clock": n.uint("nvmlDeviceGetClockInfo", 0),
                "mem_clock": n.uint("nvmlDeviceGetClockInfo", 2),
                "temp": n.uint("nvmlDeviceGetTemperature", 0),
                "mv": v[10] / 1000, "hotspot": hotspot, "memory": memory,
                "hw_slow": bool(reasons.value & (0x8 | 0x40 | 0x80))}


def cap_offsets(stock, idx, offset):
    """Offsets for 'run stock+offset at point idx and never go to a higher voltage'.

    Below idx: stock. The driver itself adds a ~45 MHz/point ramp up to idx.
    Above idx: pushed 100 MHz under the cap; the driver flattens them up to it. The gap
    stops temperature drift from lifting a later point and re-enabling a higher voltage.
    """
    if not 0 <= offset <= MAX_OFFSET_MHZ:
        raise SafetyAbort(f"Refusing offset {offset} MHz.")
    top = stock[idx][1] + offset
    out = []
    for i, (_, mhz) in enumerate(stock):
        if i < idx:
            out.append(0)
        elif i == idx:
            out.append(offset)
        else:
            out.append(max(MIN_OFFSET_MHZ, min(0, top - mhz - 100)))
    return out
