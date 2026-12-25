"""Search logic: the highest stable clock that fits inside a power budget.

Talks to the GPU only through `hw` and `load`, so tests can swap in a simulated card.
"""
import json
import os
import time
from dataclasses import dataclass

from nv import MAX_MEM_MHZ, MAX_OFFSET_MHZ, STEP, DriverReset, GpuError, SafetyAbort, StuckSlow


@dataclass
class Options:
    watts: float
    margin: int = 30             # MHz taken off the last passing clock
    max_mv: float = 1000         # never use a voltage point above this
    min_mv: float = 750
    max_offset: int = 250
    probe_s: int = 10
    test_s: int = 20
    validate_s: int = 300
    mode: str = "mixed"
    mem: int = 0                 # memory offset active while tuning the core
    prove: bool = False          # push on until the next step up is known to fail
    temp_limit: int = 80
    hotspot_limit: int = 98
    memory_limit: int = 100


@dataclass
class Result:
    status: str                  # pass | error (wrong answers) | hang (crash or driver reset)
    power: float = 0
    clock: float = 0
    temp: float = 0
    mv: float = 0
    detail: str = ""
    mem_clock: float = 0
    speed: float = 0             # batches of work per second


class Journal:
    """Remembers failures on disk. A test is written down BEFORE it starts, so if the whole
    PC freezes, the next run knows which setting did it and stays away from it."""

    def __init__(self, path, uuid):
        self.path, self.uuid = path, uuid
        self.data = {"uuid": uuid, "fails": [], "pending": None, "progress": None}
        self.recovered = None
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            if d.get("uuid") == uuid:
                self.data = d
        if self.data["pending"]:
            self.recovered = self.data["pending"]
            self.fail(*self.recovered, "hang")
        self.data.setdefault("mem_fails", [])
        if self.data.get("mem_pending"):
            self.mem_fail(self.data["mem_pending"])

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def begin(self, idx, offset):
        self.data["pending"] = [idx, offset]
        self._save()

    def end(self):
        self.data["pending"] = None
        self._save()

    def fail(self, idx, offset, status):
        self.data["fails"].append([idx, offset, status])
        self.end()

    def mem_begin(self, mhz):
        self.data["mem_pending"] = mhz
        self._save()

    def mem_end(self):
        self.mem_begin(None)

    def mem_fail(self, mhz):
        self.data["mem_fails"].append(mhz)
        self.mem_end()

    def mem_ceiling(self):
        return min([MAX_MEM_MHZ] + [m - MEM_FINE for m in self.data["mem_fails"]])

    def progress(self, watts, phase, idx, offset):
        self.data["progress"] = [watts, phase, idx, offset]
        self._save()

    def ceiling(self, idx):
        """Highest offset still allowed here. A hang also blocks the points just below
        it, where there is less voltage. It says nothing about points with more voltage."""
        bad = [o for i, o, s in self.data["fails"] if 0 <= i - idx <= (4 if s == "hang" else 0)]
        return min(bad) - STEP if bad else MAX_OFFSET_MHZ


MEM_STEP, MEM_FINE = 100, 50


def find_memory(hw, load, j, mv, log, retry=True):
    """Fastest memory offset. GDDR6X hides errors by resending data, so past its limit it gets
    slower before it fails: measure the real bandwidth and keep the peak."""
    ref = {}

    def measure(x, seconds=16):
        j.mem_begin(x)
        try:
            hw.set_mem(x, testing=True)
            r = load.run(seconds, "ratio", mv)
        except (KeyboardInterrupt, SafetyAbort):
            j.mem_end()
            raise
        if r.status == "pass":
            j.mem_end()
            if r.mem_clock < hw.MEM_BASE - hw.MEM_GAP - 100:
                raise StuckSlow(f"memory at only {r.mem_clock:.0f} MHz under load")
            ref.setdefault("speed", r.speed)
            log(f"  +{x:<4} MHz  {r.mem_clock:6.0f} MHz real  bandwidth {r.speed / ref['speed'] * 100:6.1f}  "
                f"{r.power:3.0f} W  {r.temp:2.0f} C")
            return r
        log(f"  +{x:<4} MHz  UNSTABLE ({r.status}: {r.detail})")
        j.mem_fail(x)
        if r.status == "hang":
            raise DriverReset(r.detail)
        hw.set_mem(0, testing=True)
        load.cooldown()
        return None

    # Find out which setting really moves the memory clock of a compute load.
    for hw.mem_mode in ("separate", "shared"):
        try:
            hw.set_mem(MEM_STEP, testing=True)
        except (GpuError, SafetyAbort):
            continue                         # this driver ties both settings together
        r = measure(MEM_STEP)
        if r and abs(r.mem_clock - hw.MEM_BASE - MEM_STEP) <= 30:
            break
    else:
        raise SafetyAbort("The memory clock does not follow the setting, so it cannot be tested.")

    speeds = {0: measure(0).speed}
    x = 0
    while x + MEM_STEP <= j.mem_ceiling():
        x += MEM_STEP
        r = measure(x)
        if not r:
            break
        speeds[x] = r.speed
        best = max(speeds, key=speeds.get)
        if r.speed < 0.99 * speeds[best] or x - best >= 2 * MEM_STEP:
            break
    again = measure(0).speed                 # same as at the start? otherwise the curve means nothing
    if abs(again / speeds[0] - 1) > 0.015:
        if retry:
            log("  The readings drifted. Starting the memory search again.")
            return find_memory(hw, load, j, mv, log, retry=False)
        raise SafetyAbort(f"The memory readings drifted by {(again / speeds[0] - 1) * 100:+.1f}% during the search. "
                          "Close other programs that use the GPU and try again.")
    best = max(speeds, key=speeds.get)
    for x in (best - MEM_FINE, best + MEM_FINE):
        if 0 < x <= j.mem_ceiling():
            r = measure(x)
            if r:
                speeds[x] = r.speed
    # Prove the peak for longer, stepping down if it doesn't hold.
    # Settings within 0.3% count as equal: take the lowest clock, which is the least risky.
    allowed = [x for x in speeds if x <= j.mem_ceiling()]
    best = min(x for x in allowed if speeds[x] >= 0.997 * max(speeds[y] for y in allowed))
    while best > 0:
        r = measure(best, 60)
        if r and r.speed >= 0.985 * speeds.get(best, 0):
            break
        best = max(0, best - MEM_FINE)
    log(f"  Fastest reliable memory: +{best} MHz")
    return best


class Tuner:
    def __init__(self, hw, load, journal, opts, log=print):
        self.hw, self.load, self.j, self.o, self.log = hw, load, journal, opts, log

    # ---- one test -----------------------------------------------------------------
    def test(self, idx, offset, seconds, mode="steady", squeezed=False):
        """Apply a setting, load it, and return (Result, fits_in_budget)."""
        mv, base = self.stock[idx]
        self.j.begin(idx, offset)
        try:
            self.hw.apply_cap(self.stock, idx, offset)
            r = self.load.run(seconds, mode, mv)
        except (KeyboardInterrupt, SafetyAbort):
            self.j.end()                     # stopped on purpose: not this setting's fault
            raise
        if r.status == "pass":
            self.j.end()
            self.require_full_speed(r, mv)
            if self.o.mem and r.mem_clock < self.hw.MEM_BASE + self.o.mem - 60:
                raise SafetyAbort(f"The memory setting was lost: {r.mem_clock:.0f} MHz under load.")
            # A power-limited card drops to a lower voltage point. The clock is no good for this:
            # it also moves with temperature.
            fits = r.power <= self.o.watts and r.mv >= mv - 4
            verdict = "stable" if fits or squeezed else "stable, but needs too much power"
        elif r.detail.startswith("memory") and self.o.mem:
            self.j.mem_fail(self.o.mem)              # the memory failed, not the core: lower that
            self.j.end()
            self.o.mem = max(0, self.o.mem - MEM_FINE)
            self.log(f"  Memory error ({r.detail}). Memory down to +{self.o.mem} MHz, testing again.")
            self.hw.set_mem(self.o.mem, testing=True)
            self.load.cooldown()
            return self.test(idx, offset, seconds, mode, squeezed)
        else:
            fits, verdict = False, f"UNSTABLE ({r.status}: {r.detail})"
            self.j.fail(idx, offset, r.status)
            if r.status == "hang":
                self.log(f"  {mv:6.1f} mV  {base + offset:5.0f} MHz (+{offset:<3})  {verdict}")
                raise DriverReset(r.detail)
            self.log(f"  {mv:6.1f} mV  {base + offset:5.0f} MHz (+{offset:<3})  {verdict}")
            self.hw.apply_stock()
            self.load.cooldown()
            return r, fits
        self.log(f"  {mv:6.1f} mV  {base + offset:5.0f} MHz (+{offset:<3})  "
                 f"{r.power:5.0f} W  {r.clock:5.0f} MHz real  {r.mv:4.0f} mV real  {r.temp:3.0f} C  {verdict}")
        return r, fits

    def require_full_speed(self, r, mv):
        """Real power throttling means low voltage AND power near the limit."""
        if r.mv < mv - 20 and r.power < 0.85 * self.hw.get_power_limit():
            raise StuckSlow(f"only {r.clock:.0f} MHz and {r.power:.0f} W under full load")

    # ---- the search ----------------------------------------------------------------
    def tune(self, resume=False):
        o, hw = self.o, self.hw
        if not hw.power_min <= o.watts <= hw.power_default:
            raise SafetyAbort(f"Target must be {hw.power_min:.0f}-{hw.power_default:.0f} W.")
        if self.j.recovered:
            i, off = self.j.recovered
            self.log(f"The last run was cut off while testing point {i} at +{off} MHz. Treating it as unstable.")

        hw.set_power_limit(o.watts)          # the driver enforces the budget from here on
        hw.apply_stock()
        if o.mem:
            hw.set_mem(0)                    # reference answers and control run: everything stock
        self.stock = hw.read_curve()
        points = [i for i, (mv, _) in enumerate(self.stock) if o.min_mv <= mv <= o.max_mv]

        saved = self.j.data.get("progress")
        if resume and saved and saved[0] == o.watts:
            _, phase, idx, good = saved
            self.log("\nContinuing where it left off")
            self.load.prepare()
            if o.mem:
                hw.set_mem(o.mem, testing=True)
            self.require_pass(self.test(idx, 0, 8)[0])      # is the card back at full speed?
            good = max(0, min(good, self.j.ceiling(idx)))
        else:
            phase = "climb"
            idx, good = self.find_start(points), 0
        if phase == "climb":
            idx, good = self.find_clock(idx, good, points)

        proven = self.j.data.get("proven")
        if resume and proven and proven["watts"] == o.watts and proven["mem"] == o.mem:
            idx, good, r = proven["idx"], proven["offset"], Result(**proven["result"])
        else:
            proven = None
        self.log(f"\n[4/4] Long check of the final setting ({o.validate_s // 60} min or more)")
        if not proven:
            idx, good, r = self.validate(idx, good, points[0])
        idx, offset, r = self.prove_edge(idx, good, r, points[0]) if o.prove else (idx, good, r)
        return self.result(idx, offset, r)

    def result(self, idx, offset, r):
        o, hw = self.o, self.hw
        self.j.data["proven"] = None
        mv, base = self.stock[idx]
        self.j.data["progress"] = None
        self.j.end()
        return {"uuid": hw.uuid, "gpu": hw.name, "watts": o.watts, "point": idx, "mv": mv,
                "offset": offset, "mhz": base + offset, "mem": o.mem, "real_clock": round(r.clock),
                "real_power": round(r.power), "temp": round(r.temp),
                "offsets": hw.read_offsets(), "when": time.strftime("%Y-%m-%d %H:%M")}

    def find_start(self, points):
        o = self.o
        self.log("\n[1/4] Control run at stock settings")
        self.load.prepare()
        r = self.load.run(o.test_s * 2, self.o.mode, None)
        if r.status != "pass":
            raise SafetyAbort(f"The load failed at STOCK settings ({r.status}: {r.detail}). That is not an "
                              "overclocking limit, so nothing was tuned. The GPU, driver or this tool has a problem.")
        self.log(f"  stable: {r.power:.0f} W, {r.clock:.0f} MHz, {r.temp:.0f} C")

        if o.mem:
            self.hw.set_mem(o.mem, testing=True)
        self.log(f"\n[2/4] Finding the highest voltage that fits in {o.watts:.0f} W")
        lo, hi, idx = 0, len(points) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            r, fits = self.test(points[mid], 0, o.probe_s)
            self.require_pass(r)
            if fits:
                idx, lo = points[mid], mid + 1
            else:
                hi = mid - 1
        if idx is None:
            raise SafetyAbort(f"Even {o.min_mv:.0f} mV draws more than {o.watts:.0f} W. Pick a higher target.")

        return idx

    def find_clock(self, idx, good, points):
        o = self.o
        self.log("\n[3/4] Raising the clock 15 MHz at a time")
        idx, good = self.climb(idx, good, points[0])
        offset = max(0, good - o.margin)
        self.log(f"  Highest pass: +{good} MHz. Keeping {good - offset} MHz in reserve: +{offset} MHz.")

        # The reserve also saved some power, so a slightly higher voltage may fit now.
        for _ in range(3):
            up = idx + 1
            if up > points[-1] or offset + o.margin > self.j.ceiling(up):
                break
            r, fits = self.test(up, offset, o.test_s, self.o.mode)
            if not fits:
                break
            idx = up
        return idx, offset

    @staticmethod
    def require_pass(r):
        if r.status != "pass":
            raise SafetyAbort("Unstable with no overclock at all: stopping.")

    def climb(self, idx, good, lowest):
        while True:
            self.j.progress(self.o.watts, "climb", idx, good)
            trial = good + STEP
            if trial > min(self.o.max_offset, self.j.ceiling(idx)) \
                    or self.stock[idx][1] + trial > self.hw.max_clock:
                return idx, good
            r, fits = self.test(idx, trial, self.o.test_s, self.o.mode)
            if r.status != "pass":
                return idx, good
            if fits:
                good = trial
                continue
            # Too much power: go one voltage point down and prove the offset again there.
            idx, good = self.step_down(idx, good, lowest)

    def step_down(self, idx, offset, lowest):
        while True:
            idx -= 1
            if idx < lowest:
                raise SafetyAbort("Ran out of voltage range before meeting the power budget.")
            offset = max(0, min(offset, self.j.ceiling(idx)))
            while True:
                if self.j.data["progress"]:
                    self.j.progress(self.o.watts, self.j.data["progress"][1], idx, offset)
                r, fits = self.test(idx, offset, self.o.test_s, self.o.mode)
                if r.status == "pass":
                    break
                if offset == 0:
                    self.require_pass(r)
                offset = max(0, offset - STEP)
            if fits:
                return idx, offset

    def refine(self, idx, offset):
        """Starting from a known good setting, look for a higher clock at a lower voltage.
        Only tries what is faster than the start and not already known to fail."""
        o, hw = self.o, self.hw
        hw.set_power_limit(o.watts)
        hw.apply_stock()
        hw.set_mem(0)
        self.stock = hw.read_curve()
        self.load.prepare()
        hw.set_mem(o.mem, testing=True)
        r = self.test(idx, 0, 8)[0]
        self.require_pass(r)
        floor = self.stock[idx][1] + offset
        passed = []
        for i in range(idx - 1, max(0, idx - 9), -1):
            off = max(STEP, int(floor - self.stock[i][1]) // STEP * STEP + STEP)
            while off <= min(o.max_offset, self.j.ceiling(i)):
                r, fits = self.test(i, off, o.test_s * 2, o.mode)
                if r.status != "pass" or not fits:
                    break
                passed.append((self.stock[i][1] + off, i, off))
                off += STEP
        self.log(f"  {len(passed)} faster candidate(s) passed the short test.")
        for mhz, i, off in sorted(passed, reverse=True):
            if off > self.j.ceiling(i):
                continue
            r, fits = self.test(i, off, o.validate_s, o.mode)
            if r.status == "pass" and fits and self.lower_part(i, off).status == "pass":
                self.hw.apply_cap(self.stock, i, off)
                return self.result(i, off, r)
        self.log("  Nothing faster survived the long check. Re-checking the starting point.")
        return self.result(*self.validate(idx, offset, 0))

    def prove_edge(self, idx, offset, r, lowest):
        """Keep trying one step more until it fails or needs too much power."""
        while True:
            self.hw.apply_cap(self.stock, idx, offset)
            self.j.data["proven"] = {"watts": self.o.watts, "mem": self.o.mem, "idx": idx,
                                     "offset": offset, "result": vars(r)}
            self.j._save()
            trial = offset + STEP
            if trial > min(self.o.max_offset, self.j.ceiling(idx)):
                self.log(f"  +{trial} MHz is already known to fail here (or is the tool's cap): this is the edge.")
                return idx, offset, r
            self.log("  One step more, to prove this is the edge:")
            r2, fits = self.test(idx, trial, self.o.validate_s, self.o.mode)
            if not fits or r2.clock <= r.clock:
                self.log("  No gain from another step: this is the edge.")
                self.hw.apply_cap(self.stock, idx, offset)
                return idx, offset, r
            offset, r = trial, r2

    def validate(self, idx, offset, lowest):
        o, hw = self.o, self.hw
        while True:
            self.j.progress(o.watts, "validate", idx, offset)
            r, fits = self.test(idx, offset, o.validate_s, self.o.mode)
            if r.status == "pass" and not fits:
                idx, offset = self.step_down(idx, offset, lowest)
                continue
            if r.status == "pass":
                # Squeeze the power limit so the card runs on the points below the cap, as it
                # does in heavy scenes. The driver raises those points itself, so test them too.
                low = self.lower_part(idx, offset)
                if low.status == "pass":
                    return idx, offset, r
                r = low
            if offset == 0:
                self.require_pass(r)
            offset = max(0, offset - STEP)
            self.log(f"  Backing off to +{offset} MHz.")

    def lower_part(self, idx, offset):
        for frac in (0.85, 0.7):
            self.hw.set_power_limit(max(self.hw.power_min, round(self.o.watts * frac)))
            self.log(f"  lower part of the curve, limited to {self.hw.get_power_limit():.0f} W:")
            r, _ = self.test(idx, offset, 30, self.o.mode, squeezed=True)
            self.hw.set_power_limit(self.o.watts)
            if r.status != "pass":
                break
        return r
