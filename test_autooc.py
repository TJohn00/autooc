"""Tests on a simulated GPU. Never touches the real card.   python -m unittest -v"""
import json
import os
import random
import struct
import tempfile
import unittest

import afterburner
import nv
from tuner import Journal, Options, Result, Tuner, find_memory


class SimGpu:
    """Rough RTX 3080: 45 MHz/point ramp, driver flattening, power ~ f*V^2, stability limit."""
    name, uuid, power_min, power_default, max_clock = "Sim 3080", "SIM", 100, 320, 2100
    read_offsets = lambda s: list(s.off)
    get_power_limit = lambda s: s.limit
    apply_cap = nv.Gpu.apply_cap

    def __init__(self, headroom=170, watts_at_850=250, low_headroom=None):
        self.mv = [450 + 6.25 * i for i in range(127)]
        self.base = [15 * round(max(210, min(2025, 1230 + (v - 700) * 2.75)) / 15) for v in self.mv]
        self.off, self.limit = [0] * 127, 320
        self.headroom, self.low = headroom, low_headroom
        self.k = watts_at_850 / (1845 * .85 ** 2)
        self.writes, self.max_limit = [], 0

    def read_curve(self):
        f = [b + o for b, o in zip(self.base, self.off)]
        for i in range(1, 127):
            f[i] = max(f[i], f[i - 1])
        for i in range(125, -1, -1):
            f[i] = max(f[i], f[i + 1] - 45)
        return list(zip(self.mv, f))

    def write_offsets(self, off):
        assert len(off) == 127 and all(-1000 <= o <= 300 for o in off)
        self.off = list(off)
        self.writes.append(self.off)

    def apply_stock(self):
        self.write_offsets([0] * 127)

    def set_power_limit(self, w):
        assert self.power_min <= w <= self.power_default
        self.limit = w

    MEM_BASE, MEM_GAP, mem_mode, mem = 9501, 250, None, 0

    def set_mem(self, mhz, testing=False):
        assert 0 <= mhz <= nv.MAX_MEM_MHZ
        self.mem, self.mem_testing = mhz, testing

    def operating_point(self):
        c = self.read_curve()
        top = max(f for _, f in c)
        i = next(i for i, x in enumerate(c) if x[1] == top)
        while self.k * c[i][1] * (c[i][0] / 1000) ** 2 > self.limit:
            i -= 1
        return i, c[i][1], self.k * c[i][1] * (c[i][0] / 1000) ** 2

    def stable(self, i, f):
        room = self.low if self.low is not None and self.limit < self.target else self.headroom
        return f <= self.base[i] + room


class SimLoad:
    def __init__(self, gpu, fail="hang", broken=False):
        self.g, self.fail, self.broken = gpu, fail, broken
        self.fails = self.seconds = 0

    def prepare(self): pass
    def cooldown(self): pass

    mem_limit, mem_peak, needs_shared = 830, 660, False

    def run(self, seconds, mode, max_mv, skip=4):
        if mode in ("ratio", "full") and self.g.mem >= self.mem_limit:
            return Result(self.fail, detail="memory: 3 wrong values")
        if mode == "ratio":
            m = self.g.mem
            real = 9501 + m - (250 if self.needs_shared and self.g.mem_mode == "separate" else 0)
            return Result("pass", 200, 1800, 60, 850, mem_clock=real, speed=600 + 0.06 * (m if m < self.mem_peak
                          else 2 * self.mem_peak - m))
        self.seconds += seconds
        i, f, p = self.g.operating_point()
        if max_mv is not None:
            assert self.g.mv[i] <= max_mv, "ran above the voltage cap"
        if self.broken or not self.g.stable(i, f):
            self.fails += 1
            return Result(self.fail, detail="sim")
        return Result("pass", p, f, 60, self.g.mv[i], mem_clock=9501 + self.g.mem)


class Tuning(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "j.json")

    def go(self, watts=280, gpu=None, load=None, **kw):
        g = gpu or SimGpu()
        g.target = watts
        load = load or SimLoad(g)
        for attempt in range(4):              # what the supervisor does: new process, resume
            try:
                return g, load, Tuner(g, load, Journal(self.path, g.uuid), Options(watts=watts, **kw),
                                      lambda *_: None).tune(resume=attempt > 0)
            except nv.DriverReset:
                g.off, g.limit = [0] * 127, 320
        self.fail("too many resets")

    def test_result_is_stable_and_near_optimal(self):
        for watts in (200, 240, 280, 320):
            for headroom in (60, 120, 170, 220):
                with self.subTest(watts=watts, headroom=headroom):
                    os.path.exists(self.path) and os.remove(self.path)
                    g, load, r = self.go(watts, SimGpu(headroom))
                    i, f, p = g.operating_point()
                    self.assertLessEqual(p, watts)
                    self.assertTrue(g.stable(i, f - 1 + 15))                  # reserve is real
                    best = max((g.base[j] + headroom - 30 for j in range(127) if g.mv[j] <= 1000 and
                                g.k * (g.base[j] + headroom - 30) * (g.mv[j] / 1000) ** 2 <= watts))
                    self.assertGreaterEqual(f, best - 45)
                    self.assertLessEqual(load.fails, 2)
                    self.assertEqual(g.limit, watts)

    def test_broken_at_stock_refuses(self):
        g = SimGpu()
        with self.assertRaisesRegex(nv.SafetyAbort, "STOCK"):
            self.go(gpu=g, load=SimLoad(g, broken=True))
        self.assertFalse(any(any(w) for w in g.writes))                       # no overclock was tried

    def test_weak_lower_curve_backs_off(self):
        g, _, r = self.go(gpu=SimGpu(headroom=170, low_headroom=5))
        strong = SimGpu(170); os.remove(self.path)
        self.assertLess(r["offset"], self.go(gpu=strong)[2]["offset"])

    def test_stuck_slow_is_never_a_result(self):
        g = SimGpu(); load = SimLoad(g)
        load.run = lambda *a: Result("pass", 115, 780, 49, 725)
        with self.assertRaises(nv.StuckSlow):
            self.go(gpu=g, load=load)

    def test_target_outside_range(self):
        for w in (50, 321, float("nan")):
            with self.assertRaises(nv.SafetyAbort):
                self.go(w)

    def test_freeze_is_remembered(self):
        j = Journal(self.path, "SIM")
        j.begin(70, 90)                                                       # PC freezes here
        j2 = Journal(self.path, "SIM")
        self.assertEqual(j2.recovered, [70, 90])
        self.assertEqual((j2.ceiling(68), j2.ceiling(72)), (75, 300))
        self.assertIsNone(Journal(self.path, "SIM").recovered)

    def test_reset_and_wrong_answers_give_the_same_result(self):
        a = self.go()[2]
        os.remove(self.path)
        g = SimGpu()
        b = self.go(gpu=g, load=SimLoad(g, fail="error"))[2]
        self.assertEqual((a["mv"], a["mhz"]), (b["mv"], b["mhz"]))

    def test_ctrl_c_is_not_blamed_on_the_setting(self):
        g = SimGpu(); load = SimLoad(g); n = [0]
        real = load.run
        def run(*a):
            n[0] += 1
            if n[0] == 5: raise KeyboardInterrupt
            return real(*a)
        load.run = run
        with self.assertRaises(KeyboardInterrupt):
            self.go(gpu=g, load=load)
        with open(self.path) as f:
            d = json.load(f)
        self.assertEqual((d["pending"], d["fails"]), (None, []))


class Push(unittest.TestCase):
    setUp = Tuning.setUp

    def memory(self, **kw):
        for _ in range(4):
            g = SimGpu(); load = SimLoad(g, fail=kw.get("fail", "error")); vars(load).update(kw)
            try:
                return find_memory(g, load, Journal(self.path, "SIM"), 875, lambda *_: None), g
            except nv.DriverReset:
                pass
        self.fail("too many resets")

    def test_memory_finds_the_bandwidth_peak(self):
        self.assertIn(self.memory()[0], (650, 700))

    def test_memory_stops_below_errors(self):
        for fail in ("error", "hang"):
            os.path.exists(self.path) and os.remove(self.path)
            x = self.memory(mem_limit=430, mem_peak=2000, fail=fail)[0]
            self.assertTrue(350 <= x < 430, x)

    def test_memory_refuses_drifting_readings(self):
        g = SimGpu(); load = SimLoad(g, fail="error"); real, n = load.run, [0]
        def drifting(*a, **k):
            n[0] += 1
            r = real(*a, **k); r.speed *= 1 - 0.01 * n[0]
            return r
        load.run = drifting
        with self.assertRaisesRegex(nv.SafetyAbort, "drifted"):
            find_memory(g, load, Journal(self.path, "SIM"), 875, lambda *_: None)

    def refine(self, room):
        """room: stable offset per point. Returns the result and its true stability."""
        for _ in range(8):
            g = SimGpu(); g.target = 280; g.mem_mode = "separate"
            g.stable = lambda i, f: f <= g.base[i] + room(i)
            try:
                r = Tuner(g, SimLoad(g), Journal(self.path, "SIM"),
                          Options(watts=280, margin=0, mode="full", mem=300), lambda *_: None).refine(68, 105)
                return r, g
            except nv.DriverReset:
                pass
        self.fail("too many resets")

    def test_refine_finds_faster_lower_voltage(self):
        r, g = self.refine(lambda i: 110 if i >= 68 else 190 if i >= 66 else 100)
        self.assertEqual((r["point"], r["offset"]), (67, 180))
        i, f, p = g.operating_point()
        self.assertTrue(g.stable(i, f) and p <= 280)

    def test_refine_keeps_start_when_nothing_is_faster(self):
        r, _ = self.refine(lambda i: 110)
        self.assertEqual((r["point"], r["offset"]), (68, 105))

    def test_memory_uses_the_mode_that_works(self):
        self.assertEqual(self.memory(needs_shared=True)[1].mem_mode, "shared")

    def test_core_ends_on_the_edge(self):
        for watts in (260, 280):
            for headroom in (100, 170):
                os.path.exists(self.path) and os.remove(self.path)
                for attempt in range(6):
                    g = SimGpu(headroom); g.target = watts; g.mem_mode = "separate"
                    o = Options(watts=watts, margin=0, mode="full", prove=True, mem=500)
                    try:
                        r = Tuner(g, SimLoad(g), Journal(self.path, "SIM"), o, lambda *_: None).tune(attempt > 0)
                        break
                    except nv.DriverReset:
                        pass
                i, f, p = g.operating_point()
                self.assertTrue(p <= watts and g.stable(i, f))
                up = f + 15
                self.assertTrue(not g.stable(i, up) or g.k * up * (g.mv[i] / 1000) ** 2 > watts, (watts, headroom, r))
                self.assertEqual(r["mem"], 500)

    def test_memory_error_lowers_memory_not_core(self):
        g = SimGpu(); g.target = 280; g.mem_mode = "separate"
        load = SimLoad(g, fail="error"); load.mem_limit = 470
        r = Tuner(g, load, Journal(self.path, "SIM"),
                  Options(watts=280, margin=0, mode="full", mem=500), lambda *_: None).tune()
        self.assertEqual(r["mem"], 450)


class WipingDriver(nv.Gpu):
    """Behaves like driver 621.47: any memory change resets the core curve."""
    uuid = "U"

    def __init__(self, shared=False):
        self.off, self.units, self.shared, self.limit = [0.0] * 127, {0: 0, 2: 0}, shared, 278

    def _mem_offset(self, pstate, units=None):
        if units is not None:
            self.off = [0.0] * 127
            self.units[pstate] = units
            if self.shared:
                self.units = {0: units, 2: units}
        return self.units[pstate]

    def read_offsets(self): return list(self.off)
    def write_offsets(self, o): self.off = list(o)
    def get_power_limit(self): return self.limit


class MemoryWipesCurve(unittest.TestCase):
    curve = [0.0] * 60 + [150.0] + [-100.0] * 66

    def test_curve_survives_memory_change(self):
        g = WipingDriver(); g.write_offsets(self.curve)
        g.set_mem(500, testing=True)
        self.assertEqual((g.read_offsets(), g.read_mem()), (self.curve, [1000, 1500]))
        g.set_mem(500)
        self.assertEqual((g.read_offsets(), g.read_mem()), (self.curve, [1000, 1000]))

    def test_restore_brings_back_both(self):
        g = WipingDriver(); g.write_offsets(self.curve); snap = g.snapshot()
        g.set_mem(700, testing=True); g.write_offsets([0.0] * 127)
        g.restore(snap)
        self.assertEqual((g.read_offsets(), g.read_mem()), (self.curve, [0, 0]))

    def test_shared_driver_is_noticed(self):
        g = WipingDriver(shared=True); g.mem_mode = "separate"
        with self.assertRaises(nv.SafetyAbort):
            g.set_mem(100, testing=True)
        g.mem_mode = "shared"
        g.set_mem(100, testing=True)
        self.assertEqual(g.read_mem(), [700, 700])


class Guards(unittest.TestCase):
    def test_write_guard(self):
        g = nv.Gpu.__new__(nv.Gpu)            # no hardware behind it: must raise before any call
        for bad in ([0] * 126, [301] + [0] * 126, [float("nan")] * 127, [-1001] * 127):
            with self.assertRaises(nv.SafetyAbort):
                g.write_offsets(bad)
        g.power_min, g.power_default = 100, 320
        for w in (99, 321, float("nan")):
            with self.assertRaises(nv.SafetyAbort):
                g.set_power_limit(w)
        for m in (-1, 1501, float("nan")):
            with self.assertRaises(nv.SafetyAbort):
                g.set_mem(m)

    def test_cap_never_allows_higher_voltage(self):
        g = SimGpu()
        stock = g.read_curve()
        for idx in range(48, 89):
            for off in range(0, 251, 15):
                g.write_offsets(nv.cap_offsets(stock, idx, off))
                g.base = [b + random.choice((-15, 0, 15)) for b in g.base]    # temperature drift
                g.base[idx] = stock[idx][1]
                g.limit = 1e9
                self.assertLessEqual(g.operating_point()[0], idx)
                g.base = [b for _, b in stock]


class Profiles(unittest.TestCase):
    def test_roundtrip_and_occupied_slot(self):
        live, off = [(450 + 6.25 * i, 1800.0) for i in range(127)], [-300.0] * 127
        old = "[Startup]\nFormat=2\n[Profile2]\nFormat=2\nVFCurve=00\n[Defaults]\nFormat=2\n"
        new = afterburner.add_profile(old, 4, live, off, 87)
        self.assertTrue(new.startswith(old))
        raw = bytes.fromhex(new.split("VFCurve=")[2].split("\n")[0])
        self.assertEqual((len(raw), struct.unpack_from("<3f", raw, 12)), (3224, (450.0, 2100.0, -300.0)))
        with self.assertRaises(ValueError):
            afterburner.add_profile(old, 2, live, off, 87)
        self.assertIn("MemClkBoost=650000", afterburner.add_profile(old, 5, live, off, 87, mem=650))
        self.assertIn("[Defaults]", afterburner.add_profile(old, 2, live, off, 87, True))


if __name__ == "__main__":
    unittest.main()
