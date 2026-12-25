"""AutoOC: find the highest stable GPU clock inside a power budget.

    python autooc.py status             show the GPU's current state (changes nothing)
    python autooc.py tune 280           tune for 280 W
    python autooc.py sweep 300 260 220  tune several wattages and compare their speed
    python autooc.py push 280           memory and core to the very edge, no reserve
    python autooc.py apply              re-apply the last result, e.g. after a reboot
    python autooc.py stock              stock curve and default power limit
    python autooc.py save-profile 4     store the last result in an Afterburner slot
"""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from statistics import median

import afterburner
from nv import DriverReset, Gpu, GpuError, SafetyAbort, StuckSlow
from tuner import Journal, Options, Result, Tuner, find_memory

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
RESULT = os.path.join(STATE, "result.json")
MAXED = os.path.join(STATE, "max.json")            # result of "push": fastest, no reserve
SWEEP = os.path.join(STATE, "sweep")
JOURNAL = os.path.join(STATE, "journal.json")
SESSION = os.path.join(STATE, "session.json")      # exists only while a tune is running
HEARTBEAT = os.path.join(STATE, "heartbeat")
STOP = os.path.join(STATE, "stop")                 # create this file to stop a tune cleanly


def is_admin():
    return bool(C.windll.shell32.IsUserAnAdmin())


class Tee:
    """Copies everything printed to state/last-run.log, flushed line by line."""

    def __init__(self, path, mode):
        self.out, self.f = sys.stdout, open(path, mode, encoding="utf-8", buffering=1)

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def beat():
    if os.path.exists(STOP):
        os.remove(STOP)
        raise KeyboardInterrupt
    with open(HEARTBEAT, "w") as f:
        f.write(str(time.time()))


class Load:
    """Runs stress.py and watches the sensors. Any limit breach kills the load at once."""

    def __init__(self, gpu, opts, ref):
        self.gpu, self.o, self.ref = gpu, opts, ref
        self.proc = None

    def _spawn(self, *args):
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "stress.py"), *args],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.events, self.last = [], time.monotonic()
        proc, events = self.proc, self.events

        def read():
            for line in proc.stdout:
                try:
                    events.append(json.loads(line) | {"t": time.monotonic()})
                except ValueError:
                    events.append({"event": "crash", "detail": line.strip()[:200]})
                self.last = time.monotonic()
        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                pass                      # stuck in the driver; it goes away after the reset

    def check_temps(self, s):
        o = self.o
        for key, limit in (("temp", o.temp_limit), ("hotspot", o.hotspot_limit), ("memory", o.memory_limit)):
            if s[key] is not None and s[key] >= limit:
                self.stop()
                raise SafetyAbort(f"{key} reached {s[key]:.0f} C (limit {limit} C).")
        if s["hw_slow"]:
            self.stop()
            raise SafetyAbort("The GPU's own hardware protection kicked in.")

    def _failure(self):
        for e in list(self.events):
            if e["event"] == "error":
                return Result("error", detail=e["detail"])
            if e["event"] == "crash":
                return Result("hang", detail=e["detail"])
        if self.proc.poll() is not None:
            return Result("hang", detail=f"load exited with code {self.proc.returncode}")
        return None

    def prepare(self):
        self._spawn("ref", self.ref)
        t0 = time.monotonic()
        try:
            while self.proc.poll() is None:
                beat()
                self.check_temps(self.gpu.sample())
                if time.monotonic() - t0 > 90:
                    raise SafetyAbort("Building the reference answers timed out.")
                time.sleep(0.25)
        finally:
            self.stop()
        self.reader.join(5)
        if self.proc.returncode or not os.path.exists(self.ref):
            raise SafetyAbort(f"The load could not start: {self.events[-1:]}")

    def run(self, seconds, mode, max_mv, skip=4):
        self._spawn("run", self.ref, mode)
        t0, start, samples, high_v = time.monotonic(), None, [], 0
        try:
            while True:
                beat()
                bad = self._failure()
                if bad:
                    return bad
                now = time.monotonic()
                if start is None and any(e["event"] == "start" for e in self.events):
                    start = now
                if now - self.last > (4 if start else 30):
                    return Result("hang", detail="the GPU stopped answering")
                try:
                    s = self.gpu.sample()
                except GpuError as e:
                    return Result("hang", detail=f"driver lost: {e}")
                self.check_temps(s)
                high_v = high_v + 1 if max_mv and s["mv"] > max_mv + 13 else 0
                if high_v >= 4:
                    raise SafetyAbort(f"Voltage is {s['mv']:.0f} mV but the cap is {max_mv:.0f} mV.")
                if start and now - start > skip:
                    samples.append(s)
                if start and now - start >= seconds:
                    break
                if start and seconds >= 60:          # a silent long check looks like a freeze
                    left = int(seconds - (now - start))
                    sys.__stdout__.write(f"\r  testing... {left // 60}:{left % 60:02d} left, "
                                         f"{s['clock']} MHz, {s['power']:.0f} W, {s['temp']} C   ")
                    sys.__stdout__.flush()
                time.sleep(0.25)
        finally:
            self.stop()
            if seconds >= 60:
                sys.__stdout__.write("\r" + " " * 70 + "\r")
        self.reader.join(5)
        for e in self.events:                     # an error may have landed right at the end
            if e["event"] in ("error", "crash"):
                return Result("error" if e["event"] == "error" else "hang", detail=e["detail"])
        # 'mixed' mode has pauses. Power is averaged over the busier half so they don't hide it;
        # clock and voltage use the median so short dips don't look like power throttling.
        top = sorted(samples, key=lambda s: s["power"])[len(samples) // 2:]
        done = [e for e in self.events if e["event"] == "ok" and start and e["t"] - start > skip and "batches" in e]
        speed = ((done[-1]["batches"] - done[0]["batches"]) / (done[-1]["t"] - done[0]["t"])) if len(done) > 1 else 0
        if mode == "ratio" and len(done) > 1:
            d = {k: done[-1][k] - done[0][k] for k in ("gb", "batches", "t_mem", "t_core")}
            clock = median(s["clock"] for s in samples)
            speed = (d["gb"] / d["t_mem"]) / (d["batches"] / d["t_core"] / clock)    # GB/s per core speed
        return Result("pass", sum(s["power"] for s in top) / len(top), median(s["clock"] for s in samples),
                      max(s["temp"] for s in samples), median(s["mv"] for s in samples), speed=speed,
                      mem_clock=median(s.get("mem_clock", 0) for s in samples))

    def cooldown(self):
        for _ in range(5):
            beat()
            time.sleep(1)


# ---- watchdog -----------------------------------------------------------------------
def watchdog(pid):
    """Separate process. If the tuner dies or freezes, put the original settings back."""
    k = C.windll.kernel32
    k.OpenProcess.restype = C.c_void_p
    h = C.c_void_p(k.OpenProcess(0x00100001, False, pid))        # SYNCHRONIZE | TERMINATE
    while os.path.exists(SESSION):
        dead = not h.value or k.WaitForSingleObject(h, 2000) == 0
        frozen = time.time() - os.path.getmtime(HEARTBEAT) > 60
        if not os.path.exists(SESSION):
            return
        if dead or frozen:
            if not dead:
                k.TerminateProcess(h, 1)
                time.sleep(2)
            restore_session()
            return


def restore_session():
    with open(SESSION) as f:
        snap = json.load(f)
    Gpu().restore(snap)
    os.remove(SESSION)


# ---- commands ------------------------------------------------------------------------
def need_admin():
    if not is_admin():
        sys.exit("Changing the power limit needs Administrator rights. Double-click AutoOC.cmd instead.")


def need_no_afterburner():
    if afterburner.running():
        sys.exit("Close MSI Afterburner first (also in the system tray). Two tools must not edit the curve at once.")


def cmd_status(_):
    g = Gpu()
    s, off = g.sample(), g.read_offsets()
    curve = g.read_curve()
    top = max(c for _, c in curve)
    mv = next(v for v, c in curve if c == top)
    print(f"{g.name}\n  now:     {s['clock']} MHz, {s['mv']:.0f} mV, {s['power']:.0f} W")
    print(f"  temps:   core {s['temp']} C, hotspot {s['hotspot'] or 0:.0f} C, memory {s['memory'] or 0:.0f} C")
    print(f"  limit:   {g.get_power_limit():.0f} W (allowed {g.power_min:.0f}-{g.power_default:.0f} W)")
    print(f"  curve:   {'stock' if not any(off) else 'modified'}, tops out at {top:.0f} MHz @ {mv:.0f} mV")


RESET_CODE, SLOW_CODE = 75, 76
MAX_RESETS = 3
ORIGINAL = os.path.join(STATE, "original.json")    # your settings from before the first reset


def restart_gpu_device():
    """Same as disabling and enabling the GPU in Device Manager. Clears a stuck low-power state."""
    ps = ("$d = Get-PnpDevice -Class Display | Where-Object InstanceId -like 'PCI\\VEN_10DE*';"
          "if (@($d).Count -ne 1) { exit 1 };"
          "pnputil /restart-device $d.InstanceId; Start-Sleep 8;"
          "if ((Get-PnpDevice -InstanceId $d.InstanceId).Status -ne 'OK')"
          " { pnputil /enable-device $d.InstanceId; Start-Sleep 8 };"
          "if ((Get-PnpDevice -InstanceId $d.InstanceId).Status -ne 'OK') { exit 1 }")
    return subprocess.run(["powershell", "-NoProfile", "-Command", ps]).returncode == 0


FAIL_CODE, STOP_CODE = 3, 130


def supervise(args, max_resets=MAX_RESETS, original=False):
    """Run one job in a child process, continuing in a fresh one after each driver reset.
    Returns the exit code: 0 done, 3 stopped by a safety limit, 130 stopped by the user."""
    extra, resets, restarted = [], 0, False
    env = dict(os.environ)
    if original:
        env["AUTOOC_ORIGINAL"] = ORIGINAL
    while True:
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), *args,
                                  *(e for e in extra if e not in args)], env=env)
        while True:
            try:
                code = child.wait()
                break
            except KeyboardInterrupt:       # the child gets Ctrl+C too and cleans up
                pass
        if code == SLOW_CODE:
            if restarted or not restart_gpu_device():
                print("The GPU is stuck in slow mode. Restart the PC, then run the same command again"
                      + (" with --resume." if args[0] == "_tune" else "."))
                return 1
            restarted = True
        elif code != RESET_CODE:
            return code
        env["AUTOOC_ORIGINAL"] = ORIGINAL       # later runs restore to this, not to what they find
        extra = ["--resume", "--yes"]
        if code == SLOW_CODE:
            continue
        resets, restarted = resets + 1, False
        for _ in range(60):                 # the watchdog is restoring the original settings
            if not os.path.exists(SESSION):
                break
            time.sleep(1)
        else:
            print("Could not restore your settings. Restart the PC: that resets the GPU to normal.")
            return 1
        if resets == max_resets:
            print(f"GPU reset {resets} of at most {max_resets}: stopped to be safe. Your original settings are back.")
            return RESET_CODE
        print(f"\nThe GPU hung at that setting and Windows reset it. That is how the limit is found.\n"
              f"Continuing below it (reset {resets} of at most {max_resets}) after a 1 minute rest...")
        time.sleep(60)                      # idle time lets the driver leave its slow mode by itself


def cmd_tune(a):
    need_admin()
    sys.exit(supervise(["_tune", *sys.argv[2:]]))


def open_log(append):
    os.makedirs(STATE, exist_ok=True)
    path = os.path.join(STATE, "last-run.log")
    if not append:
        open(path, "w").close()
    sys.stdout = sys.stderr = Tee(path, "a")


def recover_session():
    if os.path.exists(SESSION):
        print("A previous run did not finish cleanly.")
        restore_session()
        sys.exit("Its original settings are back. Start again.")


def close_afterburner():
    if not afterburner.close():
        sys.exit("Could not close MSI Afterburner. Close it from the system tray and start again.")


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())


def guarded(g, opts, work, keep):
    """Run work(load) with the watchdog on. The original settings come back afterwards, unless
    it succeeded and keep is set. Returns (exit code, result)."""
    if os.environ.get("AUTOOC_ORIGINAL") and os.path.exists(ORIGINAL):
        with open(ORIGINAL) as f:
            snap = json.load(f)
    else:
        snap = g.snapshot()
        save_json(ORIGINAL, snap)
    g.write_offsets(snap["offsets"])       # rehearse a harmless write before anything else
    beat()
    save_json(SESSION, snap)
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "_watchdog", str(os.getpid())],
                     creationflags=0x00000008 | 0x00000200,        # detached: survives closing the window
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    C.windll.kernel32.SetThreadExecutionState(0x80000001)          # no sleep while tuning
    load = Load(g, opts, os.path.join(tempfile.mkdtemp(prefix="autooc-"), "ref.npz"))
    code, out = 1, None
    try:
        out = work(load)
        code = 0
    except KeyboardInterrupt:
        code = STOP_CODE
        print("\nStopped by you.")
    except DriverReset:
        code = RESET_CODE
    except StuckSlow as e:
        code = SLOW_CODE
        print(f"\nThe GPU is stuck in slow mode after a reset ({e}).\n"
              "Restarting the GPU device to fix it. The screen goes black for a few seconds.")
    except (SafetyAbort, GpuError) as e:
        code = FAIL_CODE
        print(f"\nSTOPPED: {e}")
    finally:
        load.stop()
        if code == RESET_CODE:
            os._exit(RESET_CODE)           # SESSION stays: the watchdog restores from a fresh process
        if code or not keep:
            g.restore(snap)
            if code:
                print("Your original curve and power limit are back.")
        if os.path.exists(SESSION):
            os.remove(SESSION)
    return code, out


def cmd_tune_child(a):
    need_admin()
    open_log(append=a.resume or a.out)
    recover_session()
    g = Gpu()
    opts = Options(watts=a.watts, margin=a.margin, max_mv=a.max_mv, validate_s=a.validate * 60)
    if not g.power_min <= a.watts <= g.power_default:
        sys.exit(f"Target must be between {g.power_min:.0f} and {g.power_default:.0f} W.")
    if not a.resume and not a.out:
        print(f"""
{g.name}: find the fastest stable clock within {a.watts:.0f} W (about 10-20 min)

  Do now:   save your work, close games and browsers
  Expect:   loud fans, maybe a black screen for a few seconds
  If the PC freezes: restart it. Settings reset by themselves.
  To stop:  Ctrl+C. Your old settings come back.""")
        if afterburner.running():
            print("  Note:     MSI Afterburner will be closed. Open it again afterwards.")
    if not a.yes and input("\nType YES to start: ").strip().upper() != "YES":
        return
    close_afterburner()
    if os.path.exists(STOP) and not a.out:
        os.remove(STOP)
    journal, t0 = Journal(JOURNAL, g.uuid), time.time()
    code, res = guarded(g, opts, lambda load: Tuner(g, load, journal, opts).tune(a.resume), keep=True)
    if code:
        sys.exit(code)
    save_json(a.out or RESULT, res)
    if a.out:
        print(f"\n{res['watts']:.0f} W: {res['mhz']:.0f} MHz @ {res['mv']:.0f} mV")
        return
    print(f"""
DONE in {(time.time() - t0) / 60:.0f} min. Active now, until you reboot:

  {res['mhz']:.0f} MHz @ {res['mv']:.0f} mV, limit {res['watts']:.0f} W
  Measured under load: {res['real_clock']} MHz, {res['real_power']} W, {res['temp']} C

  1. Play your heaviest game for an evening.
  2. No crashes? Keep it:   python autooc.py save-profile 4
     Crashed?    Go safer:  python autooc.py tune {res['watts']:.0f} --margin 45""")


# ---- wattage sweep ---------------------------------------------------------------------
BENCH_S, BENCH_SKIP = 75, 30


def sweep_file(watts, kind=""):
    return os.path.join(SWEEP, f"{watts:g}{kind}.json")


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def cmd_bench_child(a):
    """Measure real work per second at one tuned setting, or at stock with the same limit."""
    need_admin()
    open_log(append=True)
    recover_session()
    g = Gpu()
    res = None if a.stock else load_json(sweep_file(a.watts))

    def work(load):
        g.apply_stock()
        g.set_power_limit(a.watts)
        load.prepare()
        if res:
            put(g, res)
        r = load.run(BENCH_S, "steady", res and res["mv"], skip=BENCH_SKIP)
        if r.status == "hang":
            raise DriverReset(r.detail)
        if r.status != "pass":
            raise SafetyAbort(f"wrong answers during the speed test ({r.detail})")
        if r.mv < 800 and r.power < 0.85 * a.watts and r.clock < 1000:
            raise StuckSlow(f"only {r.clock:.0f} MHz")
        return r
    code, r = guarded(g, Options(watts=a.watts), work, keep=False)
    if code:
        sys.exit(code)
    save_json(sweep_file(a.watts, "-stock" if a.stock else "-speed"),
              {"speed": r.speed, "clock": r.clock, "power": r.power, "temp": r.temp})
    print(f"  {a.watts:.0f} W {'stock' if a.stock else 'tuned'}: {r.speed:.2f} batches/s, "
          f"{r.clock:.0f} MHz, {r.power:.0f} W, {r.temp:.0f} C")


def sweep_table(watts):
    """Text table, everything compared with the highest wattage that has a result."""
    rows = [(w, load_json(sweep_file(w)), load_json(sweep_file(w, "-speed"))) for w in watts]
    top = next((s for _, _, s in rows if s), None)
    if not top:
        return "No results to compare."
    out = ["", " Limit  Setting               Real clock  Power  Temp   Speed    Heat   Work per watt",
           " -----  --------------------  ----------  -----  ----  ------  ------  -------------"]

    def line(w, setting, s):
        pct = lambda k: (s[k] / top[k] - 1) * 100
        eff = (s["speed"] / s["power"]) / (top["speed"] / top["power"]) * 100 - 100
        return (f" {w:3.0f} W  {setting:<20}  {s['clock']:6.0f} MHz  {s['power']:3.0f} W  {s['temp']:2.0f} C  "
                f"{pct('speed'):+5.1f}%  {pct('power'):+5.1f}%  {eff:+12.1f}%")
    for w, r, s in rows:
        if r and s:
            out.append(line(w, f"{r['mhz']:.0f} MHz @ {r['mv']:.0f} mV", s))
        else:
            out.append(f" {w:3.0f} W  " + ("tuned, but the speed test failed" if r else "no stable result"))
    stock = load_json(sweep_file(watts[0], "-stock"))
    if stock:
        out.append(line(watts[0], "stock (not tuned)", stock))
    return "\n".join(out)


def cmd_sweep(a):
    need_admin()
    open_log(append=False)
    recover_session()
    g = Gpu()
    watts = sorted(set(a.watts), reverse=True)
    if not all(g.power_min <= w <= g.power_default for w in watts):
        sys.exit(f"Every wattage must be between {g.power_min:.0f} and {g.power_default:.0f} W.")
    last = load_json(RESULT)
    if last and last["uuid"] == g.uuid and last["watts"] in watts and not a.fresh:
        if not os.path.exists(sweep_file(last["watts"])):
            save_json(sweep_file(last["watts"]), last)
    todo = [w for w in watts if a.fresh or not os.path.exists(sweep_file(w))]
    print(f"""
{g.name}: compare {', '.join(f'{w:g}' for w in watts)} W

  Takes:    about {15 * len(todo) + 2 * len(watts) + 2} min. {len(watts) - len(todo)} already tuned.
  Do now:   save your work, close games and browsers
  Expect:   loud fans, maybe a few short black screens
  To stop:  Ctrl+C. Finished wattages are kept, and your settings come back.""")
    if not a.yes and input("\nType YES to start: ").strip().upper() != "YES":
        return
    close_afterburner()
    if os.path.exists(STOP):
        os.remove(STOP)
    save_json(ORIGINAL, g.snapshot())
    try:
        for n, w in enumerate(todo, 1):
            print(f"\n===== {w:g} W ({n} of {len(todo)}) =====")
            path = sweep_file(w)
            if os.path.exists(path):
                os.remove(path)
            code = supervise(["_tune", f"{w:g}", "--yes", "--out", path], original=True)
            if code not in (0, FAIL_CODE):          # a safety stop only rules out this wattage
                sys.exit("\nSweep stopped. Run the same command to continue.")
        print("\n===== Speed test =====")
        for w, stock in [(watts[0], True)] + [(w, False) for w in watts if os.path.exists(sweep_file(w))]:
            path = sweep_file(w, "-stock" if stock else "-speed")
            if os.path.exists(path):
                os.remove(path)
            code = supervise(["_bench", f"{w:g}", *(["--stock"] if stock else [])], max_resets=1, original=True)
            if code not in (0, FAIL_CODE, RESET_CODE):
                sys.exit("\nSweep stopped. Run the same command to continue.")
    finally:
        ok = subprocess.run([sys.executable, os.path.abspath(__file__), "_restore"]).returncode == 0
        print("\nYour original settings are back." if ok else
              "\nCould not restore your settings. Restart the PC: that resets the GPU to normal.")
    print(sweep_table(watts))
    print("\nSWEEP DONE. Speed and heat are compared with the top row.\n"
          "Keep one:  python autooc.py save-profile 2 --watts 240")


def cmd_restore(_):
    need_admin()
    Gpu().restore(load_json(ORIGINAL))


# ---- push: memory and core to the edge ---------------------------------------------------
def cmd_push(a):
    need_admin()
    sys.exit(supervise(["_push", *sys.argv[2:]], max_resets=5))


def cmd_push_child(a):
    need_admin()
    open_log(append=a.resume)
    recover_session()
    g = Gpu()
    base = last_result(g)
    if base["watts"] != a.watts:
        sys.exit(f"Tune {a.watts:g} W first: python autooc.py tune {a.watts:g}")
    start = load_json(MAXED) or base if a.deep else base
    if not a.resume:
        print(f"""
{g.name}: push memory and core to the edge at {a.watts:.0f} W (about 45 min)

  Do now:   save your work, close games and browsers
  Also:     pause Wallpaper Engine and similar programs, they use the GPU too
  Expect:   several black screens. A full PC freeze is possible: just restart it.
  To stop:  Ctrl+C. Your old settings come back.
  Result:   has no safety reserve, so some games may crash with it.""")
    if not a.yes and input("\nType YES to start: ").strip().upper() != "YES":
        return
    close_afterburner()
    if os.path.exists(STOP):
        os.remove(STOP)
    j = Journal(JOURNAL, g.uuid)
    if not a.resume:
        j.data.update(push=None, progress=None, proven=None)
        j.end()
    opts = Options(watts=a.watts, margin=0, validate_s=a.validate * 60, mode="full", prove=True)

    def work(load):
        state = j.data.get("push")
        if not state:
            print("\n[Memory] Raising the memory clock, measuring real bandwidth")
            g.set_power_limit(a.watts)
            g.write_offsets(base["offsets"])
            x = find_memory(g, _NoRef(load), j, base["mv"], print)
            state = j.data["push"] = {"mem": x, "mode": g.mem_mode}
            j.end()
        g.mem_mode = state["mode"]
        if a.deep:
            print(f"\n[Core] Looking for a faster setting at lower voltage, memory +{state['mem']} MHz")
        opts.mem = min(state["mem"], max(0, j.mem_ceiling()))
        if a.deep:
            res = Tuner(g, load, j, opts).refine(start["point"], start["offset"])
        else:
            print(f"\n[Core] Pushing the core with memory at +{opts.mem} MHz")
            res = Tuner(g, load, j, opts).tune(resume=bool(j.data.get("progress")))
        print("\n[Compare] Old setting against new, same test")
        runs = {}
        for name, s in (("old", base), ("new", res), ("new", res), ("old", base)):     # cancels drift
            g.write_offsets(s["offsets"])
            g.set_mem(s.get("mem", 0), testing=True)
            for mode, label in (("steady", "core"), ("ratio", "memory")):
                r = load.run(BENCH_S, mode, s["mv"], skip=BENCH_SKIP)
                if r.status == "hang":
                    raise DriverReset(r.detail)
                if r.status != "pass":
                    raise SafetyAbort(f"{name} setting failed the comparison ({r.detail})")
                runs.setdefault(name, {}).setdefault(label, []).append(vars(r))
                print(f"  {name}  {label:<6}  {r.speed:9.2f}  {r.clock:.0f} MHz core, {r.mem_clock:.0f} MHz memory, {r.power:.0f} W, {r.temp:.0f} C")
        res["compare"] = runs
        put(g, res)                                # the comparison ended on the old setting
        return res
    code, res = guarded(g, opts, work, keep=True)
    if code:
        sys.exit(code)
    save_json(MAXED, res)
    total = lambda name, label, key: sum(r[key] for r in res["compare"][name][label])
    gain = lambda label, key="speed": (total("new", label, key) / total("old", label, key) - 1) * 100
    print(f"""
PUSH DONE. Active now, until you reboot:

  Core:    {res['mhz']:.0f} MHz @ {res['mv']:.0f} mV   ({gain('core', 'clock'):+.1f}% real clock, {gain('core'):+.1f}% work done)
  Memory:  +{res['mem']} MHz            ({gain('memory'):+.1f}% bandwidth)
  Limit:   {res['watts']:.0f} W""")
    try:
        afterburner.save(a.slot, g.read_curve(), g.read_offsets(), int(res["watts"] / g.power_default * 100),
                         os.path.join(STATE, "afterburner-backup"), a.overwrite, res["mem"])
        print(f"  Saved to Afterburner slot {a.slot}.")
    except (ValueError, OSError) as e:
        print(f"  Not saved to Afterburner: {e}")


class _NoRef:
    """The memory test checks itself, so it needs no reference file."""

    def __init__(self, load):
        self.load = load
        self.cooldown = load.cooldown

    def run(self, *a, **k):
        if not os.path.exists(self.load.ref):
            self.load.prepare()
        return self.load.run(*a, **k)


def last_result(g, watts=None, maxed=False):
    res = load_json(MAXED if maxed else sweep_file(watts) if watts else RESULT)
    if not res:
        sys.exit("No result for that yet. Run a tune or sweep first.")
    if res["uuid"] != g.uuid:
        sys.exit("The saved result belongs to a different GPU.")
    return res


def put(g, res):
    g.set_power_limit(res["watts"])
    g.write_offsets(res["offsets"])
    g.set_mem(res.get("mem", 0))


def cmd_apply(a):
    need_admin()
    need_no_afterburner()
    g = Gpu()
    res = last_result(g, a.watts, a.max)
    put(g, res)
    print(f"Applied {res['mhz']:.0f} MHz @ {res['mv']:.0f} mV, {res['watts']:.0f} W. Lasts until reboot.")


def cmd_stock(_):
    need_admin()
    g = Gpu()
    g.apply_stock()
    g.set_power_limit(g.power_default)
    g.set_mem(0)
    print("Stock curve and default power limit are active.")


def cmd_save(a):
    need_admin()
    need_no_afterburner()
    g = Gpu()
    res = last_result(g, a.watts, a.max)
    put(g, res)                    # the live curve must match what gets stored
    try:
        backup = afterburner.save(a.slot, g.read_curve(), g.read_offsets(),
                                  int(res["watts"] / g.power_default * 100),
                                  os.path.join(STATE, "afterburner-backup"), a.overwrite, res.get("mem", 0))
    except ValueError as e:
        sys.exit(str(e))
    print(f"Saved to Afterburner slot {a.slot}. Backup: {backup}\nOpen Afterburner, click {a.slot}, then Apply.")


def add_tune_args(t, f):
    t.add_argument("watts", type=float)
    t.add_argument("--margin", type=int, choices=range(15, 106, 15), default=30, help="MHz kept in reserve")
    t.add_argument("--max-mv", type=float, default=1000, help="never use a higher voltage point than this")
    t.add_argument("--validate", type=int, default=5, choices=range(2, 121), metavar="MIN",
                   help="minutes for the final check (default 5)")
    t.add_argument("--yes", action="store_true", help="start without asking")
    t.add_argument("--resume", action="store_true", help="continue an interrupted tune")
    t.add_argument("--out", help=argparse.SUPPRESS)
    t.set_defaults(f=f)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_watchdog":
        return watchdog(int(sys.argv[2]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(f=cmd_status)
    for name, f in (("tune", cmd_tune), ("_tune", cmd_tune_child)):
        add_tune_args(sub.add_parser(name), f)
    s = sub.add_parser("sweep", help="tune several wattages and compare them")
    s.add_argument("watts", type=float, nargs="+")
    s.add_argument("--yes", action="store_true", help="start without asking")
    s.add_argument("--fresh", action="store_true", help="tune again even where a result exists")
    s.set_defaults(f=cmd_sweep)
    s = sub.add_parser("_bench")
    s.add_argument("watts", type=float)
    for flag in ("--stock", "--resume", "--yes"):
        s.add_argument(flag, action="store_true")
    s.set_defaults(f=cmd_bench_child)
    for name, f in (("push", cmd_push), ("_push", cmd_push_child)):
        s = sub.add_parser(name)
        s.add_argument("watts", type=float)
        s.add_argument("--deep", action="store_true", help="second pass: also try lower voltages")
        s.add_argument("--overwrite", action="store_true", help="replace what is in the slot")
        s.add_argument("--slot", type=int, choices=range(1, 6), default=5, help="free Afterburner slot to save to")
        s.add_argument("--validate", type=int, default=10, choices=range(2, 121), metavar="MIN")
        s.add_argument("--yes", action="store_true")
        s.add_argument("--resume", action="store_true")
        s.set_defaults(f=f)
    sub.add_parser("_restore").set_defaults(f=cmd_restore)
    s = sub.add_parser("apply")
    s.add_argument("--watts", type=float, help="use the sweep result for this wattage")
    s.add_argument("--max", action="store_true", help="use the push result")
    s.set_defaults(f=cmd_apply)
    sub.add_parser("stock").set_defaults(f=cmd_stock)
    s = sub.add_parser("save-profile")
    s.add_argument("slot", type=int, choices=range(1, 6))
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--watts", type=float, help="use the sweep result for this wattage")
    s.add_argument("--max", action="store_true", help="use the push result")
    s.set_defaults(f=cmd_save)
    a = p.parse_args()
    try:
        a.f(a)
    except (GpuError, SafetyAbort) as e:
        sys.exit(f"STOPPED: {e}")


if __name__ == "__main__":
    main()
