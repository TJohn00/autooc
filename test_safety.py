"""Sensor cut-offs, hang detection and watchdog, with a fake load and fake GPU."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import autooc
from nv import GpuError, SafetyAbort
from tuner import Options

FAKE = '''
import json, sys, time
say = lambda **k: print(json.dumps(k), flush=True)
say(event="start")
for i in range(1000):
    if "BEHAVIOUR" == "error" and i == 5: say(event="error", detail="wrong"); sys.exit(3)
    if "BEHAVIOUR" == "exit" and i == 5: sys.exit(1)
    if "BEHAVIOUR" == "silent" and i == 5: time.sleep(60)
    say(event="ok", batches=i * 2); time.sleep(0.1)
'''


class FakeGpu:
    def __init__(self, **kw):
        self.s = dict(power=250, clock=1800, temp=60, mv=850, hotspot=70, memory=70, hw_slow=False) | kw

    def sample(self):
        if self.s["power"] is None:
            raise GpuError("lost")
        return self.s


class LoadWatching(unittest.TestCase):
    def go(self, behaviour="ok", seconds=6, max_mv=850, **sensors):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "stress.py"), "w") as f:
            f.write(FAKE.replace("BEHAVIOUR", behaviour))
        with mock.patch.multiple(autooc, HERE=d, HEARTBEAT=os.path.join(d, "hb")):
            self.load = autooc.Load(FakeGpu(**sensors), Options(watts=280), "x")
            try:
                return self.load.run(seconds, "mixed", max_mv)
            finally:
                self.assertIsNotNone(self.load.proc.poll(), "load was left running")

    def test_pass(self):
        r = self.go()
        self.assertEqual((r.status, r.power, r.clock), ("pass", 250, 1800))
        self.assertAlmostEqual(r.speed, 20, delta=1.5)        # 2 batches every 0.1 s

    def test_wrong_answer(self):
        self.assertEqual(self.go("error").status, "error")

    def test_worker_dies(self):
        self.assertEqual(self.go("exit").status, "hang")

    def test_silence_is_a_hang(self):
        t = time.time()
        self.assertEqual(self.go("silent", seconds=30).status, "hang")
        self.assertLess(time.time() - t, 10)

    def test_driver_lost(self):
        self.assertEqual(self.go(power=None).status, "hang")

    def test_limits_abort(self):
        for bad in (dict(temp=80), dict(hotspot=98), dict(memory=100), dict(hw_slow=True), dict(mv=880)):
            with self.subTest(bad), self.assertRaises(SafetyAbort):
                self.go(**bad)

    def test_missing_optional_sensors_are_ok(self):
        self.assertEqual(self.go(hotspot=None, memory=None).status, "pass")


class Watchdog(unittest.TestCase):
    def go(self, code, stale=False):
        d = tempfile.mkdtemp()
        session, hb, gpu = os.path.join(d, "s"), os.path.join(d, "hb"), mock.Mock()
        with open(session, "w") as f:
            json.dump({"power": 320}, f)
        open(hb, "w").close()
        if stale:
            os.utime(hb, (time.time() - 100,) * 2)
        parent = subprocess.Popen([sys.executable, "-c", code])
        try:
            with mock.patch.multiple(autooc, SESSION=session, HEARTBEAT=hb, Gpu=lambda: gpu):
                autooc.watchdog(parent.pid)
            gpu.restore.assert_called_once_with({"power": 320})
            self.assertFalse(os.path.exists(session))
            self.assertIsNotNone(parent.wait(5))
        finally:
            parent.kill()

    def test_parent_crashes(self):
        self.go("import time; time.sleep(1); raise SystemExit(1)")

    def test_parent_freezes(self):
        self.go("import time; time.sleep(60)", stale=True)


class Supervisor(unittest.TestCase):
    """The parent process must resume after a reset, and give up after too many."""

    def go(self, codes):
        self.restarts = []
        d = tempfile.mkdtemp()
        script, calls = os.path.join(d, "child.py"), os.path.join(d, "calls")
        with open(script, "w") as f:
            f.write(f"import sys\nopen({calls!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                    f"sys.exit({codes}[len(open({calls!r}).readlines()) - 1])\n")
        with mock.patch.multiple(autooc, __file__=script, SESSION=os.path.join(d, "s"), is_admin=lambda: True,
                                 restart_gpu_device=lambda: self.restarts.append(1) or True), \
                mock.patch.object(sys, "argv", ["autooc.py", "tune", "280"]), mock.patch("time.sleep"), \
                mock.patch("builtins.print"):
            code = autooc.supervise(["_tune", "280"])
        with open(calls) as f:
            return code, f.read().splitlines()

    def test_resumes_after_reset(self):
        self.assertEqual(self.go([75, 0]), (0, ["_tune 280", "_tune 280 --resume --yes"]))

    def test_stuck_slow_restarts_device_once(self):
        code, calls = self.go([75, 76, 0])
        self.assertEqual((code, len(calls), len(self.restarts)), (0, 3, 1))
        code, calls = self.go([76, 76, 0])
        self.assertEqual(code, 1)
        self.assertEqual((len(calls), len(self.restarts)), (2, 1))

    def test_gives_up(self):
        code, calls = self.go([75] * 5)
        self.assertEqual(code, 75)
        self.assertEqual(len(calls), 3)


class Sweep(unittest.TestCase):
    def go(self, codes):
        """codes: exit code per tuned wattage. Fakes the child jobs, runs the real sweep logic."""
        d, jobs, out = tempfile.mkdtemp(), [], []

        def supervise(args, max_resets=3, original=False):
            self.assertTrue(original)
            jobs.append(" ".join(args[:2] + [x for x in args if x == "--stock"]))
            w = float(args[1])
            if args[0] == "_tune":
                if not codes.get(w, 0):
                    autooc.save_json(args[args.index("--out") + 1], {"mhz": 1500 + w, "mv": 800, "watts": w})
                return codes.get(w, 0)
            stock = "--stock" in args
            autooc.save_json(autooc.sweep_file(w, "-stock" if stock else "-speed"),
                             {"speed": w / 10 - stock, "clock": 1500, "power": w, "temp": 70})
            return 0
        gpu = mock.Mock(power_min=100, power_default=320, uuid="U")
        gpu.name = "Sim"
        gpu.snapshot.return_value = {"power": 278}
        paths = {k: os.path.join(d, k) for k in ("ORIGINAL", "SESSION", "STOP", "RESULT", "SWEEP")}
        autooc.save_json(paths["RESULT"], {"uuid": "U", "watts": 280, "mhz": 1845, "mv": 875})
        with mock.patch.multiple(autooc, **paths, supervise=supervise, Gpu=lambda: gpu, is_admin=lambda: True,
                                 open_log=lambda append: None, close_afterburner=lambda: None), \
                mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=0)) as run, \
                mock.patch("builtins.print", lambda *a: out.append(" ".join(map(str, a)))):
            try:
                autooc.cmd_sweep(mock.Mock(watts=[240, 300, 280], yes=True, fresh=False))
                ended = None
            except SystemExit as e:
                ended = e.code
        self.assertIn("_restore", run.call_args[0][0])                 # always restores
        return jobs, "\n".join(out), ended

    def test_reuses_result_and_compares_with_the_top(self):
        jobs, text, ended = self.go({})
        self.assertEqual(jobs, ["_tune 300", "_tune 240", "_bench 300 --stock", "_bench 300", "_bench 280", "_bench 240"])
        self.assertIsNone(ended)
        self.assertRegex(text, r"240 W .* -20\.0%  -20\.0%")
        self.assertRegex(text, r"stock .* -3\.3%")

    def test_too_hot_at_one_wattage_does_not_end_the_sweep(self):
        jobs, text, ended = self.go({300.0: 3})
        self.assertIn("_tune 240", jobs)
        self.assertRegex(text, r"300 W  no stable result")
        self.assertIsNone(ended)

    def test_stop_ends_the_sweep(self):
        jobs, _, ended = self.go({300.0: 130})
        self.assertEqual(jobs, ["_tune 300"])
        self.assertIn("stopped", ended)


class Guarded(unittest.TestCase):
    def go(self, work, keep):
        d, gpu = tempfile.mkdtemp(), mock.Mock()
        gpu.snapshot.return_value = {"offsets": [0], "power": 278}
        with mock.patch.multiple(autooc, SESSION=os.path.join(d, "s"), HEARTBEAT=os.path.join(d, "h"),
                                 STOP=os.path.join(d, "x"), ORIGINAL=os.path.join(d, "o")), \
                mock.patch.object(subprocess, "Popen"), mock.patch("builtins.print"):
            code, _ = autooc.guarded(gpu, Options(watts=280), work, keep)
            self.assertFalse(os.path.exists(autooc.SESSION))
        return code, gpu.restore.called

    def test_exit_codes_and_restore(self):
        def boom(e):
            def f(_):
                raise e
            return f
        self.assertEqual(self.go(lambda _: 1, True), (0, False))
        self.assertEqual(self.go(lambda _: 1, False), (0, True))
        self.assertEqual(self.go(boom(SafetyAbort("hot")), True), (3, True))
        self.assertEqual(self.go(boom(KeyboardInterrupt()), True), (130, True))


if __name__ == "__main__":
    unittest.main()
