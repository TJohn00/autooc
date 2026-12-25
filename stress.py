"""GPU load that checks its own answers. Runs as a separate process (OpenCL via ctypes).

    python stress.py ref  REF.npz            build reference answers (at stock settings)
    python stress.py run  REF.npz MODE       MODE = steady | pulse | mixed | memory | full | ratio; runs until killed

An unstable GPU usually gives wrong answers before it crashes. The maths is chaotic, so a
single flipped bit changes the result, and each batch is compared with the stock answers.
Prints one JSON line per event, and exits with code 3 on a mismatch.
"""
import ctypes as C
import json
import sys
import time

import numpy as np

ITEMS = 1 << 19
MEM_WORDS = 1 << 24          # 64 MiB, larger than the GPU caches
SEEDS = 4
BATCH_MS = 20                # short batches keep the desktop usable and far from the 2 s TDR limit

SRC = """
#define L(x) x = fma(-(x) * R, x, (x) * R)
__kernel void burn(__global const uint *mem, __global uint4 *out, uint seed, uint loops) {
    uint g = (uint)get_global_id(0);
    const float4 R = (float4)(3.91f, 3.93f, 3.95f, 3.97f);
    float4 b = (float4)(0.11f, 0.23f, 0.37f, 0.53f) + (float)(g & 0xffff) * 5.0e-6f + seed * 0.01f;
    float4 a0 = b, a1 = b * 0.97f, a2 = b * 0.93f, a3 = b * 0.89f;
    uint4 h = (uint4)(g, g ^ 0x9e3779b9u, seed, g * 2654435761u);
    for (uint i = 0; i < loops; i++) {
        for (int k = 0; k < 8; k++) { L(a0); L(a1); L(a2); L(a3); }
        h = h * 1664525u + (as_uint4(a0) ^ as_uint4(a1)) + (as_uint4(a2) ^ as_uint4(a3));
        h = rotate(h, (uint4)(7, 11, 13, 17));
        if ((i & 7) == 0) h ^= vload4(h.x & (MEM / 4 - 1), mem);
    }
    out[g] = h;
}
uint4 pat(uint g, uint s) {
    uint x = (g ^ s) * 2654435761u; x ^= x >> 15;
    return (uint4)(x, ~x, x * 5u + s, g ^ (s * 7u));
}
__kernel void fill(__global uint4 *a, uint s) { uint g = (uint)get_global_id(0); a[g] = pat(g, s); }
__kernel void copy(__global const uint4 *a, __global uint4 *b) { size_t g = get_global_id(0); b[g] = a[g]; }
__kernel void check(__global const uint4 *a, uint s, __global volatile uint *bad) {
    uint g = (uint)get_global_id(0);
    if (any(a[g] != pat(g, s))) atomic_inc(bad);
}
"""


def emit(**kw):
    print(json.dumps(kw), flush=True)


class CL:
    def __init__(self):
        self.d = d = C.CDLL("OpenCL.dll")
        for f in ("clCreateContext", "clCreateCommandQueue", "clCreateProgramWithSource",
                  "clCreateKernel", "clCreateBuffer"):
            getattr(d, f).restype = C.c_void_p
        n = C.c_uint()
        self.ok(d.clGetPlatformIDs(0, None, C.byref(n)))
        plats = (C.c_void_p * n.value)()
        self.ok(d.clGetPlatformIDs(n, plats, None))
        dev = None
        for p in plats:
            name = C.create_string_buffer(256)
            d.clGetPlatformInfo(C.c_void_p(p), 0x0902, C.c_size_t(256), name, None)
            if b"NVIDIA" in name.value:
                dev = C.c_void_p()
                self.ok(d.clGetDeviceIDs(C.c_void_p(p), C.c_ulonglong(4), 1, C.byref(dev), None))
        if dev is None:
            raise RuntimeError("No NVIDIA OpenCL device")
        e = C.c_int()
        self.ctx = C.c_void_p(d.clCreateContext(None, 1, C.byref(dev), None, None, C.byref(e))); self.ok(e.value)
        self.q = C.c_void_p(d.clCreateCommandQueue(self.ctx, dev, C.c_ulonglong(0), C.byref(e))); self.ok(e.value)
        src = C.c_char_p(SRC.encode())
        prog = C.c_void_p(d.clCreateProgramWithSource(self.ctx, 1, C.byref(src), None, C.byref(e))); self.ok(e.value)
        if d.clBuildProgram(prog, 1, C.byref(dev), f"-DMEM={MEM_WORDS}u".encode(), None, None):
            log = C.create_string_buffer(8192)
            d.clGetProgramBuildInfo(prog, dev, 0x1183, C.c_size_t(8192), log, None)
            raise RuntimeError(log.value.decode(errors="replace"))
        self.prog = prog
        self.k = C.c_void_p(d.clCreateKernel(prog, b"burn", C.byref(e))); self.ok(e.value)
        mem = np.random.default_rng(1).integers(0, 2**32, MEM_WORDS, dtype=np.uint32)
        self.mem = self.buffer(4 | 32, mem.nbytes, mem.ctypes.data_as(C.c_void_p))
        self.ok(d.clSetKernelArg(self.k, 0, C.c_size_t(8), C.byref(self.mem)))

    @staticmethod
    def ok(r):
        if r:
            raise RuntimeError(f"OpenCL error {r}")

    def buffer(self, flags, size, ptr=None):
        e = C.c_int()
        b = C.c_void_p(self.d.clCreateBuffer(self.ctx, C.c_ulonglong(flags), C.c_size_t(size), ptr, C.byref(e)))
        self.ok(e.value)
        return b


class MemTest:
    """Fills, copies and re-checks 3 GB of video memory as fast as it will go."""
    BYTES = 3 << 29                              # per buffer, two buffers

    def __init__(self, cl):
        self.cl, self.gb, self.seed = cl, 0.0, 1
        self.a, self.b, self.bad = cl.buffer(1, self.BYTES), cl.buffer(1, self.BYTES), cl.buffer(1, 4)
        e = C.c_int()
        self.k = {n: C.c_void_p(cl.d.clCreateKernel(cl.prog, n, C.byref(e))) for n in (b"fill", b"copy", b"check")}
        cl.ok(e.value)
        self.write_bad(0)

    def write_bad(self, v):
        x = C.c_uint(v)
        self.cl.ok(self.cl.d.clEnqueueWriteBuffer(self.cl.q, self.bad, 1, C.c_size_t(0), C.c_size_t(4),
                                                  C.byref(x), 0, None, None))

    def go(self, name, *args):
        cl, k = self.cl, self.k[name]
        for i, a in enumerate(args):
            cl.ok(cl.d.clSetKernelArg(k, i, C.c_size_t(C.sizeof(a)), C.byref(a)))
        n = C.c_size_t(self.BYTES // 16)
        cl.ok(cl.d.clEnqueueNDRangeKernel(cl.q, k, 1, None, C.byref(n), None, 0, None, None))

    def round(self):
        """Returns the number of wrong values."""
        for _ in range(3):
            self.seed = (self.seed * 1664525 + 1013904223) & 0xFFFFFFFF
            s = C.c_uint(self.seed)
            self.go(b"fill", self.a, s)
            self.go(b"copy", self.a, self.b)
            self.go(b"check", self.b, s, self.bad)
            self.go(b"copy", self.b, self.a)
            self.go(b"check", self.a, s, self.bad)
        x = C.c_uint()
        self.cl.ok(self.cl.d.clEnqueueReadBuffer(self.cl.q, self.bad, 1, C.c_size_t(0), C.c_size_t(4),
                                                 C.byref(x), 0, None, None))
        self.gb += 3 * 7 * self.BYTES / 1e9
        return x.value


class Slot:
    """One batch in flight. Two slots keep the GPU busy while the CPU checks answers."""

    def __init__(self, cl):
        self.cl, self.host = cl, np.empty((ITEMS, 4), np.uint32)
        self.buf = cl.buffer(2, self.host.nbytes)

    def start(self, seed, loops):
        d, cl = self.cl.d, self.cl
        self.seed, self.ev = seed, C.c_void_p()
        cl.ok(d.clSetKernelArg(cl.k, 1, C.c_size_t(8), C.byref(self.buf)))
        cl.ok(d.clSetKernelArg(cl.k, 2, C.c_size_t(4), C.byref(C.c_uint(seed))))
        cl.ok(d.clSetKernelArg(cl.k, 3, C.c_size_t(4), C.byref(C.c_uint(loops))))
        n = C.c_size_t(ITEMS)
        cl.ok(d.clEnqueueNDRangeKernel(cl.q, cl.k, 1, None, C.byref(n), None, 0, None, None))
        cl.ok(d.clEnqueueReadBuffer(cl.q, self.buf, 0, C.c_size_t(0), C.c_size_t(self.host.nbytes),
                                    self.host.ctypes.data_as(C.c_void_p), 0, None, C.byref(self.ev)))
        cl.ok(d.clFlush(cl.q))

    def wait(self):
        self.cl.ok(self.cl.d.clWaitForEvents(1, C.byref(self.ev)))
        self.cl.d.clReleaseEvent(self.ev)
        return self.host


def make_ref(path):
    s, loops = Slot(CL()), 64
    while True:                                   # find a loop count that takes ~BATCH_MS
        t = time.perf_counter()
        for _ in range(10):
            s.start(0, loops); s.wait()
        ms = (time.perf_counter() - t) * 100
        if ms >= BATCH_MS * 0.7 or loops >= 1 << 16:
            break
        loops = int(loops * min(4, max(1.2, BATCH_MS / ms)))
    refs = []
    for seed in range(SEEDS):
        s.start(seed, loops); first = s.wait().copy()
        for _ in range(5):
            s.start(seed, loops)
            if not np.array_equal(s.wait(), first):
                emit(event="error", detail="GPU gives inconsistent answers at stock settings")
                sys.exit(3)
        refs.append(first)
    np.savez(path, refs=np.stack(refs), loops=loops)
    emit(event="ref", loops=loops, batch_ms=round(ms, 1))


def run(path, mode):
    z = np.load(path)
    refs, loops = z["refs"], int(z["loops"])
    cl = CL()
    slots, n = [Slot(cl), Slot(cl)], 0
    mem = MemTest(cl) if mode in ("memory", "full", "ratio") else None
    t0 = time.perf_counter()
    emit(event="start")
    last = t0
    if mode == "ratio":
        return ratio(cl, slots, mem, refs, loops)
    while True:
        now = time.perf_counter() - t0
        if mode == "memory" or (mode == "full" and now % 15 >= 10):
            bad = mem.round()
            if bad:
                emit(event="error", detail=f"memory: {bad} wrong values")
                sys.exit(3)
            if time.perf_counter() - last > 0.5:
                last = time.perf_counter()
                emit(event="ok", batches=mem.gb if mode == "memory" else n)
            continue
        pulse = (mode == "full" and now % 15 > 7) or mode == "pulse" or (mode == "mixed" and now % 15 > 10)
        burst_end = time.perf_counter() + (0.35 if pulse else 1.0)
        for s in slots:
            s.start(n % SEEDS, loops); n += 1
        i = 0
        live = 2
        while live:
            s = slots[i % 2]; i += 1
            bad = int(np.count_nonzero((s.wait() != refs[s.seed]).any(axis=1)))
            if bad:
                emit(event="error", detail=f"{bad} wrong results in batch {n}")
                sys.exit(3)
            if time.perf_counter() < burst_end:
                s.start(n % SEEDS, loops); n += 1
            else:
                live -= 1
            if time.perf_counter() - last > 0.5:
                last = time.perf_counter()
                emit(event="ok", batches=n)
        if pulse:
            time.sleep(0.05 + 0.25 * ((n * 7919) % 100) / 100)   # varied idle gaps: sharp load steps


def ratio(cl, slots, mem, refs, loops):
    """Alternate core and memory work every ~0.1 s and time each. Other programs using the GPU
    slow both by the same share, so memory speed divided by core speed is not affected by them."""
    gb = core = t_mem = t_core = 0.0
    while True:
        t = time.perf_counter()
        for _ in range(3):
            bad = mem.round()
            if bad:
                emit(event="error", detail=f"memory: {bad} wrong values")
                sys.exit(3)
        t1 = time.perf_counter()
        for i in range(5):                           # results are checked for the last two only
            slots[i % 2].start(i % SEEDS, loops)
        for s in slots:
            if not np.array_equal(s.wait(), refs[s.seed]):
                emit(event="error", detail="wrong core results")
                sys.exit(3)
        t2 = time.perf_counter()
        gb, core, t_mem, t_core = mem.gb, core + 5, t_mem + t1 - t, t_core + t2 - t1
        emit(event="ok", batches=core, gb=gb, t_mem=t_mem, t_core=t_core)


if __name__ == "__main__":
    try:
        make_ref(sys.argv[2]) if sys.argv[1] == "ref" else run(sys.argv[2], sys.argv[3])
    except (RuntimeError, OSError) as e:
        emit(event="crash", detail=str(e))
        sys.exit(4)
