"""Optional Windows two-board sampler. Local monotonic timestamps stay on the host."""

import csv
import ctypes as ct
import time
from pathlib import Path


def meter():
    lib = ct.WinDLL("nvml.dll")

    def check(rc):
        if rc:
            raise RuntimeError(f"NVML error {rc}")

    check(lib.nvmlInit_v2())
    handles = [ct.c_void_p(), ct.c_void_p()]
    try:
        for index, handle in enumerate(handles):
            check(lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(handle)))
        while True:
            t = time.perf_counter()
            values = []
            for handle in handles:
                mw = ct.c_uint()
                check(lib.nvmlDeviceGetPowerUsage(handle, ct.byref(mw)))
                values.append(mw.value / 1000)
            yield [t, *values]
    finally:
        lib.nvmlShutdown()


def record(path, stop):
    samples = meter()
    try:
        with path.open("x", newline="", encoding="ascii") as f:
            out = csv.writer(f)
            out.writerow(["clock", "gpu0_W", "gpu1_W"])
            for row in samples:
                out.writerow(row)
                f.flush()
                if stop():
                    break
                time.sleep(0.25)
    finally:
        samples.close()


def integrate(samples, begin, end):
    """Trapezoids clipped by linear interpolation, Wh over a request."""
    if not samples[0][0] <= begin < end <= samples[-1][0]:
        raise ValueError("missing endpoints")
    energy = [0.0, 0.0]
    gap = 0.0
    for a, b in zip(samples, samples[1:]):
        x, y = max(begin, a[0]), min(end, b[0])
        if x >= y:
            continue
        gap = max(gap, b[0] - a[0])
        f = ((x + y) / 2 - a[0]) / (b[0] - a[0])
        for j in range(2):
            energy[j] += (a[j + 1] + f * (b[j + 1] - a[j + 1])) * (y - x) / 3600
    if gap > 1.0:
        raise ValueError("sample gap above 1 s")
    return energy, gap


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=int, default=480)
    args = p.parse_args()
    until = time.monotonic() + args.seconds
    record(args.output, lambda: time.monotonic() > until)
