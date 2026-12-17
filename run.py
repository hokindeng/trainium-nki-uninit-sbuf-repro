#!/usr/bin/env python3
"""Reading an SBUF tile the kernel never wrote: nki.simulate gives NaN, the device silently
returns whatever an earlier kernel left there. Nothing fails at compile time or at run time.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, W = 128, 8192          # one 32 KiB-per-partition tile


@nki.jit
def fill(seed):
    """Writes 7.0 into a tile and stores something derived from it."""
    out = nl.ndarray((P, 1), nl.float32, buffer=nl.shared_hbm)
    s = nl.ndarray((P, 1), nl.float32, buffer=nl.sbuf)
    t = nl.ndarray((P, W), nl.float32, buffer=nl.sbuf)
    r = nl.ndarray((P, 1), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=seed)
    nisa.memset(dst=t, value=7.0)
    nisa.tensor_reduce(dst=r, data=t, op=nl.maximum, axis=(1,))
    nisa.tensor_tensor(dst=s, data1=s, data2=r, op=nl.add)
    nisa.dma_copy(dst=out, src=s)
    return out


@nki.jit
def peek(seed):
    """Copies a tile it never wrote to HBM (the bug in a real kernel: a forgotten memset)."""
    out = nl.ndarray((P, W), nl.float32, buffer=nl.shared_hbm)
    o2 = nl.ndarray((P, 1), nl.float32, buffer=nl.shared_hbm)
    s = nl.ndarray((P, 1), nl.float32, buffer=nl.sbuf)
    t = nl.ndarray((P, W), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=seed)
    nisa.dma_copy(dst=out, src=t)
    nisa.dma_copy(dst=o2, src=s)
    return out, o2


def describe(x):
    x = np.asarray(x)
    vals, counts = np.unique(x[np.isfinite(x)], return_counts=True)
    top = sorted(zip(counts.tolist(), vals.tolist()), reverse=True)[:3]
    return f"NaN {np.isnan(x).mean() * 100:5.1f} %, most common finite values {[(v, c) for c, v in top]}"


def main():
    trn.header("uninitialised SBUF read: nki.simulate vs device")
    seed = np.zeros((P, 1), np.float32)
    sim = trn.simulate(peek, seed)[0]
    print("nki.simulate, peek:              ", describe(sim))

    neff_fill, _ = trn.compile_trn2(fill, seed)
    neff_peek, _ = trn.compile_trn2(peek, seed)
    print("compile of peek: accepted, no warning or error")
    try:
        trn.compile_trn2(peek, seed, simulate_compiled=True)
        print("compiled-program simulation: no complaint")
    except Exception as e:
        hit = [l.strip() for l in str(e).splitlines() if "ISIM" in l or "ninitiali" in l]
        print("compiled-program simulation (opt-in, not run by default):", (hit or [str(e).splitlines()[0]])[0][:200])
    dev = trn.Device(0)
    m_fill, m_peek = dev.load(neff_fill), dev.load(neff_peek)
    first = dev.run(neff_peek, {"seed": seed}, model=m_peek)["output_0"]
    print("device, peek right after load:   ", describe(first))
    dev.run(neff_fill, {"seed": seed}, model=m_fill)
    after = dev.run(neff_peek, {"seed": seed}, model=m_peek)["output_0"]
    print("device, peek after fill(7.0):    ", describe(after))
    stale = float((after == 7.0).mean())
    print(f"\nshare of the never-written tile that reads 7.0 (left by the previous kernel): {stale * 100:.1f} %")
    ok = bool(np.isnan(sim).all()) and stale > 0
    return trn.verdict(ok, "nki.simulate returns NaN; the device returns the previous kernel's data, no error anywhere")


if __name__ == "__main__":
    sys.exit(main())
