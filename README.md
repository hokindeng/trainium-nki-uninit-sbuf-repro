# Reading never-written SBUF: NaN in nki.simulate, the previous kernel's data on the device

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

A kernel copies an SBUF tile it never wrote to HBM (in a real kernel: a forgotten `memset` before accumulating). `nki.simulate` returns NaN, which makes the mistake visible. The compiler accepts the kernel with no warning. On the device the tile reads 0.0 right after load and, after another kernel ran on the core, that kernel's data (7.0 here). Only the opt-in compiled-program simulation reports `NCC_ISIM019 Uninitialized read`.

## Expected

An uninitialised read that the compiler can prove (the tile has no writer at all) should be a compile-time warning or error by default. `nki.simulate` and the device should at least fail in the same direction.

## Why it matters

A missing initialisation passes every default check and gives silently wrong, run-order-dependent results on the device.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
uninitialised SBUF read: nki.simulate vs device
nki.simulate, peek:               NaN 100.0 %, most common finite values []
compile of peek: accepted, no warning or error
compiled-program simulation (opt-in, not run by default): (DMACopy: I-1_inst__I-5-0)Source Kernel "__main__.peek"File "run.py",line 40 [INTERNAL_ERROR] [NCC_ISIM019] Uninitialized read: I-1_inst__I-5-0
device, peek right after load:    NaN   0.0 %, most common finite values [(0.0, 1048576)]
device, peek after fill(7.0):     NaN   0.0 %, most common finite values [(7.0, 1048576)]

share of the never-written tile that reads 7.0 (left by the previous kernel): 100.0 %

VERDICT: REPRODUCED -- nki.simulate returns NaN; the device returns the previous kernel's data, no error anywhere
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
