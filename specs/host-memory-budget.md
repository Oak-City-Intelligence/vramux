# Spec: a host-memory dimension for admission

Status: PROPOSED 2026-08-26. Not built. Written the day a RAM-resident model
first ran here, while the measurements were fresh.

## Why now

`flashnext:125b` (Qwen3.8-Flash-Next, unsloth `UD-IQ1_S`) runs its 512 experts
in system RAM and puts only attention layers on the card. Measured on the
development box:

```
flashnext:125b     4,618 MiB VRAM      ~68 GB host RAM
dense-qwen38:27b-dual  15,210 MiB VRAM      —
card 21,419 MiB of 24,564 — both resident, both serving
```

**vramux accounted for the 4,618 MiB and was blind to the 68 GB.** That is not
a bug in the code; it is the design's stated scope. `budget.py` opens with
"pure arithmetic over one NVML reading", and the package contains no reference
to host memory anywhere.

Today that blindness is benign: one RAM model fits on a 188 GB box with room to
spare. It stops being benign the moment a second one is admitted. Two
RAM-resident models would over-subscribe, and **the kernel OOM killer would
arbitrate instead of the broker** — an eviction with no protocol, no drain, no
choice of victim, and no message to the client. Every property the residency
arbiter exists to provide is absent from that path.

The same gap has already shown up once on the VRAM side, wearing a different
face: an image stack held 5,782 MiB without taking a lease, so vramux could see it and
had no authority over it. This is that lesson one dimension over, with the
difference that here vramux cannot even *see* the usage.

## The distinction the whole spec rests on

**Host memory is two resources, and only one of them is hard.**

| kind | what it is, for a llama.cpp resident | over-subscribe it and… |
|---|---|---|
| **file-backed** (`RssFile`) | the mmap'd GGUF — 68 of the 72.5 GB | the kernel reclaims pages and re-reads them from NVMe. **Slow, not fatal.** |
| **anonymous** (`RssAnon`) | KV cache under `-nkvo`, compute buffers, the scheduler's own allocations | **the OOM killer fires.** Unrecoverable, and it does not necessarily kill the process that asked for the memory. |

VRAM has no such split — every byte is hard. Host memory does, and a budget
that ignores the split gets it wrong in both directions: charging the mmap as
hard makes a 72 GB model unschedulable on a box that runs it comfortably, and
charging it as free lets two `-nkvo` residents kill each other.

**So: anonymous memory is budgeted. File-backed memory is measured, reported,
and never blocks an admission.** File-backed pressure degrades throughput,
which is a thing an operator should see on the dashboard and in `vramux state`,
not a thing the arbiter should refuse over.

## What gets built

### 1. Measure it, the same way VRAM is measured

`observer.py` already brackets a managed load and records what it cost, keyed
by `cost_key(spec)`, and refuses to record when foreign usage moved during the
load. **Extend the same bracket, do not add a second mechanism.**

Per-resident host figures come from `/proc/<pid>/status` for the backend's
PIDs — `RssAnon` and `RssFile`, summed across the process group that
`_backend_pids` already resolves. High-water mark, exactly like VRAM.

The cost entry gains two fields beside `measured_mb`:

```
host_anon_mb   int   # hard. This is what admission charges.
host_file_mb   int   # soft. Reported, never charged.
```

**Do not use `MemAvailable` deltas to attribute cost to a model.** It is a
whole-machine number, and anything else on the box moving during a two-minute
load poisons it — the same class of error the existing code guards against
with its "foreign usage moved N MiB during the load" refusal. `MemAvailable`
has exactly one job here, below.

**Do not estimate from file size.** `known_cost_mb` is explicit that there is
no third source beside a measurement and an operator declaration, and the
reason given there — an underestimate is an OOM that takes the innocent
resident with it — applies with more force on this side, because the victim of
a host OOM may be an unrelated process.

### 2. A host budget, parallel to the VRAM one

New dataclass in `budget.py`, deliberately shaped like `Budget`:

```
HostBudget:
    total_mb        # MemTotal
    available_mb    # MemAvailable, verbatim from /proc/meminfo
    reserve_mb      # VRAMUX_HOST_RESERVE_MB, default 8192
    charged_mb      # sum of host_anon_mb over residents, minus observed
    free_mb  = max(0, available_mb - reserve_mb - outstanding)
```

`MemAvailable` is the right ceiling and the only place it is used: it is the
kernel's own estimate of what can be allocated without swapping, and it already
counts reclaimable page cache as available — which is precisely the treatment
this spec wants for the mmap'd half.

The default reserve is larger than the VRAM one (1,024 MiB) because the
consequence of getting it wrong is worse and the resource is bigger. 8 GB on a
188 GB box is 4%.

### 3. Admission consults both, and says which one refused

`_fits_beside_residents` currently returns `cost <= budget.free_mb`. It becomes
an **and** across both dimensions, with `_room_reason` naming the binding one:

```
flashnext:125b needs 4,618 MiB VRAM (17,834 free) and 71,400 MiB host (94,200 free)
flashnext:125b needs 71,400 MiB host but only 40,100 MiB is free   <- the refusal
```

A model with no recorded host cost is treated exactly as one with no recorded
VRAM cost: **served alone**, and it becomes packable the first time it loads.
`_must_be_alone` gains one more reason string; nothing else in the eviction
path changes.

`charge_for(requested, observed)` has a host twin, and for the same reason: a
resident already holding its anonymous memory is counted in `available_mb`, so
charging the grant again on top would shrink the box by the size of its own
allocation.

### 4. Eviction is unchanged in mechanism, extended in trigger

LRU eviction already exists and already drains in-flight requests before
swapping — that behaviour was observed live on 2026-08-26 and is the property
worth protecting:

```
deferring swap flashnext:125b -> dense-qwen38:27b-dual until 1 in-flight request(s) drain
```

Host pressure becomes one more thing that can trigger `_make_room_for`. It must
not become a second, parallel eviction path.

### 5. Surface it where the operator already looks

`vramux state` grows a host block under the device block:

```
host: total 188 GiB  available 110 GiB  charged 4 GiB  free 98 GiB
      flashnext:125b   68.1 GiB file (mmap)   3.9 GiB anon
```

`Budget.to_json` gains the host fields, so the console page gets it for free.

**The mmap figure is the interesting number on a demo screen** — it is the
whole "the model lives in RAM" claim, made visible in one line.

## What this does NOT do

- **No swap accounting.** If the box is swapping, the answer is fewer models,
  not smarter arithmetic.
- **No cgroup or `MADV_` enforcement.** vramux decides what to admit; it does
  not police what a resident does afterwards. That boundary is the same one
  it holds on the GPU.
- **No estimate for an unmeasured model.** Alone-until-measured is the existing
  contract and it is correct.
- **No change to the lease protocol.** Leases are a VRAM concept. A tool that
  wants host memory is not something vramux has been asked to broker, and
  inventing that here would be scope creep with no caller.

## Acceptance

1. Load `flashnext:125b` alone. `vramux state` reports a host block; the file
   figure is within a few hundred MiB of 68 GB; the anon figure is nonzero and
   far smaller. The cost cache has `host_anon_mb` and `host_file_mb` for its
   `cost_key`.
2. Load `dense-qwen38:27b-dual` beside it. Both admitted, as they are today —
   **the host dimension must not regress the pair that already works.**
3. Declare a second RAM model whose recorded `host_anon_mb` exceeds host
   `free_mb`. It is refused with the host reason named, or the LRU resident is
   evicted first. **It is not OOM-killed.**
4. Kill the file-backed guard deliberately: confirm that a model whose *file*
   cost exceeds free host memory is still admitted, because those pages are
   reclaimable. A spec that blocks on mmap size has failed.
5. Restart vramux with both resident. Costs survive; no double-charge on
   re-acquire (the host twin of `charge_for`).

## The test that must exist

The VRAM budget is pure arithmetic specifically so it can be tested without a
GPU. **Keep that property**: `HostBudget` takes numbers, not `/proc`. The
`/proc/meminfo` and `/proc/<pid>/status` reads live in the observer, behind the
same seam NVML sits behind, and the budget module stays testable on any box.
