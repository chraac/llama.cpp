# ggml-gaudi — Intel Gaudi (HLTHUNK route) backend

Raw command-submission backend for Habana Gaudi 2: mainline-style KMD + `libhlthunk`
(hl-thunk-open, MIT), hand-built QMAN command buffers, zero SynapseAPI. Design:
`agent-plans/llama.cpp/gaudi/ggml-gaudi-design-notes.md` + route plan
(`ggml-gaudi-plan-hlthunk.md`); the H3 evidence base lives beside them in
`agent-plans/llama.cpp/gaudi/h3-oracle-notes.md` (planning repo, not this one).

**Status (2026-10-28):** H0–H3 done; **H4 op work is green on the card without
any FW bring-up.** The compute path is the direct-CS route: a `Gaudi2TpcDesc`
per TPC, built into an SRAM command buffer, submitted on the TPC queue — no
scal, no scheduler, no sync-manager init. On a Gaudi2 the claimed ops pass
the `MUL_MAT` suite is **532/532** (f32, f16, bf16, Q8_0, Q4_0, MXFP4, Q6_K,
Q4_K, Q5_K and IQ4_XS weights, decode *and* batched prefill), and ADD, MUL,
RMS_NORM and SWIGLU are claimed alongside it.

A Llama-3.2-1B Q8_0 model runs end to end with the weights placed on the device
automatically (**no `-ot`**): pp32 **85.0 t/s** (CPU 314.9) and tg16
**26.5 t/s** (CPU 39.7), measured with the real launcher. The KV cache stays on
the host (`-nkvo 1`) but the device writes it: P1a pins host buffers into the
device MMU, and `ROPE`/`SET_ROWS` run on the device over host-resident memory.
The fused attention kernel exists and is card-verified, but is opt-in until
per-op submits get cheap. (An earlier revision of this paragraph quoted
820.3 / 31.77; those were mock-launcher numbers — see the plan's §0.1.)

The FW-bring-up half (**H4 M1–M4**) is still open and *not needed for compute*:
the driver loads no ARC FW, so every scal/FW transport (`GAUDI_SUBMIT=sched |
stream`) is inert until scal's init is replayed. That port reproduces scal's
programs byte-for-byte (halt/QMAN reset, SM env, four scheduler RUNs, engine
config) and the engine FW still dies in its own pre-init — the remaining delta
is device state at RUN, not our programs (`h3-oracle-notes.md` §20/§21,
`h4-oracle-notes.md`). All of it is opt-in and off the compute path.

Evidence: `h3-oracle-notes.md` (bring-up) and `h4-oracle-notes.md` (perf, dtype
ladder, launch path, batched GEMV) in the planning repo.

## Layout

| Path | What |
|---|---|
| `ggml-gaudi.cpp` | reg/device/backend/buffer vtables, eager loop |
| `gaudi-ops.cpp` | op dispatch (ADD) |
| `gaudi-launch.{h,-mock.cpp,-hlthunk.cpp}` | launcher interface, CI mock, the real loader |
| `gaudi-kernel-loader.{h,cpp}` | kernel ELF decode + upload-once cache |
| `gaudi-hlthunk-shim.{h,cpp}` | dlopen'd libhlthunk pfns (ABI pinned to hl-thunk @ 2a06732) |
| `gaudi-hlthunk-session.{h,cpp}` | per-fd session: user CBs, submit/wait, LIN_DMA copies |
| `gaudi-arc-cmds.h` | sched-ARC dispatch envelope + queue→(cpu, group) tables (vendored MIT) |
| `gaudi-sched-arc.{h,cpp}` | rung-1 v2 transport: debug-mode gate + SCHED_SUBMIT_BUF carrier |
| `gaudi-scal-stream.{h,cpp}` | rung-1 v3 transport: ccb ring registration + ACP PI doorbell + `gaudi_dispatch_ecb()` router |
| `gaudi-ecb-list.{h,cpp}` | ECB lists + the `update_recipe_base`/`dispatch_compute_ecb_list` ring program |
| `gaudi-scal-init.{h,cpp}` | FW bring-up (plan §H4): core halt/run, `resetQMANs` program, ARC FW image parser |
| `gaudi-completion.{h,cpp}` | pure-HW completion DB: counter CQ + SOB/monitor tail patching |
| `gaudi-cb.{h,cpp}` | QMAN packet builder + golden-byte tests (`tests/cb_golden/`) |
| `gaudi-qids.h` | queue ids pinned from the driver UAPI |
| `gaudi-tpc-elf.{h,cpp}` | MIT-clean tpc-clang v20 ELF decoder (header == `.tpc_metadata`) |
| `kernels/` | TPC-C kernels + glue + sim gtests (habanatools-gated) |
| `gaudi-scal-sync.{h,cpp}` | sync-manager env: SM id allocator, CQ/monitor builders, scheduler config + program (H4 M4) |
| `test_stubs/` | CI stub libhlthunk (+ submission journal + mini sync manager + stepped FW model) |
| `tests/` | host gtests + `gaudi-bringup` |

## Claimed ops

`supports_op` claims only what has a card-verified kernel; everything else stays
on the CPU backend and the scheduler inserts the boundary copy.

| Op | Claim | Types | Notes |
| --- | --- | --- | --- |
| `ADD` | same-shape, contiguous | f32 | flat 1-D index space, one work item per 64 lanes |
| `MUL` | same-shape, or a rank-1 `{ne0}` weight broadcast over rows | f32 | one work item per row, K is the 64-lane loop; the broadcast form is the model-norm weight |
| `RMS_NORM` | contiguous, same shape in/out | f32 | per-row sum of squares (`v_f32_reduce_add`), `v_f32_shuffle_b(.., 0x80, ..)` broadcast, `v_rsqrt_f32`; eps is a launcher-cached 4-byte device scalar |
| `SWIGLU` | `ggml_swiglu_split` (two sources, not swapped) | f32 | `silu(gate) * up` — one op for the FFN's gate/up -> down, which also removes the gate/up panel copy per layer |
| `SET_ROWS` | one 2-D plane, f32 rows, i64 indices | f16 / f32 dst | the KV-cache write: `dst[:, idx[t]] = src[:, t]`, 128 columns per work point for the f16 store (`convert_float128_to_half128` takes the float32 pair) |
| `ROPE` | `GGML_ROPE_TYPE_NORMAL`, f32, `n_dims == ne0`, `ext_factor == 0`, no offset window | f32 | device cos/sin (`v_cos_f32`/`v_sin_f32`); the host folds `freq_base`, `freq_scale` and the `rope_freqs` factors into a pair-duplicated `inv_freq`; the pair partner is one shuffle |
| `FLASH_ATTN_EXT` | **decode claimed; prefill behind `GGML_GAUDI_ATTN_PREFILL=1`**, f16 K/V, f32 q, mask on (one row per q token), no sinks / ALiBi / softcap, **head_dim 64 / 128** (256 default-ON behind a device-resident K/V; `GGML_GAUDI_ATTN_D256=0` opts out), GQA, any `n_head_kv` (incl. 1) | f16 K/V | **claimed by default** (`GGML_GAUDI_ATTN=0` opts out): the fused replacement for CONT→kq→SOFT_MAX→kqv, one work point per q head with a vector online softmax. Default since the sound chunk carrier landed (2026-10-29). A head row is walked as 64-lane chunks — 64 → one, 128 → two, 256 → four — so the wide forms widen only the dot and the V accumulator. Card, `fattn_kv` rung against a double reference: NMSE **1.5e-12 / 2.4e-12 / 2.6e-12** at 64/128/256, and the cost is the online-softmax reduction rather than the dot: **211 / 216 / 230 ns per (row × head)**. Wide heads exist for coverage (Llama-3.2-3B is 128, qwen35's `key_length` is 256), not speed. 256 was opt-in on measured economics, not suspicion (h1204 made it default-ON behind a device-residency gate): its old 2-6 % first-head miss after a full `MUL_MAT` sweep was the wide body's VLM spill (a q chunk `st_l_v`/`ld_l_v`, stored against an in-flight `ld_tnsr`), fixed 2026-10-31 by re-reading q per row — the body now uses **zero** VLM and the unfiltered suite is **646/646** with the 256 claim on. What kept the default at 128 was the 27B at `-nkvo 1`, where the fused node reads the host KV cache over PCIe: pp8/tg8 **25.16/5.57** with 256 vs **24.38/6.13** without. h1204's residency gate now refuses the widening on a host cache, so the default is 128 on `-nkvo 1` and 256 on device KV. **Multi-token (D8) landed 2026-10-31 and is opt-in on measurement**: the kernel now takes any `n_tok` (one work item per head × token, flat index space), and it is exact — `fattn_kv` at nt 8/16/32 gives NMSE 2e-12 / 1.7e-12 / 4e-7, the 27B's own shape at nt 16 with kv 16384 gives 5.5e-7, and the FA-only op suite is 153/153 with prefill claimed. But it is **slower than the CPU tower it replaces** on every model measured (same build, claim off vs on): 1B Q8_0 `-nkvo 0` pp32 **310.0 vs 328.6**, pp128 **351.7 vs 403.7**, pp512 **297.3 vs 386.5**; 3B pp32 172.5 vs 165.5 (+4.2 %), 3B pp512 178.1 vs 199.0; 27B pp8 (with `ATTN_D256=1`) 18.0 vs 24.1. The cause is structural, not a bug: one serial online-softmax chain per work item leaves the two 64-lane reductions and the exp latency fully exposed per TPC, so the plain body runs ~2.6× the CPU at pp512 even on real (masked) work — masking tricks cannot close that. The next step is a body with several independent chains per work item (the FA tiling item). Open: prefill speed, quantized K/V |
| `SCALE` | `ggml_scale` (a non-zero bias declines), contiguous, same shape | f32 | `dst = src * s`, the factor is a launcher-cached 4-byte device scalar. **opt-in (`GGML_GAUDI_CLAIM_EXTRA=1`)** — measured net-negative as a perf claim on qwen3.5-27B (see the knob table) |
| `SILU` / `SIGMOID` / `SOFTPLUS` | `GGML_OP_UNARY` with those three op types, contiguous, same shape | f32 | one ELF per op (compile-time variant, flat 64-lane index space); silu is `x*sigmoid(x)`, softplus is `max(x,0)+log(1+exp(-|x|))`. **opt-in (`GGML_GAUDI_CLAIM_EXTRA=1`)** for the same measured reason |
| `MUL_MAT` | **GEMV + batched GEMV** — one output row per weight row, activation dim1 = batch tokens; contiguous; no broadcast/repeat dims | f32, Q8_0, Q4_0, MXFP4, Q6_K, Q4_K, Q5_K, IQ4_XS → f32 for any n; f16/bf16 decode-only (n = 1) | f16/bf16 upconvert exactly and reuse the f32 MAC; Q8_0/Q4_0/MXFP4 take the int8 MAC over an N-fastest repack (K % 32 == 0, pads rows to 256). MXFP4 decodes its E2M1 nibbles through a 16-entry `shuffle.i8` LUT and carries an f32 E8M0 scale plane (catalogue K18/K19). Q6_K is decoded to a byte plane on the host repack and rides the same x2 int8 MAC with the -32 zero point in the MAC; its scale block is **16** elements (ggml's sub-scale granularity), so the kernel pairs adjacent k and one int32 accumulator covers one sub-block (catalogue D1). **Q4_K** (h23) is the first AFFINE type: ggml dequantizes it as `d*sc*q - dmin*m` per 32-element sub-block, so the min cannot ride in the MAC's immediate bias (Q4_0's -8, Q6_K's -32). The kernel splits the dot into the int8 MAC chain times the `d*sc` plane minus the `dmin*m` plane times **the activation's own block sum**, which is why Q4_K has a quantizer variant (`ggml_quantize_q8_1s`) that also emits one f32 per (block, column). The nibble plane is Q4_0's, re-paired to `(j, j+16)` inside a sub-block (ggml stores `(j, j+32)` across two sub-blocks, which would put two scales under one accumulator). Card `MUL_MAT` **419/419** with 153 Q4_K cases; at m=4096/k=14336 it ran 191 us at n=1 against Q4_0's 182 (the min term is the 5 %) before h24 added the token tile: now **121 us**, and prefill 868.96 -> **316.35 us at n=8** / 47.35 -> **12.10 ms at n=512** (a 4-column tile shares one weight load, one nibble unpack and one affine plane load; dispatched at `n_tok >= 4`). End to end on a model that is actually Q4_K-heavy (Llama-3.2-1B **Q4_K_M**, `-nkvo 0`, r=3): **tg16 45.8 -> 64.5 (+41 %)** because 96 of its tensors leave the CPU; **pp32 is unchanged** (302.3 vs 299.0, inside the spread) — at prefill the CPU tower overlaps the device, so only the serial decode chain pays for the CPU reads. **h24** (vector quantizers + the Q4_K tile) then moved both: 1B Q4_K_M `-nkvo 0` r=3 **pp32 298.95 -> 645.34**, **pp512 956.37**, **tg16 64.48 -> 77.16**; the 1B Q8_0 control (no Q4_K tensors at all, so the quantizer alone) **pp32 350.39 -> 636.07**, **tg16 64.40 -> 79.64**. `GGML_GAUDI_Q4_K=0` is the A/B. n > 1 is index-space dim1 — one launch covers the prompt, which also makes the loader's 512-token weight probe pass (catalogue K16). **Q5_K** (h25) is the same affine split with 5-bit codes: the host repack folds `qh`'s fifth bit into a one-byte-per-element plane, so the kernel loads one code per lane with **zero unpack** and inherits Q8_0's 37-cycle-word loop (against Q4_K's 107); the tile is cheaper than Q4_K's as well (55 fitted words / 36 VLM ops against 51 / 60). **IQ4_XS** (h25) is MXFP4's machinery — same packed plane, same `shuffle.i8` gather — with the `kvalues_iq4nl` table and a **signed** f32 `d*(ls-32)` scale plane, no min term. Both ship with the K24/K25 token tile at `n_tok >= 4`. The 27B `Q4_K_P` carries Q5_K 325 / IQ4_XS 65 tensors (h23 census), which is why these two close its quantized ladder. Card, m=4096/k=14336: **Q5_K 148.75 us at n=1**, 336.92 at n=8, **12.20 ms at n=512** — the byte plane costs the decode case (Q4_K is 121.23) and nothing at prefill (Q4_K 12.12 ms; Q6_K's untiled byte plane is 27.29 ms); **IQ4_XS 123.07 / 289.56 / 11.81 ms**, landing on MXFP4's numbers (122.67 / 289.10 / 11.83) at every shape, as the shared schedule predicts |

One-time repack memory: quantized weights materialise an N-padded copy on first
use (Q8_0 ~1.06x, Q4_0/MXFP4 ~0.53x the weight bytes), sub-allocated from a bump
arena (see *Memory*).

## Environment knobs

| Knob | Meaning |
| --- | --- |
| `GGML_GAUDI_LAUNCH` | launcher selection: `mock` (default/auto) \| `hlthunk` (real; falls back to mock without a device) |
| `GAUDI_SUBMIT` | submission transport: `legacy` (default — direct user-CB CS chunks on the TPC queue; no FW needed) \| `sched` (f/w scal scheduler via the ECB envelope) \| `stream` (production scal ccb ring, plan §H3c). `sched`/`stream` need the FW bring-up and fall back with a clear log when it is absent |
| `GGML_GAUDI_PIPELINE` | `1`: pipelined submission — every node is submitted without waiting and the graph drains once (up to 64 in-flight SRAM launch slots). **Default off and superseded by `GGML_GAUDI_BATCH`**: a CS is FIFO only per queue, and an op's partitions span several queues, so a consumer partition can read a producer's output before the producer's partition on another queue retired whenever their index-space mappings differ (the K16 quantizer bug and the e2e word-salad bug). Batch mode gets the same "submit the graph, wait once" shape with explicit ordering, and forces this off |
| `GGML_GAUDI_TPC_PARTS` | TPC partitions per launch (default: the selected dcores' TPC count; 1 = single TPC) |
| `GGML_GAUDI_BATCH_PIPE` | `0`: restore submit-then-wait for batch passes. Default ON: a pass is staged into its own SRAM image region while the previous pass executes, and the wait is deferred to the next flush, so the host build and the staging DMA overlap the device. One compute CS is in flight at a time, so no cross-pass ordering edge is needed. Measured Llama-1B Q8_0 tg16 48.09 -> 63.44 (+32 %), pp32 312.9 -> 345.9; it cannot help a graph whose `graph_compute` holds a single pass (the 27B: median 1, 1B: median 5) |
| `GGML_GAUDI_MIN_ITEMS_PER_PART` | work items a non-GEMV **decode** launch needs per partition before it takes that partition (default **8**; `0` disables). Prefill, GEMV and stream-flagged launches (`items_are_streams`, e.g. the h1365 FA decode fill) are exempt. Every partition is a CB (~1.7 KiB) plus a chunk plus its publish/wait, and this is the cheap half of S13: 27B tg8 5.61 -> 5.75, 1B tg16 47.31 -> 48.09 at 8; `=16` gives the 27B 5.99 but costs the 1B 1.4 % (its 2048-wide activations are only 32 items) |
| `GGML_GAUDI_TPC_DCORE_MASK` | dcores to launch on, 4 bits (default `0x1`; `0x3` is the measured sweet spot for large N, `0xf` works but flattens) |
| `GGML_GAUDI_CS_SINGLE` | `0`: one CS + wait per partition instead of one multi-chunk CS (default on) |
| `GGML_GAUDI_IMG_SLOT` | launch/pass image slot granule in bytes (default **64**; 64..0x4000, rounded up to a power of two). Each chunk's CB is placed at `round_up(cb_size, granule)` and only the packed extent is staged. The image lives in host memory mapped into the device MMU, so it crosses PCIe at ~4-5 GB/s and padding is pure cost: a partition CB is the full 0x5DC-byte descriptor plus control packets (~1.7 KiB) and used to sit in an 8 KiB (per-launch) or 4 KiB (batch) slot. Packing to the 64 B every CB already has took the 1B's `stage` bucket 215 -> 76 us/pass, tg16 36.6 -> 46.1 and pp32 249.6 -> 274.4 t/s, 27B Q4_0 3.74 -> 4.03 / 27.7 -> 29.0; the op gate stays 387/387 and the determinism hash stays the CPU's |
| `GGML_GAUDI_IMG_ARENA` | `0`: restore the pre-S13-B per-pass image (default **on**). The durable form removes the mailbox ring — completion words are indexed by (op-in-pass, partition) and "done" is a per-pass **sequence** the producers publish and the consumers wait for, so the words are never cleared and the 16-pass ring-clear DMA is gone — and puts every CB/data block in a session-resident, content-addressed SRAM arena: a pass stages only bytes it has never built. Steady state on the 1B: **225 of 255 decode passes stage 0 B**, 4.3 MB per 16-token run (0.27 MB/token) instead of 107 MB. `stage` 80 -> 13 us/pass (1B, decode). Card same-binary A/B: 27B Q4_K_P tg16 **7.23 -> 7.86 (+8.7 %)** / pp32 48.18 -> 50.08, 27B Q4_0 tg8 7.89 -> **8.70 (+10.3 %)** / tg16 7.89 -> **8.79 (+11.4 %)**; 1B Q8_0 tg16 79.48 -> 80.62, Q4_K_M 76.56 -> 77.63 (its passes are long enough that the host work was already hidden behind the device — the item's 1B premise was wrong). MUL_MAT 532/532, determinism 8/8. Requires the chunk ordering carrier (`BATCH_SYNC=kernel` and `BATCH_PUB=msg` are ignored with a log line, because the sequence needs a real publish). **h38: the arena's content key is not injective, so a hit is now confirmed by `memcmp`** — the old hash's final fold let two real templates collide (the D4-Q4_0 pair's CBs for two layers, differing only in four weight-plane address words) and one layer silently ran another's command buffer. A mismatch appends and orphans the resident block; every hash lane now also goes through a full avalanche finalizer |
| `GGML_GAUDI_CB_DUMP` | dir: write every built partition command buffer, **in both carriers**, as `<seq>_<kernel>_p<part>.bin` plus a `.txt` sidecar (mode, records, SO/tid, publish/carry, every tensor record and the CB offset of each patch word). `GGML_GAUDI_CB_DUMP_KERNEL=<substr>` filters by kernel name, `_MAX=<n>` caps the count (default 2048). This is the h38 item-0 tool: diffing a per-op CB against a batch CB and classifying every word as mailbox / SO / publish / operand / environment is what proved the pair's launch form identical (`tools/cb_diff.py` in the builder repo) |
| `GGML_GAUDI_SO_PER_PART` | `0`: share one SOB address across partitions instead of one slot per partition (default on; address-only A/B probe). The descriptor's SO write is **not** a completion signal here (waits are CS seqs or mailbox words), and it writes 0 rather than "+1": an SOB is a 15-bit counter, per-op mode reuses slots 0..5, and the old increment tripped the SM's "calculated SO value overflow/underflow" at exactly 32,768 launches, resetting the device — the BATCH=0 wedge of 2026-10-30. The old per-CB `msg_short .. set 0` reset never reset anything (mode 0 is not set) and is gone |
| `GGML_GAUDI_SO_FIXED` | hex: pin the completion SOB offset (probe override) |
| `GGML_GAUDI_HOST_BUFT` | `0`: stop claiming host buffers for GAUDI ops (P1a; **on by default**). Host tensors are pinned into the device MMU with `hlthunk_host_memory_map` on first use and descriptors carry the returned VA; `tensor->data` stays the host pointer. This is what lets a host-resident KV cache (including the CPU buft that `-nkvo 1` uses) be read and written by TPCs without a whole-cache copy, and it gates the P1b `ROPE`/`SET_ROWS` claims. Measured (Llama-3.2-1B Q8_0, `-p 32 -n 16 -nkvo 1`): off 82.4 / 17.8 t/s, on 83.5 / 20.8, on + P1b 85.0 / 26.5 |
| `GGML_GAUDI_BATCH` | `1`: **batch pass (S11)** — one CS per graph pass instead of one per op. Each op's partition chunks go into one SRAM image; every producer partition publishes a completion word from a `signal` TPC chunk on its own queue, each consumer queue opens with a `wait_so` chunk that spins on those words, and `synchronize()` does one `submit_at_group` + one wait. Ordering is per op by address range (newest writer per operand, WAR edges included), so it is exact where the S8 pipeline was racy. Card: coherent and ahead of the per-op path — pp32 85.7 / tg16 29.4 t/s vs 85.0 / 26.4, op gate 380/380 both ways. **Never publish with a QMAN `msg_long` after `tpc_execute`** (not ordered after the engine retires — that was the multi-op word salad; `GGML_GAUDI_BATCH_PUB=msg` reproduces it). The per-MUL_MAT quantize→GEMV drain is skipped in this mode (the wait chunks order the pair) and a pass flushes at 256 chunks (the driver rejects more than 512) |
| `GGML_GAUDI_BATCH_SYNC` | ordering carrier: unset = **`signal`/`wait_so` chunks** (the default since 2026-10-29 — the only sound one), `kernel` = the in-kernel form (`kernels/sync_gaudi2.h`: every kernel publishes its word in its epilogue and waits on its deps' words in its prologue). The two interoperate — both use the same mailbox words. **The in-kernel form is NOT deterministic on the card**: greedy decoding gives a different continuation on every run, and the A/B that isolates it is the waiter alone (same mailbox, same dep lists). One TPC is 5/5 identical to the CPU reference, many TPCs are not, while the chunk carrier is 5/5 CPU-exact either way — TPC_Coherency has no memory-level ordering between kernels (`st_tnsr → ld_tnsr` is incoherent even inside one kernel), so spinning on a word orders the instructions but not the loads after it. Cost of the sound carrier: tg16 ~29 vs ~36 in-kernel (`-p 32 -n 16`, Llama-3.2-1B Q8_0); making it cheaper is open work, and any number measured in-kernel is a stopwatch |
| `GGML_GAUDI_BATCH_PUB` | `msg`: publish with the old QMAN `msg_long` tail instead of the `signal` TPC chunk — incorrect, kept as the A/B |
| `GGML_GAUDI_BATCH_WAR` | WAR edges (record inputs as writers too). **On in batch mode**; `0` disables. Needed because the shared scratch buffers can be rewritten while an earlier GEMV still reads them |
| `GGML_GAUDI_BATCH_PREVDEP` | `0`: drop the conservative "wait for the previous op" dependency (diagnostic — a range-tracking gap can bite) |
| `GGML_GAUDI_BATCH_DRAIN` | `1`: keep the per-MUL_MAT quantize→GEMV drain even in batch mode (debug) |
| `GGML_GAUDI_BATCH_SCRATCH_EPOCH` | `1`: per-op `scratch()` slices. Off by default — each slice is a separate allocation and this driver rounds every allocation to its 768 MiB page, so 32 slices exhaust the card |
| CS wait budgets | Compile-time constants in `gaudi-hlthunk-session.h`: **5 s** per launch, **60 s** per batch pass. The `GGML_GAUDI_CS_TIMEOUT_US` / `GGML_GAUDI_BATCH_TIMEOUT_US` overrides were removed in h1327 (the wait path reads no environment), so a hung wait now always takes 5 s or 60 s. The wait is a hung-device watchdog, not a latency bound, and the two carriers need different ones: a pass is a chain of up to 256 chunks, and the perf suite's decode-FA loop packs ~129 63-ms kernels into one = 8.1 s of device time. On 2026-10-30 that outlived the then-hard-coded 5 s, the caller gave up and tore the context down under a CS that was still running, and the driver reset the card (`tpc_hbw_rresp_err` + HMMU write-permission faults on the tensors the live kernel was reading). **Symptom to recognise:** the unfiltered `test-backend-ops perf` suite dies at the `kv=65536` FA group and every later allocation fails — a reset, not an allocator bug. `fattn_kv` rung sweeps the KV axis when you need to place the limit |
| `GGML_GAUDI_BATCH_TRACE` | `1`: per-op parts/operands/deps/slots, publish chunks, pass summaries, mailbox readback |
| `GGML_GAUDI_BATCH_FLUSH_EACH` | `1`: one op per pass (separates "the chunk form is wrong" from "the ordering is wrong") |
| `GGML_GAUDI_BATCH_ALLDEPS` / `_TARGET` / `_RING` / `_DELAY_US` | ordering probes: every op waits on every earlier one; the value producers write and waits demand (a target no producer writes proves the waits gate); mailbox ring depth; post-pass sleep |
| `GGML_GAUDI_BATCH_OP_DELAY` | QMAN `wait` cycles between ops — **measured dead end**, the packet does not actually delay |
| `GGML_GAUDI_ATTN` | `0`: stop claiming the fused `FLASH_ATTN_EXT` node. **Claimed by default** since the chunk carrier landed (2026-10-29): with batch mode it is one well-ordered launch per layer instead of a CPU tower. Re-A/B'd 2026-10-30 on the post-S18 carrier (Llama-3.2-1B Q8_0, `-p 32 -n 16`, `-r 3`, two runs each): with a **device** KV cache (`-nkvo 0`) it is pp32 **329.5 → 348.6**, tg16 **53.0 → 63.7** (+5.8 % / +20 %); with a **host** KV cache (`-nkvo 1`) prefill still gains (**338.9 → 356.7**) but decode loses **2.6 %** (59.5 → 58.0) — the host cache already puts the attention tower on the CPU either way. The pre-S18 justification (pp32 222.5 -> 208.6, tg16 29.6 -> 35.4) was measured on that older carrier |
| `GGML_GAUDI_ATTN_PREFILL` | `1`: also claim `FLASH_ATTN_EXT` when q carries more than one query token. Off by default because the token-axis kernel is exact but **slower than the CPU tower**: 1B Q8_0 `-nkvo 0` pp32 310.0 vs 328.6, pp128 351.7 vs 403.7, pp512 297.3 vs 386.5; 3B pp512 178.1 vs 199.0; 27B pp8 18.0 vs 24.1 (2026-10-31, one build, claim off vs on). Kept as the A/B seam and as the coverage path for the tiled body; correct at every width (FA-only op suite 153/153, `fattn_kv` NMSE <= 4e-7 at nt 8-32) |
| `GGML_GAUDI_ATTN_D256` | `0`: opt out; **default ON** (behind a device-resident K/V gate): also claim `FLASH_ATTN_EXT` at **head_dim 256** (qwen35's `key_length`). Formerly off by default on measured economics: the kernel is exact (the `fattn_kv` rung matches a double reference to 2.6e-12 at every shape, the FA-only suite is 35/35, and the **unfiltered suite is 646/646** with this on), but the only model that needs it — qwen35-27B, which ran `-nkvo 1` — lost decode when attention moved onto the TPC and read the host KV cache over PCIe: pp8/tg8 **25.16/5.57** on vs **24.38/6.13** off (2026-10-31, `-r 3`). h1204 flipped the default and gated the widening on a device-resident K/V, so the `-nkvo 1` path that motivated the old default is byte-identical (256 falls back to 64/128 on a host cache) |
| `GGML_GAUDI_FA_HEAD_PARALLEL` | h1365: **default ON** (`0` is the same-binary A/B opt-out). At decode (`n_tok == 1`) the FA dispatch sets `parts_hint = n_head * n_tok` and marks the launch's work items as independent streams (`gaudi_launch_desc::items_are_streams`), exempting it from the `GGML_GAUDI_MIN_ITEMS_PER_PART` floor and the decode cap so each (q head, q token) item gets its own TPC (24 heads → 24 TPCs instead of the floor's 3). The body already slices `start[0]..end[0]` and stores per item, so output is bit-identical. Prefill (`n_tok > 1`) keeps the launcher policy |
| `GGML_GAUDI_CLAIM_TRACE` | `1`: log why a candidate `FLASH_ATTN_EXT` node is not claimed |
| `GGML_GAUDI_CLAIM_EXTRA` | `1`: claim the qwen3.5 delta-net tower's `SCALE` + `SILU`/`SIGMOID`/`SOFTPLUS` ops. **Off by default because it measured slower**: qwen35-27B Q4_0, `-p 8 -n 8 -nkvo 1`, claims off 23.19 pp8 / 5.61 tg8 vs claims on 19.00 / 5.10, even though the split count falls 805 -> 517 — every claimed op adds a per-partition CB, a chunk and its publish/wait, and the CPU work it displaced was overlapping device work. It is a prerequisite for `-nkvo 0`, where an unclaimed op on a device-resident recurrent cache aborts |
| `GGML_GAUDI_Q6_K` | `0`: stop claiming Q6_K `MUL_MAT` (**claimed by default** since h22). The weight is decoded on the host repack into a byte plane plus a per-16-element fp16 scale plane, so the claim costs 1.125x the tensor's bytes in device memory; it is the seam for a same-binary A/B. qwen35-27B's only Q6_K tensor is `output.weight` (5120 x 248320): claim off vs on, one build, `-p 8 -n 8 -nkvo 1`, r=3: pp8 24.68 vs **26.06**, tg8 6.15 vs **6.87** (+5.6 % / +11.7 %) |
| `GGML_GAUDI_Q4K_KERNEL` | selects a Q4_K prefill **tile variant** by name (`ggml_gemv_q4_k_lanes_tok4` is the shipped 4x4, `ggml_gemv_q4_k_lanes` is the untiled kernel, and `ggml_gemv_q4_k_tok{T}_uj{U}` are the 4x2/2x4/4x8/2x2 grid built for the card sweep). Only consulted at `n_tok >= 4`; decode always uses the untiled kernel. 1B Q4_K_M pp512: 956.37 tiled vs 801.05 untiled |
| `GGML_GAUDI_Q4_K` | `0`: stop claiming Q4_K `MUL_MAT` (**claimed by default** since h23). Q4_K is affine, so the weight costs 0.625 B/elt in device memory against the GGUF's 0.5 (1.25x, the Q4_0 ratio) and its activation quantizer emits one extra f32 plane (the block sums). Llama-3.2-1B Q4_K_M, `-nkvo 0`, r=3: claim off vs on pp32 302.27 vs 298.95 (flat), tg16 45.79 vs **64.48**; the 1B Q8_0 (350.39/64.40) and 27B Q4_0 (26.01/6.89) controls are unchanged |
| `GGML_GAUDI_Q5_K` | `0`: stop claiming Q5_K `MUL_MAT` (**claimed by default** since h25). Q4_K's affine arithmetic with one 5-bit code per byte: the host repack folds `qh`'s fifth bit in, so the kernel loads one code per lane and does no unpack (its schedule is Q8_0's, not Q4_K's). The byte plane costs **1.45x** the GGUF's bytes in device memory (the Q6_K precedent) plus the same two fp16 scale/min planes; the tile dispatches at `n_tok >= 4` |
| `GGML_GAUDI_IQ4_XS` | `0`: stop claiming IQ4_XS `MUL_MAT` (**claimed by default** since h25). MXFP4's pair — Q4_0's nibble plane verbatim plus a **signed** f32 `d*(ls-32)` scale plane — with `kvalues_iq4nl` gathered through the same 256-byte replicated LUT path. No min term, so it uses the plain quantizer |
| `GGML_GAUDI_Q5K_KERNEL` | selects a Q5_K prefill **tile variant** by name (`ggml_gemv_q5_k_lanes_tok4` is the shipped 4x4, `ggml_gemv_q5_k_lanes` the untiled kernel, `ggml_gemv_q5_k_tok{T}_uj{U}` the 4x2/2x4/4x8 sweep). Only consulted at `n_tok >= 4` |
| `GGML_GAUDI_IQX_KERNEL` | the same seam for IQ4_XS (`ggml_gemv_iq4_xs_lanes_tok4` shipped, `..._lanes` untiled, `ggml_gemv_iq4_xs_tok2_uj4` the alternate tile) |
| `GGML_GAUDI_TPC_ROWS` | rows per work item for the f32 GEMV, 2/4/8/16 (default 1 — measured slower, catalogue K1) |
| `GGML_GAUDI_GEMV_LANES` | `1`: lanes=rows f32 GEMV (K5 prototype; opt-in, measured parity) |
| `GGML_GAUDI_Q8_TRACE` | `1`: step-by-step log of the quantized GEMV path (repack, quantize, launch) plus the backend lifecycle (init, buffer allocs, tensor set/get) |
| `GGML_GAUDI_LAUNCH_TIMING` | `1`: per-launch cost buckets (build / stage / submit / wait) to `stderr` |
| `GGML_GAUDI_PROFILE` | **profiling builds only** (`-DGGML_GAUDI_PROFILING=on`; off by default so a production binary carries no span code). `1` -> stderr, any other value -> that CSV path. One row per event `kind,name,t0_us,dur_us,a,b,c`: `graph` (a GAUDI graph_compute), `op` (host enqueue per ggml op, with its shape), `pass` (submit..wait = device busy), `stage`, `copy` (h2d/d2h, bytes, bounced) and **`api` for every libhlthunk call** — the shim wraps them all, so nothing host-side hides. t0 makes a timeline: inside graph spans is the backend, between them is host-side llama.cpp. Summarise with `docker-gaudi/tools/ggml_prof.py <csv> --last-graphs N` |
| `GGML_GAUDI_PERF_LOGGER` | profiling builds only: the per-op table in ggml-Vulkan's shape (`<op sig>: n x us = total (GFLOPS) [dev X / host Y]` + `Total time`), printed per graph_compute; `GGML_GAUDI_PERF_LOGGER_FREQUENCY=N` prints every Nth graph. Device µs per op are exact on the per-op carrier — run with `GGML_GAUDI_BATCH=0` |
| `GGML_GAUDI_BOUNCE` | `0`: restore the per-copy host map/unmap for the small host<->device copies (A/B). Default bounces them through a session-lifetime 4 MiB staging buffer — the ~200 µs unmap per copy cost the 27B 38 % of its decode |
| `GGML_GAUDI_DUMP_DESC` | `1`: dump the built `Gaudi2TpcDesc` before each launch |
| `GGML_GAUDI_LUT_PARTIAL` | `1`: accept a 64 KB (`func32`-only) TPC LUT payload instead of the full `tpc_func_lut.bin` |
| `GGML_GAUDI_REQUIRE_LUTS` | `1`: fail a launch whose kernel needs LUTs when the payload is missing |
| `GGML_GAUDI_REPACK_DEBUG` | `1`: log every quantized weight repack |
| `GGML_GAUDI_KERNEL_PATH` | kernel ELF dir (default `./kernels`; files `<name>_gaudi2.o`, `ggml_` prefix stripped) |
| `GGML_TEST_PRINT_ERR` | test binary: print per-case NMSE for `MUL_MAT` (used for the 5e-4 quantized gate) |
| `GGML_GAUDI_FAKE` | path to `libggml-gaudi-stub.so` — CI mode (fake device over an mmap pool) |
| `GGML_GAUDI_STUB_COMPUTE` | `1`: the mock launcher CPU-computes claimed ops over the stub pool |
| `GGML_GAUDI_LIBRARY` | explicit libhlthunk path (default SONAMEs `libhlthunk.so` / `libhl-thunk.so`) |
| `GGML_GAUDI_STRICT_VERSION` | `1`: fail device init when hlthunk's version lacks the pinned train (`1.24.2`) |
| `GGML_GAUDI_TPC` | launch-TPC index (default: first enabled); the FW bring-up path uses a dcore whose SM is reachable (dcore3 = index 18) |
| `GAUDI_SM_DCORE` / `GAUDI_SM_QID` | `fw_sm_config` target SM + submitting QMAN (defaults 3 / 132) |
| `GAUDI_FW_STEPS` | `fw_bringup` bitmask: 1 halt, 2 SM env, 4 scheduler, 8 scheduler handshake, 16 NOP kernel, 32 engine, 64 activate (default `0x7f`) |
| `GAUDI_FW_SCHED_ARC` | scheduler ARC to bring up (default 1 = scaleout_recv; qids 60/64/68/72 for arcs 0-3, 56/128 for the MME slaves) |
| `GAUDI_FW_SCHED_CFG` / `GAUDI_FW_SCHED_RAW` | use the ported scheduler-config fill / the plain core program instead of scal's captured ref + replay |
| `GAUDI_FW_SCHED_NO_TAIL` | `1`: skip arc 1's captured monitor head + dup-eng tail (implied for arcs other than 1) |
| `GAUDI_FW_SM_REPLAY` | `0`: skip scal's captured configureMonitors replay (default on — the FW re-arms those monitors) |
| `GAUDI_FW_SM_SNAP` | `1`: dump each SM's armed monitors right after RUN (diagnostic) |
| `GAUDI_FW_SCHED_ALL` | `0`: bring up only `GAUDI_FW_SCHED_ARC` instead of all six schedulers |
| `GAUDI_FW_SCHED_MME` | `1`: also load/RUN the two MME-slave schedulers (their two-half DCCM load is still being pinned down) |
| `GAUDI_FW_SCHED_STRICT` | `1`: a scheduler that cannot be prepared is fatal (default: MME slaves are skipped) |
| `GAUDI_FW_NOP` / `GAUDI_FW_NOP_FIELD` | load the synthesized TPC NOP kernel / the config dword to patch (default 0x14) |

## Memory: repacks, arena, LUTs

- **768 MiB allocation granularity.** Gaudi2's `device_mem_alloc_default_page_size`
  is 0x30000000 and `supports_user_set_page_size` is Gaudi3-only, so *every*
  `hlthunk_device_memory_alloc` is rounded up to 768 MiB. Per-weight allocations
  therefore cannot work (58 repacked weights exhausted 96 GB); quantized repacks
  sub-allocate from a per-fd **bump arena** that grabs one 768 MiB chunk at a
  time. A 1.2 B Q8_0 model fits in about two chunks.
- **Quantized weight repacks are one-time and cached** per `ggml_tensor`, dropped
  on `set_tensor` and when the buffer is released. The int8 MAC deinterleaves its
  operands and **the map depends on the intrinsic**: the single-operand `mac.i8`
  is 2-way (lane L takes input positions 2L / 2(L-128)+1), the x2 form
  `v_i8_mac_x2_b` — what all three quantized kernels now ship — is 4-way
  (`lane = 128*(p&1) + 64*((p>>1)&1) + (p>>2)`), measured with the sim probe
  `kernels/tests/x2_probe_test.cpp`. Each repack is the inverse permutation of its
  kernel's map (plus N padding to a 256 multiple) so row r lands back in lane r
  and the accumulator comes out in natural row order — **Q8_0, Q4_0 and MXFP4 use
  the same formula**; a kernel still on the single-operand form would need the
  other one. Q8_0's plane is `N_pad*K` bytes + `N_pad*(K/32)` fp16 scales; Q4_0's
  is half the bytes plus the same scales; Q6_K's is `N_pad*K` bytes (the raw
  6-bit code, -32 in the MAC) + `N_pad*(K/16)` fp16 scales holding d*scale; Q4_K keeps
  Q4_0's packed nibbles (re-paired so both nibbles of a byte are one 32-element
  sub-block) and adds **two** `N_pad*(K/32)` fp16 planes, `d*sc6` and `dmin*m6`, because
  it is the first affine type; **Q5_K** uses the same two fp16 planes but a
  **one-byte-per-element** code plane (`N_pad*K` bytes, the 5th bit folded in by
  the host) so the kernel does no unpack; **IQ4_XS** is MXFP4's pair with the
  `kvalues_iq4nl` LUT and a signed f32 scale plane. f32 / f16 / bf16 weights are read in
  place, no repack.
- **TPC LUT payload.** Any kernel that lowers a cross-lane reduce
  (`v_f32_reduce_add` → `lookup_1c/2c`) reads the four function tables through
  the `lut_func{32,64,128,256}` base registers, so the launcher programs those
  bases on every launch from `tpc_func_lut.bin` (0xD4000 B, layout
  `[func256][func128][func64][func32]`). The file is a runtime artifact under
  `build_gaudi/kernels/`, never committed. A 64 KB `func32`-only payload makes a
  reduce silently wrong (it sums 20 lane weights instead of 64);
  `GGML_GAUDI_LUT_PARTIAL=1` is the explicit escape hatch.

## Bringing up a card (H3b)

The ladder binary ships beside the tests (`bin/gaudi-bringup`), staged to
`build_gaudi/` by the builder repo. On the card host (Docker + habanalabs DKMS
1.24.x, driver ≥ image):

```
run_device.sh --host <user@host> -- ./gaudi-bringup smoke         # rung 1: always first
run_device.sh --host <user@host> -- ./gaudi-bringup load_and_exe  # rung 2 (debugfs: sudo)
run_device.sh --host <user@host> -- ./gaudi-bringup tcl_readback  # rung 3: pins the TCL layout
run_device.sh --host <user@host> -- ./gaudi-bringup add_launch    # rung 4: ADD on device
run_device.sh --host <user@host> -- ./gaudi-bringup sob_chain     # rung 5
run_device.sh --host <user@host> -- ./gaudi-bringup scal_stream   # §H3c a/b: FW + ring probe
run_device.sh --host <user@host> -- ./gaudi-bringup qman_reset    # §H4 M1: halt + resetQMANs
run_device.sh --host <user@host> -- ./gaudi-bringup fw_image      # §H4 M2: parse the FW images
run_device.sh --host <user@host> -- ./gaudi-bringup fw_load       # §H4 M2: load DCCMs
run_device.sh --host <user@host> -- ./gaudi-bringup fw_hbm        # §H4 M3a: HBM slots
run_device.sh --host <user@host> -- ./gaudi-bringup fw_sm_config  # §H4 M4/1: SM env, actively verified
run_device.sh --host <user@host> -- ./gaudi-bringup fw_bringup    # §H4 M4/2: the whole init (GAUDI_FW_STEPS)
run_device.sh --host <user@host> -- ./gaudi-bringup gemv_perf     # H4 perf: median us/run + GB/s + GFLOPS
run_device.sh --host <user@host> -- ./gaudi-bringup fattn_kv      # decode FA at one n_kv (GAUDI_FA_KV/NHK/GQA/DK/SPARSE), host-checked
run_device.sh --host <user@host> --env GGML_GAUDI_LAUNCH=hlthunk  # B6: exit criteria
```

### Compute runbook (no FW needed)

`GAUDI_SUBMIT=legacy` (the default) submits each launch as direct CS chunks on
the TPC queue, using the `Gaudi2TpcDesc` + SRAM command buffer path pinned in
`h3-oracle-notes.md` §24/§25. This is the whole shipped compute path; the FW
rungs below are a separate, still-open milestone.

```
run_device.sh --host <h> --ops "ADD MUL_MAT"                       # 12/12 + 23/23
run_device.sh --host <h> --env TEST_MODE=perf --ops MUL_MAT        # perf suite (gate on the log)
run_device.sh --host <h> --env GGML_TEST_PRINT_ERR=1 --ops MUL_MAT # per-case NMSE (5e-4 quantized gate)
run_device.sh --host <h> --env GAUDI_GEMV_RUNS=60000 \
  -- ./gaudi-bringup gemv_perf                                     # sustained-launch gate
run_device.sh --host <h> --env GAUDI_GEMV_K=14336 --env GAUDI_GEMV_N=16384 \
  -- ./gaudi-bringup gemv_perf                                     # the reference shape
```

`test-backend-ops` prints `Backend GAUDI: OK` and exits 0 even when a perf case
fails — gate on the log (a `runs -` line per claimed case, no `submit rejected`
/ `failed to allocate tensors` / graph-compute failure).

End to end (Llama-3.2-1B Q8_0, staged under `build_gaudi/models/`):

```
run_device.sh --host <h> -- ./llama-bench -m models/<model>.gguf -p 32 -n 16 -ngl 99 -nkvo 1
```

`-nkvo 1` is the only extra flag: `SET_ROWS`/`GET_ROWS` are unclaimed, so the KV
cache has to stay on the host. Weights now land on the device from plain
`-ngl 99` — the loader's 512-token weight probe is a batched `MUL_MAT` and is
claimed (before K16 it silently left every weight on the CPU, and `-ot` was
needed to force placement).

Measured on a Gaudi2 (one process, `-r 2`): pp32 **820.3 t/s** and tg16
**31.77 t/s** versus CPU 314.9 / 39.7 — prefill is 2.6x the CPU and decode is
at ~80 %. Decode is still split-bound: the remaining 68 backend switches per
graph are the attention tower (`SET_ROWS`, `ROPE`, `FLASH_ATTN`, the attention
matmuls), which needs the KV cache to become device-readable. See D7/S11-S14 in
`protential-optimization.md`.

Measured op-level: at K=14336/N=16384, Q8_0 GEMV is 1180 µs against f32's
2879 µs (2.44x); the perf suite's m=4096/k=14336 case reports f32 710 µs
(166 GFLOPS), Q4_0 459 µs (256 GFLOPS), Q8_0 492 µs (239 GFLOPS) and MXFP4
495 µs (236 GFLOPS). Batched
GEMV keeps the same per-token rate (~250 GFLOPS at n = 2..512 for Q8_0/Q4_0, a
linear n-scaling in time), i.e. one launch covers the prompt but the kernel is
instruction-bound. The steady-state launch floor is ~260 µs, and the aggregate
streaming ceiling on this part is ~500 GB/s (20 % of 2.45 TB/s) regardless of
kernel shape.

### FW bring-up (H4 M1–M4, still open)

**The driver does not load the scheduler/engine ARC firmware** — `scal` does, and
until it does the ARCs are empty and *no* scal transport executes (`h3-oracle-notes.md`
§14). The vendor images ship with the habanalabs suite in
`/opt/habanalabs/engines_fw/`; `run_device.sh` mounts that directory read-only
into the device container. `qman_reset` proves the substrate (halt the launch
core, submit scal's `resetQMANs` program over the plain user-CB path) and
`fw_image` parses and validates the images.

**H4 M4 (`fw_sm_config`, `fw_bringup`)** is the FW bring-up itself. The SM
environment is verified *actively*: a monitor armed on dcore3's sync manager is
fired by an SOB increment from a dcore3 QMAN, and the CQ counter must move
(readback-shaped checks can pass while the FW still dies — §17). `fw_bringup`
runs scal's whole order in one process (halt/QMAN reset → SM env → scheduler
DCCM+HBM+config+RUN → `sched_type`/canary/heartbeat → optional NOP kernel →
engine config+handshake), with `GAUDI_FW_STEPS` selecting the last step so one
run yields one diagnostic state. The scheduler config is scal's own captured
arc-1 blob by default; `GAUDI_FW_SCHED_CFG=1` swaps in the ported fill. The
engine config is scal's captured 252-B blob (our vendored header is 176 B).
Recovery after a decode error: `echo 1 | sudo tee
/sys/class/accel/accel0/device/hard_reset` + ~60 s.

`GAUDI_SUBMIT=sched` (rung-1 v2) dispatches through the `SCHED_SUBMIT_BUF`
debug ioctl as a dispatch-static-ECB envelope; `GAUDI_SUBMIT=stream` (P1/§H3c)
writes `UPDATE_RECIPE_BASE_V2` + `DISPATCH_COMPUTE_ECB_LIST_V3` into the ccb ring
and rings the ACP PI doorbell. Both are inert without the FW and exist as the
bring-up surface, not the compute path. `--shell` drops into the device
container for debugfs/root probes. Rung 3 fixes are data edits (TCL stride/word
order in `gaudi-cb`) + a golden regen (`GAUDI_CB_GOLDEN_REGEN=1`).

## Pins

hl-thunk-open `2a06732` · habanalabs suite `1.24.2-481` (tools + DKMS UAPI) ·
host driver: DKMS 1.24.x (driver ≥ image). The full evidence trail with line
references: `agent-plans/llama.cpp/gaudi/h3-oracle-notes.md`.
