# ImmortalEngine v5.0 — Radiation-Hardened Neuromorphic Processing Engine

> Single-File Modular Monolith · C++17 · AVX2-Optional

| | |
|---|---|
| **Language** | C++17 |
| **Architecture** | Single-file modular monolith |
| **Model Type** | Restricted Boltzmann Machine (RBM) |
| **Input** | AER (Address-Event Representation) |
| **Output** | 128 × 128 grayscale reconstruction |
| **Hardening** | TMR · SEC-DED ECC · CRC-32 · CFI · Watchdog |

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Requirements](#2-system-requirements)
3. [Architecture](#3-architecture)
   - [3.1 Module Map](#31-module-map)
   - [3.2 Radiation Hardening Layers](#32-radiation-hardening-layers)
   - [3.3 RBM Core](#33-rbm-core)
   - [3.4 Per-Frame Data Flow](#34-per-frame-data-flow)
4. [Build & Deployment](#4-build--deployment)
5. [Configuration Reference](#5-configuration-reference)
6. [API Reference](#6-api-reference)
7. [Weight File Format](#7-weight-file-format)
8. [Known Weaknesses](#8-known-weaknesses)
9. [Future Enhancements](#9-future-enhancements)
10. [Radiation Event Statistics](#10-radiation-event-statistics)
11. [Glossary](#11-glossary)

---

## 1. Overview

ImmortalEngine v5.0 is a radiation-hardened, single-file C++17 implementation of a Restricted Boltzmann Machine (RBM) designed to process event-camera input in environments exposed to ionising radiation — including spacecraft, nuclear facilities, and high-altitude systems. It produces 128×128 grayscale image reconstructions from Address-Event Representation (AER) data streams.

The central design philosophy is **survivability**: every layer of the stack — from individual weight bits through accumulated gradients to the pseudo-random number generator — is protected against single-event upsets (SEUs) caused by cosmic rays or particle radiation flipping bits in SRAM.

| Principle | Implementation |
|---|---|
| Fault Tolerance | TMR + ECC + CRC layered on all critical state |
| Observability | Per-category SEU statistics; health-report API |
| Determinism | CFI triple-execution on hot paths; seeded PRNG |
| Minimal Footprint | Ternary weights `{-1,0,+1}`; sparsity-aware inner loops |
| Power-Cycle Safety | Atomic save + shadow copy; fantasy particle persistence |

---

## 2. System Requirements

### Build-Time Requirements

| Dependency | Minimum Version | Notes |
|---|---|---|
| C++ Compiler | C++17 | GCC 7+, Clang 5+, MSVC 2017+ |
| STL | C++17 STL | No additional third-party libraries required |
| AVX2 *(optional)* | Intel Haswell+ / AMD Ryzen+ | Scalar fallback compiled automatically without `-mavx2` |
| POSIX *(optional)* | Any POSIX OS | `std::rename()` atomic guarantees on POSIX filesystems |

### Build Commands

Standard build with AVX2 SIMD acceleration:
```bash
g++ -std=c++17 -O2 -mavx2 -o ImmortalEngine_v5 ImmortalEngine_v5.cpp
```

Scalar fallback (e.g. for ARM, RISC-V, or unknown ISA):
```bash
g++ -std=c++17 -O2 -o ImmortalEngine_v5 ImmortalEngine_v5.cpp
```

Debug build with sanitizers:
```bash
g++ -std=c++17 -g -fsanitize=address,undefined -o ImmortalEngine_v5_dbg ImmortalEngine_v5.cpp
```

### Runtime Requirements

| Resource | Requirement |
|---|---|
| RAM | ~96 MB minimum (see memory breakdown below) |
| Storage | ~12 MB per weight checkpoint (primary + `.shadow`) |
| AER Input | Exactly 4,096 `uint16_t` events per frame |
| Hardware RNG | Recommended (`std::random_device`); falls back to fixed seed `0xDEADBEEF` |
| Filesystem | POSIX for atomic rename; NTFS also works on modern Windows |

### Memory Breakdown

| Structure | Size | Description |
|---|---|---|
| `ECCWeightStore` (×3 copies) | ~12 MB | 128 hidden × 16,384 visible × 3 × 2 bytes |
| `w_cache_` (int8 flat array) | ~2 MB | Decoded weight cache for fast arithmetic |
| `TMRAccum` pos/neg_assoc_ (×2) | ~48 MB | 3 copies × 2 arrays × 128 × 16,384 × 4 bytes |
| `delta_residual_` | ~2 MB | Persistent per-weight gradient residuals |
| PRNG buffer | 64 KB | Pre-generated random byte buffer |
| `TMRBoolVec` fantasy_ (×3) | ~400 B | 128-bit fantasy particle × 3 copies |
| **Total (approximate)** | **~64–96 MB** | Dominated by `TMRAccum` arrays |

---

## 3. Architecture

ImmortalEngine is structured as a single translation unit divided into ten namespaced sections. Every section encapsulates a distinct concern; dependencies flow strictly downward (lower section numbers have no upward imports).

### 3.1 Module Map

| § | Namespace / Class | Responsibility |
|---|---|---|
| 1 | `rh_crc` | CRC-32 (IEEE 802.3) — integrity fingerprinting for weights, outputs, and save files |
| 2 | `rh_ecc` | SEC-DED Hamming ECC — single-bit correction / double-bit detection per weight byte |
| 3 | `rh_tmr` | Triple Modular Redundancy — majority-vote store for scalars, vectors, and accumulators |
| 4 | `rh_weightstore` | `ECCWeightStore` — layered ECC+TMR weight storage with background scrub |
| 5 | `rh_watchdog` | Watchdog — output sanity, CRC anchoring, freeze/divergence detection, stall timing |
| 6 | `rh_rand` | `RHRandBuffer` — TMR-protected xorshift32 PRNG with zero-state guard |
| 7 | `rh_cfi` | Software CFI — triple-execute + majority-vote for hot deterministic functions |
| 8 | `immortal` | `ImmortalEngine` — RBM core: AER decode, positive phase, negative phase, weight update, reconstruct |
| 9 | `testbench` | Test stimulus, PGM writer, and self-tests for ECC / CRC / TMR / PRNG / CFI |
| 10 | `main()` | Entry point — self-test, 100-frame rotating-bar demonstration, health report |

### 3.2 Radiation Hardening Layers

Twelve independent hardening mechanisms are applied in a defence-in-depth stack:

| Tag | Category | Mechanism | Protected Asset |
|---|---|---|---|
| RH-1 | State | TMR majority vote | Fantasy particle, scalar parameters, PRNG state, accumulators |
| RH-2 | Storage | SEC-DED Hamming ECC | All 2M weight bytes (corrects single-bit, detects double-bit) |
| RH-3 | Liveness | Watchdog / heartbeat | Frame timing, frozen output detection, divergence alarm |
| RH-4 | Integrity | CRC-32 scrubbing | Weight array — periodic sweep corrects silent drift |
| RH-5 | Compute | Majority-vote read | Accumulator paths (`pos_assoc_`, `neg_assoc_`) |
| RH-6 | I/O | Poison detection | Input anomaly (abs-rate threshold), output mean range |
| RH-7 | Stack | Stack canaries | Hot entry point (`process_aer_events`) guard word |
| RH-8 | Compiler | AVX2 scope fix | Loop variable declared before `#ifdef` guard |
| RH-9 | Numerics | Phase scale normalisation | Positive/negative activation imbalance |
| RH-10 | Init | Zero-initialisation | All heap allocations; no uninitialised reads |
| RH-11 | CFI | Triple execution vote | Pixel index computation, sigmoid approximation |
| RH-12 | Entropy | TMR PRNG + zero-state guard | xorshift32 state; reseeds from hardware entropy on zero |

### 3.3 RBM Core

The model is a standard binary-visible, binary-hidden RBM trained online using Persistent Contrastive Divergence (PCD-k):

| Parameter | Value | Notes |
|---|---|---|
| Visible units | 16,384 | 128×128 pixel AER input |
| Hidden units | 128 | Feature detectors |
| Weight alphabet | `{-1, 0, +1}` | Ternary; ~33% sparsity at init |
| Gibbs steps (k) | 5 | `DEFAULT_FANTASY_CHAINS`; tunable |
| Learning rate | 0.5 | Constructor parameter |
| DP noise scale | 0.1 | Laplacian-style weight noise |
| Update threshold | 4 | `WEIGHT_UPDATE_THRESHOLD`; residual carried forward |

### 3.4 Per-Frame Data Flow

Each call to `process_aer_events()` executes the following pipeline:

| # | Step | Detail |
|---|---|---|
| 1 | AER Decode | 4,096 `uint16_t` events → `vis_rate_` int8 map; pixel index via CFI vote |
| 2 | Rate Normalisation | EMA of max-abs-rate; `vis_rate_` scaled to ±127 (FIX-13) |
| 3 | Anomaly Check | Mean absolute rate vs `anomaly_threshold_` (RH-6) |
| 4 | Cache Refresh | Decode ECC+TMR weights into `w_cache_` if `cache_dirty_` |
| 5 | Positive Phase | Sparse vis→hid activation; accumulate `pos_assoc_` via `TMRAccum` |
| 6 | Negative Phase (PCD-k) | k Gibbs steps on fantasy particle; mixing check + stall recovery |
| 7 | Weight Update | `delta = pos − neg + DP noise`; residual accumulation; ternary snap |
| 8 | Reconstruct | Fantasy hid→vis activation → `recon_vis_` uint8 image |
| 9 | Output Validation | Watchdog checks mean, variance, inter-frame CRC (RH-3) |
| 10 | Periodic Housekeeping | TMR scrub (×16), accumulator scrub (×8), ECC+CRC scrub (×64) |

---

## 4. Build & Deployment

### Quick Start

```bash
# 1. Build
g++ -std=c++17 -O2 -mavx2 -o ImmortalEngine_v5 ImmortalEngine_v5.cpp

# 2. Run self-tests + 100-frame demo
./ImmortalEngine_v5

# 3. Inspect outputs
ls recon_*.pgm   # PGM reconstructions at frames 0, 20, 40, 60, 80
ls *.bin         # Weight checkpoint + shadow copy
```

### Expected Self-Test Output

```
[SELFTEST] ECC  ... PASS
[SELFTEST] CRC  ... PASS
[SELFTEST] TMR  ... PASS
[SELFTEST] PRNG ... PASS
[SELFTEST] CFI  ... PASS
```

### Deployment Checklist

- Verify hardware RNG is available (`/dev/urandom` on Linux; `std::random_device` falls back silently if absent)
- Confirm filesystem supports atomic rename (ext4, APFS, NTFS — avoid FAT32 or network mounts for weight files)
- Ensure write access to working directory for `.bin` and `.shadow` weight files
- If deploying without AVX2, remove `-mavx2` and re-benchmark — scalar fallback is functionally identical
- Tune `FRAME_EVENTS` (4,096) to match the physical event camera packet size
- Set `learning_rate = 0.0` to run inference-only after training

### Embedding as a Library

ImmortalEngine is a single translation unit. To embed in a larger project:

- Remove or guard `main()` with `#ifndef IMMORTAL_NO_MAIN`
- Include the file as a `.cpp` compilation unit or wrap in a static library
- Link with `-lstdc++ -lm` on Linux; no additional system libraries required

---

## 5. Configuration Reference

### Constructor Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `learning_rate` | `float` | `0.5` | Stochastic weight update probability scale |
| `dp_noise_scale` | `float` | `0.1` | Differential privacy noise magnitude |

### Compile-Time Constants

| Constant | Default | Description |
|---|---|---|
| `IMAGE_WIDTH` / `HEIGHT` | `128` | Input and output image dimensions |
| `VIS_UNITS` | `16,384` | Must equal `IMAGE_WIDTH × IMAGE_HEIGHT` |
| `HID_UNITS` | `128` | Number of hidden (feature) neurons |
| `FRAME_EVENTS` | `4,096` | AER events per call; must match camera packet size |
| `DEFAULT_FANTASY_CHAINS` | `5` | PCD-k Gibbs steps per frame |
| `WEIGHT_UPDATE_THRESHOLD` | `4` | Minimum residual magnitude to trigger update |
| `SCRUB_INTERVAL` | `64` | Frames between full ECC+CRC sweeps |
| `TMR_SCRUB_INTERVAL` | `16` | Frames between fantasy TMR scrubs |
| `ACCUM_SCRUB_INTERVAL` | `8` | Frames between accumulator TMR scrubs |
| `MAX_FRAME_INTERVAL_MS` | `5,000` | Watchdog stall threshold in milliseconds |
| `FREEZE_DETECT_FRAMES` | `10` | Consecutive zero-variance frames before alarm |

---

## 6. API Reference

### `process_aer_events()`

```cpp
std::vector<uint8_t> process_aer_events(const std::vector<uint16_t>& aer_events);
```

| | |
|---|---|
| **Input** | Exactly `FRAME_EVENTS` (4,096) `uint16_t` AER event words |
| **Returns** | `VIS_UNITS` (16,384) `uint8_t` pixels [0–255] in row-major order |
| **Throws** | `std::runtime_error` if `aer_events.size() != FRAME_EVENTS` |
| **Side effects** | Updates weights, fantasy particle, accumulators; may write to `stderr` on anomalies |

### `save_weights()` / `load_weights()`

```cpp
bool save_weights(const std::string& filename) const;
bool load_weights(const std::string& filename);
```

`save_weights` performs an atomic write to `filename` with a shadow copy at `filename.shadow`. `load_weights` tries the primary file first, then falls back to `.shadow`; retains random weights on total failure. Both return `true` on success.

### `print_health()`

```cpp
void print_health(std::ostream& os = std::cout) const;
```

Dumps all SEU statistics to the given stream. See [Section 10](#10-radiation-event-statistics) for counter definitions.

### AER Event Encoding

Each `uint16_t` event word packs three fields:

| Bits | Field | Value |
|---|---|---|
| `[15:8]` | x (column) | 0–127 pixel column address |
| `[7:1]` | y (row) | 0–127 pixel row address |
| `[0]` | polarity | `1` = ON event (+8 rate), `0` = OFF event (−8 rate) |

---

## 7. Weight File Format

Weight files use a simple binary layout with two independently CRC-protected regions:

| Offset | Size | Content |
|---|---|---|
| `0` | 2,097,152 B | Raw `int8_t` weight array (`HID_UNITS × VIS_UNITS`), row-major |
| `2,097,152` | 4 B | CRC-32 of weight array (little-endian `uint32_t`) |
| `2,097,156` | 16 B | Fantasy particle packed bits (128 bits = 16 bytes) |
| `2,097,172` | 4 B | CRC-32 of fantasy bytes (little-endian `uint32_t`) |

The `.shadow` file is an identical copy written before the atomic rename of the primary. On load failure the engine falls back to `.shadow` automatically.

---

## 8. Known Weaknesses

### 8.1 Machine Learning Limitations

**No visible bias terms.** The RBM omits visible bias vectors, forcing the model to represent the marginal pixel distribution entirely through hidden-unit interactions. This limits expressiveness — especially for cameras with non-uniform dark-current baselines or persistent hot pixels. Adding per-pixel bias terms would cost an additional `VIS_UNITS` parameters but significantly improve reconstruction fidelity.

**Shallow architecture.** A single hidden layer of only 128 units is unlikely to learn complex temporal or spatial patterns from 16,384-pixel inputs. The effective capacity is less than one hidden-unit bit per visible unit. Deep Boltzmann Machines or stacked RBMs would dramatically improve feature richness.

**Asymmetric phase representations.** The positive phase weights visible activations by `vis_rate_` (real-valued), while the negative phase samples binary visible units. This asymmetry means the model is not optimising a coherent energy function — the gradient is an approximation. A unified representation would produce more principled updates.

**Fixed negative-phase scale of 64.** `neg_assoc_.add()` increments by a constant `64` regardless of activation probability or firing rate. This ad hoc scaling is not derived from gradient theory and may cause systematic bias in the weight update direction, particularly when fantasy visible activations are sparse.

### 8.2 Performance Bottlenecks

**`TMRAccum` dominates memory.** The two `TMRAccum` arrays total ~48 MB — 50–75% of total RAM. Since accumulators are cleared every frame, the SEU exposure window is a single frame (~1 ms). The radiation-hardening benefit of TMR on ephemeral per-frame state is questionable relative to the memory cost.

**Positive phase not SIMD-accelerated.** The positive-phase vis→hid accumulation runs in scalar code. For a fully active frame (16K visible × 128 hidden), this is 2M multiply-accumulate operations per frame without AVX2 vectorisation. The negative phase has AVX2 acceleration; the positive phase does not.

**`diverge_history_` uses `erase(begin())`.**  The watchdog divergence history calls `erase(begin())` on a `std::vector` — O(n) per frame. While capped at 8 elements, a `std::deque` or fixed circular buffer would be cleaner.

### 8.3 Correctness Risks

**Shared global `SEUStats`.** `rh_tmr::g_stats` is a namespace-scope global. Multiple `ImmortalEngine` instances in the same process would share and conflate their radiation statistics — a silent bug for any multi-instance test harness.

**`std::rename()` atomicity not guaranteed on all targets.** On some Windows filesystems and non-POSIX embedded targets, `std::rename()` may not be atomic. A power failure mid-commit could result in a corrupt primary and an outdated shadow. True atomicity requires platform-specific `fsync` + directory-sync or a write-ahead log.

**CRC anchor not updated after ECC scrub corrects weights.** If `run_scrub()` corrects bits via ECC, the weight array changes — but `check_weight_crc()` still compares against the old anchor. This produces a permanent false-positive CRC mismatch after a legitimate correction, polluting the `crc_mismatches` counter indefinitely.

**No thread safety.** The engine contains no mutexes. Calling `process_aer_events()` from multiple threads concurrently produces undefined behaviour. This is intentional for deterministic embedded use, but must be documented clearly for any porting effort.

### 8.4 Minor Code Quality Issues

- `save_weights()` is declared `const` but calls `refresh_cache()` via `mutable` members — correct but fragile; a concurrent write to `w_store_` between cache refresh and file write produces a split read.
- `initialize_weights()` uses thresholds `r < 85`, `r < 170`, `else +1`, yielding a slightly non-uniform ternary distribution (~33.3%, ~33.3%, ~33.4%) because 256 does not divide evenly by 3.
- The watchdog freeze detector resets `freeze_counter_` on any non-zero variance frame. A single frame with minimal variation following a total freeze resets the counter, potentially masking a delayed freeze event.

---

## 9. Future Enhancements

### 9.1 Machine Learning Improvements

**Visible and hidden bias terms.** Add per-unit bias vectors (`bv` for visible, `bh` for hidden) initialised to `log(p/(1−p))` of marginal firing rates. Aligns the model with standard RBM theory and significantly improves reconstruction quality for sparse AER inputs. Both vectors are small (~16 KB total) and straightforward to protect with ECC+TMR.

**Deep Boltzmann Machine or stacked RBMs.** Stack two or three RBM layers trained greedily layer by layer. The first layer processes raw AER rates; subsequent layers learn increasingly abstract temporal features, enabling downstream classification or anomaly detection without changing the radiation-hardening infrastructure.

**Temporal convolution.** Replace the fully-connected visible layer with a locally-connected or convolutional structure. A 5×5 receptive field reduces parameters from 128 × 16,384 to 128 × 25 = 3,200 while gaining translation equivariance — a strong prior for event-camera data.

**Unified phase representations.** Normalise both the positive and negative phases to use the same representation (either both binary-stochastic or both real-valued mean-field), producing a gradient consistent with a single well-defined energy function.

**Principled negative statistics scaling.** Replace the fixed `64` scale factor in `neg_assoc_.add()` with a proper gradient term: `prob_hidden_given_neg_vis × vis_neg_value`. This requires storing per-hidden activation probabilities from the final Gibbs step — modest overhead, theoretically grounded update rule.

### 9.2 Radiation Hardening Improvements

**Re-anchor CRC after verified ECC corrections.** After `run_scrub()` successfully corrects ECC errors, update the watchdog CRC anchor to the corrected weight array. This eliminates the false-positive mismatch described in the weaknesses section and keeps the anchor tracking the true current state.

**Platform-specific atomic commit.** Implement a write-ahead log (WAL) or platform `fsync` + directory sync to guarantee atomicity on non-POSIX targets. On Linux: `fsync(fd)` + `fsync(dirfd)` before rename. On RTEMS or VxWorks: a custom sector-aligned commit strategy.

**Hardware ECC integration.** On platforms with hardware ECC memory (e.g. LEON3/4 SPARC), disable or thin the software ECC layer for weight storage and redirect that compute budget toward more Gibbs steps or a larger hidden layer. Provide a `IMMORTAL_HW_ECC` build flag to switch modes at compile time.

**Lockstep dual-core execution.** On dual-core radiation-tolerant processors (e.g. GR712RC), run two engine instances on separate cores and compare output frames byte-by-byte. Disagreement triggers a re-vote from a third checkpoint or a safe output substitution.

### 9.3 Performance Improvements

**AVX2-vectorise the positive phase.** Apply the same `int8→int32` widening multiply strategy used in the negative phase to the positive-phase vis→hid accumulation. Expected 4–8× speedup for fully active frames, bringing total per-frame compute budget closer to parity between phases.

**Replace `TMRAccum` with plain accumulators.** Since `pos_assoc_` and `neg_assoc_` are zeroed every frame and never survive a power cycle, their SEU exposure window is ~1 ms. Replacing `TMRAccum` with plain `std::vector<int32_t>` would reclaim ~48 MB of RAM at negligible radiation risk.

**Sparse weight storage.** With ternary weights, zero entries (~33% at initialisation) contribute nothing to matrix-vector products. A compressed sparse row (CSR) or bitmap-indexed format could skip zero-weight paths, reducing inner loop iterations and ECC scrub burden.

**Circular buffer for divergence history.** Replace the `std::vector` with a fixed `std::array<int, 8>` and a head index for O(1) appends. Eliminates the per-frame `erase(begin())` call and removes a heap allocation from the watchdog hot path.

### 9.4 Observability & Testing

**Fault injection test suite.** Add a dedicated harness that programmatically flips random bits in `w_store_`, `fantasy_`, and the PRNG state, then verifies that the engine continues producing valid output, SEU counters increment correctly, and scrub restores the original values — end-to-end validation of all hardening layers in software.

**Per-frame SEU rate estimation.** Extend `SEUStats` with a rolling per-frame SEU rate (events per 1,000 frames) alongside lifetime totals. Enables detection of a sudden increase in SEU rate — a potential indicator of entering a high-radiation zone or hardware degradation.

**Telemetry output.** Add a lightweight binary telemetry stream (one fixed-size struct per frame) containing frame counter, SEU counts, reconstruction CRC, and watchdog status. Trivially serialisable over UART or SpaceWire for ground-station monitoring without impacting real-time processing.

**Instance-scoped SEU statistics.** Move `g_stats` from a namespace global into an `ImmortalEngine` member. Enables per-instance statistics, supports multi-engine test harnesses, and eliminates the shared-state bug described in the weaknesses section.

---

## 10. Radiation Event Statistics

Call `engine.print_health()` at any time to dump current SEU counters. All counters are cumulative from engine construction.

| Counter | Meaning |
|---|---|
| `single_upsets` | TMR disagreements where two copies agreed — corrected automatically |
| `double_upsets` | Two of three TMR copies disagree — best-effort correction via first copy |
| `uncorrectable` | All three TMR copies differ — fallback to copy A, no correctness guarantee |
| `ecc_corrections` | Single-bit ECC corrections applied during weight reads |
| `ecc_double_errs` | Double-bit ECC errors detected (uncorrectable; zero output returned) |
| `crc_mismatches` | Weight CRC mismatches vs anchored reference — indicates corruption |
| `watchdog_trips` | Output sanity failures, frozen frames, or stall detections |
| `cfi_violations` | CFI triple-execution disagreements on hot-path computations |
| `prng_reseeds` | Zero-state rescues of the PRNG (should be rare; indicates SEU in PRNG state) |
| `fantasy_stalls` | Fantasy particle stall corrections (Gibbs chain not mixing) |
| `accumulator_corrections` | TMR majority-vote corrections on accumulator reads |

A healthy system in a low-radiation environment will show all counters at zero. In a high-radiation environment, `single_upsets` and `ecc_corrections` may increment regularly; `uncorrectable` and `ecc_double_errs` should remain near zero. A non-zero `crc_mismatches` count without accompanying ECC corrections suggests multi-bit corruption beyond ECC capability and warrants investigation.

---

## 11. Glossary

| Term | Definition |
|---|---|
| **AER** | Address-Event Representation — asynchronous spike-based output format used by event (neuromorphic) cameras |
| **CFI** | Control-Flow Integrity — detecting SEU-induced divergence in instruction execution by running functions multiple times and voting |
| **CRC-32** | Cyclic Redundancy Check (32-bit) — polynomial hash used to detect accidental corruption of data blocks |
| **ECC** | Error-Correcting Code — here specifically SEC-DED Hamming encoding that corrects one bit and detects two bits of error |
| **EMA** | Exponential Moving Average — weighted average where recent values contribute more, used here for input rate normalisation |
| **Fantasy** | In RBM terminology, the persistent Markov chain sample from the model distribution used in PCD training |
| **PCD-k** | Persistent Contrastive Divergence with k Gibbs steps — online training algorithm for RBMs |
| **PRNG** | Pseudo-Random Number Generator — here a TMR-protected xorshift32 |
| **RBM** | Restricted Boltzmann Machine — a two-layer probabilistic graphical model with visible and hidden binary units |
| **SEC-DED** | Single Error Correction / Double Error Detection — the class of Hamming codes implemented in `rh_ecc` |
| **SEU** | Single-Event Upset — a bit-flip in a memory cell caused by an energetic particle striking the semiconductor substrate |
| **SIMD / AVX2** | Single Instruction Multiple Data / Advanced Vector Extensions 2 — Intel/AMD CPU instructions processing 8 integers in parallel |
| **TMR** | Triple Modular Redundancy — storing three independent copies of a value and returning the majority vote on read |
| **Ternary** | Three-valued weight alphabet `{−1, 0, +1}` used in v5.0 for memory efficiency and simpler hardware multiplication |
| **WAL** | Write-Ahead Log — a commit protocol ensuring crash-safe persistence by writing a journal entry before modifying primary data |
