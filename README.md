# `dawgy-dsp-core`

Pure-Rust, `#![no_std]`, zero-dependency **physical modeling** and **partitioned convolution** DSP kernels — compiling to a **24 KB** `wasm32-unknown-unknown` binary with **zero heap allocations inside every `process` loop**.

Extracted directly from **[DAWgy Studio](https://daw.gy)**'s real-time `AudioWorklet` and offline parity rendering engine (`studio.daw.gy`).

---

## Included DSP Kernels

| Module | What it models | Highlights |
| --- | --- | --- |
| [`PluckedString`](./src/plucked_string.rs) | Dual-polarization fretted/plucked waveguide | Two-stage sustain, pick/pickup comb filtering, palm mute, fret buzz, harmonic node, stiffness dispersion, bends, slides, and legato |
| [`BowedString`](./src/bowed_string.rs) | Helmholtz stick-slip bowed string waveguide | Bow velocity/force/position (`beta`), rosin friction curve, finger damping, vibrato with onset ramp, portamento glide, and pizzicato |
| [`Convolver`](./src/convolver.rs) | Partitioned FFT/overlap-add body & room convolver | Deterministic real-time IR convolution allocated directly in the fixed WASM arena with zero audio-thread allocations |
| Coalescing Arena ([`lib.rs`](./src/lib.rs)) | Fixed-capacity `#![no_std]` bump/free-list allocator | 16-byte aligned `dsp_alloc` / `dsp_free` with adjacent-block coalescing and exact byte/allocation introspection |

## Highlights

- **24 KB release `.wasm`** (`opt-level = 3`, `lto = true`, `panic = "abort"`, `strip = true`) with zero external crates.
- **Native ↔ WASM parity:** The exact same `#![no_std]` Rust math runs in native `cargo test` and inside `wasm32-unknown-unknown` browser `AudioWorklet` threads.
- **Zero leaks across voice lifecycles:** Creating and destroying voices or convolvers returns 100% of arena bytes (`dsp_arena_used_bytes() == 0`, `dsp_arena_free_bytes() == dsp_arena_capacity_bytes()`).

---

## Quick Start

### Build & test locally

```bash
# Native Rust unit tests (12 tests covering allocator coalescing, waveguides, and convolver)
cargo test

# Compile the 24 KB release WebAssembly binary
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --release

# Run end-to-end WebAssembly integration tests in Node 20+
npm run test:wasm
```

### Use in JavaScript / WebAssembly

```js
import { readFileSync } from "node:fs";
import { loadDspCoreWasm } from "./js/runtime.mjs";

const dsp = await loadDspCoreWasm(
  readFileSync("./target/wasm32-unknown-unknown/release/dawgy_dsp_core.wasm")
);

const guitar = dsp.createPluckedString(48000);
guitar.setPick(0.22);
guitar.setPickup(0.18);
guitar.setTone(0.75);
guitar.pluck(110, 0.9); // A2

const dry = guitar.process(4096);
guitar.destroy();

const body = dsp.createConvolver(guitarBodyIr, 48000);
const wet = body.process(dry);
body.destroy();
```

### Use as a native Rust crate

```rust
use dawgy_dsp_core::{BowedString, PluckedString};

let mut plucked = PluckedString::new(48_000.0);
plucked.pluck(220.0, 0.85);
let sample = plucked.process_sample();

let mut bowed = BowedString::new(48_000.0);
bowed.note_on(440.0, 0.8);
let bowed_sample = bowed.process_sample();
```

## More from DAWgy Studio

- [DAW interchange guide](https://daw.gy/dawproject-reaper) — move Ableton Live, FL Studio, REAPER, Logic Pro, LMMS, and stem ZIP projects into a browser DAW.
- [Production guides](https://daw.gy/guides) · [Launch DAWgy Studio](https://studio.daw.gy) · [Free audio tools](https://studio.daw.gy/tools)

## License

MIT — see [`LICENSE`](./LICENSE). Built by [DAWgy Studio](https://daw.gy).
