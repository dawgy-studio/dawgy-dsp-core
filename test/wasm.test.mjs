import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadDspCoreWasm } from "../js/runtime.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const WASM_PATH = join(
  __dirname,
  "../target/wasm32-unknown-unknown/release/dawgy_dsp_core.wasm"
);

function rms(buf) {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    assert.ok(Number.isFinite(buf[i]), `sample ${i} must be finite`);
    sum += buf[i] * buf[i];
  }
  return Math.sqrt(sum / buf.length);
}

test("compiled dawgy_dsp_core.wasm synthesizes PluckedString, BowedString, Convolver and reclaims 100% of arena memory", async () => {
  const wasmBytes = readFileSync(WASM_PATH);
  assert.ok(
    wasmBytes.byteLength < 64 * 1024,
    `expected compact wasm (<64 KB), got ${wasmBytes.byteLength} bytes`
  );

  const dsp = await loadDspCoreWasm(wasmBytes);
  assert.equal(dsp.arenaUsedBytes(), 0);
  assert.ok(dsp.arenaCapacityBytes() > 0);

  // 1. Dual-polarization PluckedString waveguide (A2 = 110 Hz)
  const plucked = dsp.createPluckedString(48000);
  plucked.setPick(0.22);
  plucked.setPickup(0.18);
  plucked.setTone(0.7);
  plucked.pluck(110, 0.9);
  const pluckedAudio = plucked.process(4096);
  const pluckedRms = rms(pluckedAudio);
  assert.ok(pluckedRms > 0.01, `expected audible plucked string, got rms=${pluckedRms}`);
  plucked.destroy();

  // 2. Helmholtz stick-slip BowedString (A3 = 220 Hz)
  const bowed = dsp.createBowedString(48000);
  bowed.setBow(0.45, 0.6, 0.14);
  bowed.setVibrato(5.5, 18, 0.05);
  bowed.noteOn(220, 0.85);
  const bowedAudio = bowed.process(8192);
  const bowedRms = rms(bowedAudio);
  assert.ok(bowedRms > 0.005, `expected audible bowed string, got rms=${bowedRms}`);
  bowed.destroy();

  // 3. Partitioned Convolver (exact unit impulse + delayed echo IR)
  const ir = new Float32Array(128);
  ir[0] = 0.75;
  ir[32] = 0.25;
  const conv = dsp.createConvolver(ir, 48000);
  const impulse = new Float32Array(256);
  impulse[0] = 1.0;
  const wet = conv.process(impulse);
  assert.ok(Math.abs(wet[0] - 0.75) < 1e-4, `expected wet[0]≈0.75, got ${wet[0]}`);
  assert.ok(Math.abs(wet[32] - 0.25) < 1e-4, `expected wet[32]≈0.25, got ${wet[32]}`);
  conv.destroy();

  // Every byte must be coalesced and reclaimed
  assert.equal(dsp.arenaUsedBytes(), 0, "arena must reclaim 100% of allocated bytes");
  assert.equal(
    dsp.arenaFreeBytes(),
    dsp.arenaCapacityBytes(),
    "arena free bytes must match full capacity after destroy"
  );
  assert.ok(dsp.arenaAllocCount() > 0, "cumulative arena allocation counter should record allocations");
});
