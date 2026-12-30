/**
 * Zero-dependency WebAssembly runtime wrapper for `dawgy_dsp_core.wasm`.
 * Works identically in browser AudioWorklet, browser main thread, and Node.js.
 */

/**
 * Instantiate `dawgy_dsp_core.wasm` from raw bytes or a WebAssembly.Module.
 * @param {BufferSource | WebAssembly.Module} wasmSource
 */
export async function loadDspCoreWasm(wasmSource) {
  const result =
    wasmSource instanceof WebAssembly.Module
      ? { instance: await WebAssembly.instantiate(wasmSource, {}) }
      : await WebAssembly.instantiate(wasmSource, {});

  const exports = result.instance.exports;

  function createPluckedString(sampleRate = 48000, maxBlockSize = 512) {
    const handle = exports.plucked_create(sampleRate);
    if (!handle) throw new Error("plucked_create failed (arena exhausted)");
    const blockCap = Math.max(128, maxBlockSize | 0);
    const outPtr = exports.dsp_alloc(blockCap * 4, 16);
    if (!outPtr) {
      exports.plucked_destroy(handle);
      throw new Error("dsp_alloc failed for plucked output buffer");
    }
    let destroyed = false;
    const ensureOpen = () => {
      if (destroyed) throw new Error("PluckedString handle has been destroyed");
    };

    return {
      pluck: (hz, velocity = 0.85) => {
        ensureOpen();
        exports.plucked_pluck(handle, hz, velocity);
      },
      noteOff: () => {
        ensureOpen();
        exports.plucked_note_off(handle);
      },
      setPickup: (beta) => {
        ensureOpen();
        exports.plucked_set_pickup(handle, beta);
      },
      setPick: (beta) => {
        ensureOpen();
        exports.plucked_set_pick(handle, beta);
      },
      setPalmMute: (amount) => {
        ensureOpen();
        exports.plucked_set_palm_mute(handle, amount);
      },
      setTone: (amount) => {
        ensureOpen();
        exports.plucked_set_tone(handle, amount);
      },
      setBend: (semitones) => {
        ensureOpen();
        exports.plucked_set_bend(handle, semitones);
      },
      setFretBuzz: (amount) => {
        ensureOpen();
        exports.plucked_set_fret_buzz(handle, amount);
      },
      setStiffness: (amount) => {
        ensureOpen();
        exports.plucked_set_stiffness(handle, amount);
      },
      slideTo: (hz, seconds) => {
        ensureOpen();
        exports.plucked_slide_to(handle, hz, seconds);
      },
      process: (frames, out = new Float32Array(frames)) => {
        ensureOpen();
        let offset = 0;
        while (offset < frames) {
          const n = Math.min(blockCap, frames - offset);
          exports.plucked_process(handle, outPtr, n);
          out.set(new Float32Array(exports.memory.buffer, outPtr, n), offset);
          offset += n;
        }
        return out;
      },
      reset: () => {
        ensureOpen();
        exports.plucked_reset(handle);
      },
      destroy: () => {
        if (destroyed) return;
        destroyed = true;
        exports.dsp_free(outPtr);
        exports.plucked_destroy(handle);
      },
    };
  }

  function createBowedString(sampleRate = 48000, maxBlockSize = 512) {
    const handle = exports.bowed_create(sampleRate);
    if (!handle) throw new Error("bowed_create failed (arena exhausted)");
    const blockCap = Math.max(128, maxBlockSize | 0);
    const outPtr = exports.dsp_alloc(blockCap * 4, 16);
    if (!outPtr) {
      exports.bowed_destroy(handle);
      throw new Error("dsp_alloc failed for bowed output buffer");
    }
    let destroyed = false;
    const ensureOpen = () => {
      if (destroyed) throw new Error("BowedString handle has been destroyed");
    };

    return {
      noteOn: (hz, velocity = 0.8) => {
        ensureOpen();
        exports.bowed_note_on(handle, hz, velocity);
      },
      noteOff: () => {
        ensureOpen();
        exports.bowed_note_off(handle);
      },
      setBow: (velocity, force, beta) => {
        ensureOpen();
        exports.bowed_set_bow(handle, velocity, force, beta);
      },
      setVibrato: (rateHz, depthCents, onsetSeconds = 0.25) => {
        ensureOpen();
        exports.bowed_set_vibrato(handle, rateHz, depthCents, onsetSeconds);
      },
      pizzicato: (velocity = 0.8) => {
        ensureOpen();
        exports.bowed_pizzicato(handle, velocity);
      },
      glideTo: (hz, seconds) => {
        ensureOpen();
        exports.bowed_glide_to(handle, hz, seconds);
      },
      process: (frames, out = new Float32Array(frames)) => {
        ensureOpen();
        let offset = 0;
        while (offset < frames) {
          const n = Math.min(blockCap, frames - offset);
          exports.bowed_process(handle, outPtr, n);
          out.set(new Float32Array(exports.memory.buffer, outPtr, n), offset);
          offset += n;
        }
        return out;
      },
      reset: () => {
        ensureOpen();
        exports.bowed_reset(handle);
      },
      destroy: () => {
        if (destroyed) return;
        destroyed = true;
        exports.dsp_free(outPtr);
        exports.bowed_destroy(handle);
      },
    };
  }

  function createConvolver(irSamples, sampleRate = 48000, maxBlockSize = 512) {
    const ir = irSamples instanceof Float32Array ? irSamples : Float32Array.from(irSamples);
    const irPtr = exports.dsp_alloc(ir.byteLength, 16);
    if (!irPtr) throw new Error("dsp_alloc failed for impulse response");
    let handle = 0;
    try {
      new Float32Array(exports.memory.buffer, irPtr, ir.length).set(ir);
      handle = exports.convolver_create(irPtr, ir.length, sampleRate);
    } finally {
      exports.dsp_free(irPtr);
    }
    if (!handle) throw new Error("convolver_create failed");

    const blockCap = Math.max(128, maxBlockSize | 0);
    const inPtr = exports.dsp_alloc(blockCap * 4, 16);
    const outPtr = exports.dsp_alloc(blockCap * 4, 16);
    if (!inPtr || !outPtr) {
      if (outPtr) exports.dsp_free(outPtr);
      if (inPtr) exports.dsp_free(inPtr);
      exports.convolver_destroy(handle);
      throw new Error("dsp_alloc failed for convolver IO buffers");
    }

    let destroyed = false;
    const ensureOpen = () => {
      if (destroyed) throw new Error("Convolver handle has been destroyed");
    };

    return {
      process: (input, out = new Float32Array(input.length)) => {
        ensureOpen();
        let offset = 0;
        while (offset < input.length) {
          const n = Math.min(blockCap, input.length - offset);
          new Float32Array(exports.memory.buffer, inPtr, n).set(
            input.subarray(offset, offset + n)
          );
          exports.convolver_process(handle, inPtr, outPtr, n);
          out.set(new Float32Array(exports.memory.buffer, outPtr, n), offset);
          offset += n;
        }
        return out;
      },
      reset: () => {
        ensureOpen();
        exports.convolver_reset(handle);
      },
      destroy: () => {
        if (destroyed) return;
        destroyed = true;
        exports.dsp_free(outPtr);
        exports.dsp_free(inPtr);
        exports.convolver_destroy(handle);
      },
    };
  }

  return {
    exports,
    arenaUsedBytes: () => exports.dsp_arena_used_bytes(),
    arenaFreeBytes: () => exports.dsp_arena_free_bytes(),
    arenaCapacityBytes: () => exports.dsp_arena_capacity_bytes(),
    arenaAllocCount: () => exports.dsp_arena_alloc_count(),
    createPluckedString,
    createBowedString,
    createConvolver,
  };
}
