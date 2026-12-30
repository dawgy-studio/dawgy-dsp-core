export interface PluckedStringInstance {
  pluck(frequencyHz: number, velocity?: number): void;
  noteOff(): void;
  setPickup(beta: number): void;
  setPick(beta: number): void;
  setPalmMute(amount: number): void;
  setTone(amount: number): void;
  setBend(semitones: number): void;
  setFretBuzz(amount: number): void;
  setStiffness(amount: number): void;
  slideTo(frequencyHz: number, seconds: number): void;
  process(frames: number, out?: Float32Array): Float32Array;
  reset(): void;
  destroy(): void;
}

export interface BowedStringInstance {
  noteOn(frequencyHz: number, velocity?: number): void;
  noteOff(): void;
  setBow(velocity: number, force: number, beta: number): void;
  setVibrato(rateHz: number, depthCents: number, onsetSeconds?: number): void;
  pizzicato(velocity?: number): void;
  glideTo(frequencyHz: number, seconds: number): void;
  process(frames: number, out?: Float32Array): Float32Array;
  reset(): void;
  destroy(): void;
}

export interface ConvolverInstance {
  process(input: Float32Array, out?: Float32Array): Float32Array;
  reset(): void;
  destroy(): void;
}

export interface DspCoreWasmModule {
  readonly exports: WebAssembly.Exports;
  arenaUsedBytes(): number;
  arenaFreeBytes(): number;
  arenaCapacityBytes(): number;
  arenaAllocCount(): number;
  createPluckedString(sampleRate?: number, maxBlockSize?: number): PluckedStringInstance;
  createBowedString(sampleRate?: number, maxBlockSize?: number): BowedStringInstance;
  createConvolver(irSamples: Float32Array | number[], sampleRate?: number, maxBlockSize?: number): ConvolverInstance;
}

export function loadDspCoreWasm(
  wasmSource: BufferSource | WebAssembly.Module
): Promise<DspCoreWasmModule>;
