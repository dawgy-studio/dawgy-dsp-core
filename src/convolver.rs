//! Uniformly partitioned, zero-latency overlap-add FIR convolver.
//!
//! The first partition (64 taps) is evaluated directly against the sample
//! history (zero latency, arbitrary host block sizes). The remaining IR
//! partitions are convolved in the frequency domain with a 128-point radix-2
//! FFT and overlap-added, with all buffers preallocated at creation time.

use crate::{cos_approx, ptr, sanitize, sin_approx, TWO_PI};

pub(crate) const PARTITION: usize = 64;
pub(crate) const FFT_LEN: usize = 128;
const TWIDDLE_LEN: usize = FFT_LEN / 2;
const MASK_B: usize = PARTITION - 1;

pub struct Convolver {
    sample_rate: f32,
    ir_len: usize,
    partitions: usize,
    h_re: *mut f32,
    h_im: *mut f32,
    hist_re: *mut f32,
    hist_im: *mut f32,
    tw_re: [f32; TWIDDLE_LEN],
    tw_im: [f32; TWIDDLE_LEN],
    h_prefix: [f32; PARTITION],
    input_block: [f32; PARTITION],
    x_ring: [f32; PARTITION],
    overlap: [f32; PARTITION],
    block_contrib: [f32; PARTITION],
    scratch_re: [f32; FFT_LEN],
    scratch_im: [f32; FFT_LEN],
    block_index: usize,
    block_pos: usize,
    hist_pos: usize,
}

impl Convolver {
    pub unsafe fn create_in_arena(ir: &[f32], sample_rate: f32) -> *mut Convolver {
        if ir.is_empty() {
            return ptr::null_mut();
        }
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48000.0
        };
        let partitions = (ir.len() + PARTITION - 1) / PARTITION;
        let raw = crate::arena_alloc(core::mem::size_of::<Convolver>(), 16);
        if raw.is_null() {
            return ptr::null_mut();
        }
        let spec_floats = partitions * FFT_LEN;
        let spec_bytes = spec_floats * 4;
        let h_re = crate::arena_alloc(spec_bytes, 16) as *mut f32;
        if h_re.is_null() {
            crate::arena_free(raw);
            return ptr::null_mut();
        }
        let h_im = crate::arena_alloc(spec_bytes, 16) as *mut f32;
        if h_im.is_null() {
            crate::arena_free(h_re as *mut u8);
            crate::arena_free(raw);
            return ptr::null_mut();
        }
        let hist_re = crate::arena_alloc(spec_bytes, 16) as *mut f32;
        if hist_re.is_null() {
            crate::arena_free(h_im as *mut u8);
            crate::arena_free(h_re as *mut u8);
            crate::arena_free(raw);
            return ptr::null_mut();
        }
        let hist_im = crate::arena_alloc(spec_bytes, 16) as *mut f32;
        if hist_im.is_null() {
            crate::arena_free(hist_re as *mut u8);
            crate::arena_free(h_im as *mut u8);
            crate::arena_free(h_re as *mut u8);
            crate::arena_free(raw);
            return ptr::null_mut();
        }
        let mut conv = Convolver {
            sample_rate: sr,
            ir_len: ir.len(),
            partitions,
            h_re,
            h_im,
            hist_re,
            hist_im,
            tw_re: [0.0; TWIDDLE_LEN],
            tw_im: [0.0; TWIDDLE_LEN],
            h_prefix: [0.0; PARTITION],
            input_block: [0.0; PARTITION],
            x_ring: [0.0; PARTITION],
            overlap: [0.0; PARTITION],
            block_contrib: [0.0; PARTITION],
            scratch_re: [0.0; FFT_LEN],
            scratch_im: [0.0; FFT_LEN],
            block_index: 0,
            block_pos: 0,
            hist_pos: 0,
        };
        for k in 0..TWIDDLE_LEN {
            let ang = TWO_PI * (k as f32) / (FFT_LEN as f32);
            conv.tw_re[k] = cos_approx(ang);
            conv.tw_im[k] = sin_approx(ang);
        }
        for i in 0..PARTITION {
            conv.h_prefix[i] = if i < ir.len() { ir[i] } else { 0.0 };
        }
        // Transform each IR partition (zero-padded to 2 * PARTITION).
        for m in 0..partitions {
            for i in 0..FFT_LEN {
                conv.scratch_re[i] = 0.0;
                conv.scratch_im[i] = 0.0;
            }
            let base = m * PARTITION;
            let avail = ir.len().saturating_sub(base).min(PARTITION);
            for i in 0..avail {
                conv.scratch_re[i] = ir[base + i];
            }
            fft128(
                &mut conv.scratch_re,
                &mut conv.scratch_im,
                false,
                &conv.tw_re,
                &conv.tw_im,
            );
            let dst = m * FFT_LEN;
            core::ptr::copy_nonoverlapping(conv.scratch_re.as_ptr(), conv.h_re.add(dst), FFT_LEN);
            core::ptr::copy_nonoverlapping(conv.scratch_im.as_ptr(), conv.h_im.add(dst), FFT_LEN);
        }
        let out_ptr = raw as *mut Convolver;
        ptr::write(out_ptr, conv);
        out_ptr
    }

    /// Frees the convolver handle and every internal arena buffer allocated by
    /// [`Convolver::create_in_arena`].
    pub unsafe fn destroy_in_arena(handle: *mut Convolver) {
        if handle.is_null() {
            return;
        }
        let h_re = (*handle).h_re as *mut u8;
        let h_im = (*handle).h_im as *mut u8;
        let hist_re = (*handle).hist_re as *mut u8;
        let hist_im = (*handle).hist_im as *mut u8;
        ptr::drop_in_place(handle);
        crate::arena_free(h_re);
        crate::arena_free(h_im);
        crate::arena_free(hist_re);
        crate::arena_free(hist_im);
        crate::arena_free(handle as *mut u8);
    }

    pub fn reset(&mut self) {
        let spec_floats = self.partitions * FFT_LEN;
        unsafe {
            ptr::write_bytes(self.hist_re, 0, spec_floats);
            ptr::write_bytes(self.hist_im, 0, spec_floats);
        }
        self.input_block = [0.0; PARTITION];
        self.x_ring = [0.0; PARTITION];
        self.overlap = [0.0; PARTITION];
        self.block_contrib = [0.0; PARTITION];
        self.block_index = 0;
        self.block_pos = 0;
        self.hist_pos = 0;
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    #[inline]
    pub fn ir_len(&self) -> usize {
        self.ir_len
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    unsafe fn begin_block(&mut self) {
        let k = self.block_index;
        if k == 0 {
            self.block_contrib = [0.0; PARTITION];
            self.overlap = [0.0; PARTITION];
            return;
        }
        // FFT of the completed previous input block X_{k-1}.
        for i in 0..FFT_LEN {
            self.scratch_re[i] = if i < PARTITION {
                self.input_block[i]
            } else {
                0.0
            };
            self.scratch_im[i] = 0.0;
        }
        fft128(
            &mut self.scratch_re,
            &mut self.scratch_im,
            false,
            &self.tw_re,
            &self.tw_im,
        );
        let prev_block = k - 1;
        let slot = prev_block % self.partitions;
        let slot_off = slot * FFT_LEN;
        ptr::copy_nonoverlapping(self.scratch_re.as_ptr(), self.hist_re.add(slot_off), FFT_LEN);
        ptr::copy_nonoverlapping(self.scratch_im.as_ptr(), self.hist_im.add(slot_off), FFT_LEN);

        // Z_k = sum_{m=1..M-1} H_m * X_{k-m}
        for i in 0..FFT_LEN {
            self.scratch_re[i] = 0.0;
            self.scratch_im[i] = 0.0;
        }
        let m_count = self.partitions;
        for m in 1..m_count {
            if m > k {
                break;
            }
            let j = k - m;
            let x_slot = j % m_count;
            let x_off = x_slot * FFT_LEN;
            let h_off = m * FFT_LEN;
            for bin in 0..FFT_LEN {
                let xr = *self.hist_re.add(x_off + bin);
                let xi = *self.hist_im.add(x_off + bin);
                let hr = *self.h_re.add(h_off + bin);
                let hi = *self.h_im.add(h_off + bin);
                let re_acc = &mut self.scratch_re[bin];
                let im_acc = &mut self.scratch_im[bin];
                *re_acc += hr * xr - hi * xi;
                *im_acc += hr * xi + hi * xr;
            }
        }
        fft128(
            &mut self.scratch_re,
            &mut self.scratch_im,
            true,
            &self.tw_re,
            &self.tw_im,
        );
        for r in 0..PARTITION {
            let cur = self.scratch_re[r];
            let tail = self.scratch_re[PARTITION + r];
            self.block_contrib[r] = cur + self.overlap[r];
            self.overlap[r] = tail;
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        if self.block_pos == 0 {
            unsafe {
                self.begin_block();
            }
        }
        let hp = self.hist_pos;
        self.x_ring[hp] = if x.is_finite() { x } else { 0.0 };
        let mut direct = 0.0_f32;
        let mut j = 0usize;
        while j < PARTITION {
            let idx = ((hp as i32 - j as i32) & (MASK_B as i32)) as usize;
            direct += self.h_prefix[j] * self.x_ring[idx];
            j += 1;
        }
        let out = direct + self.block_contrib[self.block_pos];
        self.input_block[self.block_pos] = if x.is_finite() { x } else { 0.0 };
        self.hist_pos = (hp + 1) & MASK_B;
        self.block_pos += 1;
        if self.block_pos >= PARTITION {
            self.block_pos = 0;
            self.block_index += 1;
        }
        if out.is_finite() {
            if out > -1.0e-20 && out < 1.0e-20 {
                0.0
            } else {
                out
            }
        } else {
            sanitize(0.0)
        }
    }
}

fn fft128(
    re: &mut [f32; FFT_LEN],
    im: &mut [f32; FFT_LEN],
    inverse: bool,
    tw_re: &[f32; TWIDDLE_LEN],
    tw_im: &[f32; TWIDDLE_LEN],
) {
    let n = FFT_LEN;
    let mut j = 0usize;
    let mut i = 1usize;
    while i < n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        i += 1;
    }
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        let mut base = 0usize;
        while base < n {
            let mut k = 0usize;
            while k < half {
                let tw = k * step;
                let wr = tw_re[tw];
                let wi = sign * tw_im[tw];
                let a = base + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                k += 1;
            }
            base += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0_f32 / (n as f32);
        for idx in 0..n {
            re[idx] *= inv;
            im[idx] *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(state: &mut u32) -> f32 {
        let mut s = *state;
        if s == 0 {
            s = 0x1234_5678;
        }
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *state = s;
        ((s >> 8) as f32) * (1.0 / 8_388_608.0) - 1.0
    }

    #[test]
    fn impulse_and_noise_parity_against_direct_convolution() {
        let _guard = crate::ARENA_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::dsp_arena_reset();
        let ir_len = 777usize;
        let frames = 6000usize;
        let mut state = 0xabcd_ef01u32;
        let mut ir = vec![0.0_f32; ir_len];
        for v in ir.iter_mut() {
            *v = rng(&mut state) * 0.5;
        }
        ir[0] = 0.8;
        let mut input = vec![0.0_f32; frames];
        for v in input.iter_mut() {
            *v = rng(&mut state) * 0.3;
        }
        input[0] = 1.0;

        let mut direct = vec![0.0_f32; frames];
        for n in 0..frames {
            let mut acc = 0.0_f32;
            let max_j = ir_len.min(n + 1);
            for j in 0..max_j {
                acc += ir[j] * input[n - j];
            }
            direct[n] = acc;
        }

        let handle = unsafe { Convolver::create_in_arena(&ir, 48000.0) };
        assert!(!handle.is_null());
        let conv = unsafe { &mut *handle };
        let mut out = vec![0.0_f32; frames];
        for n in 0..frames {
            out[n] = conv.process_sample(input[n]);
        }
        let mut max_err = 0.0_f32;
        let mut err_sum = 0.0_f64;
        let mut sig_sum = 0.0_f64;
        for n in 0..frames {
            let e = (out[n] - direct[n]).abs();
            if e > max_err {
                max_err = e;
            }
            err_sum += (e as f64) * (e as f64);
            sig_sum += (direct[n] as f64) * (direct[n] as f64);
        }
        let drift_db = 10.0 * ((err_sum.max(1.0e-20)) / sig_sum.max(1.0e-20)).log10();
        assert!(drift_db < -90.0, "drift {drift_db} dB max_err={max_err}");

        // Reset must restore bit-identical processing for the same input.
        conv.reset();
        let mut out2 = vec![0.0_f32; 256];
        for n in 0..256 {
            out2[n] = conv.process_sample(input[n]);
        }
        // After reset, output restarts at sample 0 (not 6000).
        for n in 0..256 {
            assert!((out2[n] - direct[n]).abs() < 1.0e-4);
        }
        unsafe { Convolver::destroy_in_arena(handle) };
        assert_eq!(crate::dsp_arena_used_bytes(), 0);
        crate::dsp_arena_reset();
    }
}
