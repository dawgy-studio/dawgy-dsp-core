//! Dual-polarization plucked / fretted string digital waveguide.
//!
//! Two slightly detuned-loss Karplus-Strong style loops (horizontal/vertical
//! polarizations) give a natural two-stage sustain. Pick position comb, pickup
//! position comb + inductive resonance, palm mute, stiffness allpass dispersion,
//! fret buzz nonlinearity, legato pitch changes without re-plucking and smooth
//! fractional-delay glides are all zero-allocation per sample.

use crate::{
    abs_f32, clamp_f32, exp_approx, next_noise, pow2_approx, read_lagrange, sanitize, sin_approx,
    tanh_approx, PI, TWO_PI,
};

pub(crate) const MAX_DELAY: usize = 4096;
const MASK: usize = MAX_DELAY - 1;
const SEED: u32 = 0x1a2b_3c4d;

pub struct PluckedString {
    sample_rate: f32,
    note_frequency: f32,
    freq_current: f32,
    freq_target: f32,
    glide_time_sec: f32,
    bend_target: f32,
    bend_current: f32,
    bend_glide_sec: f32,

    active: bool,
    base_sustain_sec: f32,
    base_damping: f32,
    brightness: f32,
    pick_beta: f32,
    pickup_beta: f32,
    tone: f32,
    stiffness: f32,
    fret_buzz: f32,
    harmonic_node: f32,
    palm_target: f32,
    palm_current: f32,

    wp: usize,
    buf_h: [f32; MAX_DELAY],
    buf_v: [f32; MAX_DELAY],
    prev_delayed_h: f32,
    prev_delayed_v: f32,
    ap_x1_h: f32,
    ap_y1_h: f32,
    ap_x1_v: f32,
    ap_y1_v: f32,

    pickup_buf: [f32; MAX_DELAY],
    pickup_pos: usize,
    tone_lp: f32,
    svf_low: f32,
    svf_band: f32,
    dc_x1: f32,
    dc_y1: f32,

    rng: u32,
    output_gain: f32,
}

impl PluckedString {
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 4000.0 {
            sample_rate
        } else {
            48000.0
        };
        let mut voice = Self {
            sample_rate: sr,
            note_frequency: 110.0,
            freq_current: 110.0,
            freq_target: 110.0,
            glide_time_sec: 0.0,
            bend_target: 0.0,
            bend_current: 0.0,
            bend_glide_sec: 0.035,
            active: false,
            base_sustain_sec: 4.0,
            base_damping: 0.10,
            brightness: 0.55,
            pick_beta: 0.18,
            pickup_beta: 0.15,
            tone: 0.78,
            stiffness: 0.12,
            fret_buzz: 0.0,
            harmonic_node: 0.0,
            palm_target: 0.0,
            palm_current: 0.0,
            wp: 0,
            buf_h: [0.0; MAX_DELAY],
            buf_v: [0.0; MAX_DELAY],
            prev_delayed_h: 0.0,
            prev_delayed_v: 0.0,
            ap_x1_h: 0.0,
            ap_y1_h: 0.0,
            ap_x1_v: 0.0,
            ap_y1_v: 0.0,
            pickup_buf: [0.0; MAX_DELAY],
            pickup_pos: 0,
            tone_lp: 0.0,
            svf_low: 0.0,
            svf_band: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            rng: SEED,
            output_gain: 0.90,
        };
        voice.clear_string();
        voice
    }

    fn clear_string(&mut self) {
        self.buf_h = [0.0; MAX_DELAY];
        self.buf_v = [0.0; MAX_DELAY];
        self.wp = 0;
        self.prev_delayed_h = 0.0;
        self.prev_delayed_v = 0.0;
        self.ap_x1_h = 0.0;
        self.ap_y1_h = 0.0;
        self.ap_x1_v = 0.0;
        self.ap_y1_v = 0.0;
        self.pickup_buf = [0.0; MAX_DELAY];
        self.pickup_pos = 0;
        self.tone_lp = 0.0;
        self.svf_low = 0.0;
        self.svf_band = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.rng = SEED;
    }

    pub fn reset(&mut self) {
        self.clear_string();
        self.active = false;
    }

    pub fn note_off(&mut self) {
        self.active = false;
    }

    pub fn set_frequency(&mut self, frequency_hz: f32) {
        let freq = clamp_f32(frequency_hz, 18.0, self.sample_rate * 0.42);
        self.note_frequency = freq;
        self.freq_target = freq;
        self.freq_current = freq;
        self.glide_time_sec = 0.0;
    }

    pub fn slide_to(&mut self, frequency_hz: f32, seconds: f32) {
        self.freq_target = clamp_f32(frequency_hz, 18.0, self.sample_rate * 0.42);
        self.glide_time_sec = clamp_f32(seconds, 0.0, 2.0);
        if seconds <= 0.0 {
            self.freq_current = self.freq_target;
        }
    }

    /// Hammer-on / pull-off: change pitch without resetting string energy.
    pub fn legato_to(&mut self, frequency_hz: f32, seconds: f32) {
        self.freq_target = clamp_f32(frequency_hz, 18.0, self.sample_rate * 0.42);
        self.glide_time_sec = clamp_f32(seconds, 0.001, 0.2).max(0.001);
    }

    pub fn set_bend(&mut self, semitones: f32) {
        self.bend_target = clamp_f32(semitones, -24.0, 24.0);
    }

    pub fn set_pick_beta(&mut self, beta: f32) {
        self.pick_beta = clamp_f32(beta, 0.0, 0.5);
    }

    pub fn set_pickup_beta(&mut self, beta: f32) {
        self.pickup_beta = clamp_f32(beta, 0.05, 0.45);
    }

    pub fn set_palm_mute(&mut self, amount: f32) {
        self.palm_target = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_tone(&mut self, amount: f32) {
        self.tone = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_fret_buzz(&mut self, amount: f32) {
        self.fret_buzz = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_harmonic_node(&mut self, node: f32) {
        self.harmonic_node = clamp_f32(node, 0.0, 0.95);
    }

    pub fn set_stiffness(&mut self, amount: f32) {
        self.stiffness = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_instrument_preset(&mut self, preset: u32) {
        // 0 = electric guitar DI, 1 = acoustic/steel, 2 = nylon, 3 = electric bass
        match preset {
            1 => {
                self.base_sustain_sec = 2.8;
                self.base_damping = 0.08;
                self.brightness = 0.50;
                self.pick_beta = 0.17;
                self.pickup_beta = 0.16;
                self.stiffness = 0.16;
            }
            2 => {
                self.base_sustain_sec = 2.2;
                self.base_damping = 0.10;
                self.brightness = 0.34;
                self.pick_beta = 0.18;
                self.pickup_beta = 0.29;
                self.stiffness = 0.10;
            }
            3 => {
                self.base_sustain_sec = 5.0;
                self.base_damping = 0.07;
                self.brightness = 0.42;
                self.pick_beta = 0.14;
                self.pickup_beta = 0.19;
                self.stiffness = 0.08;
            }
            _ => {
                self.base_sustain_sec = 4.0;
                self.base_damping = 0.10;
                self.brightness = 0.55;
                self.pick_beta = 0.18;
                self.pickup_beta = 0.15;
                self.stiffness = 0.12;
            }
        }
    }

    #[inline]
    fn smooth(&self, seconds: f32) -> f32 {
        1.0 - exp_approx(-1.0 / (seconds.max(1.0e-4) * self.sample_rate))
    }

    fn effective_delays(&self, freq: f32, palm: f32) -> (f32, f32, f32, f32, f32) {
        let sr = self.sample_rate;
        let damp_h = clamp_f32(self.base_damping + 0.32 * palm + 0.05 * self.harmonic_node, 0.02, 0.75);
        let damp_v = clamp_f32(damp_h + 0.035, 0.02, 0.80);
        let stiff_active = self.stiffness > 0.0001;
        let ap_a = clamp_f32(self.stiffness * 0.5, 0.0, 0.48);
        let ap_delay = if stiff_active {
            (1.0 - ap_a) / (1.0 + ap_a)
        } else {
            0.0
        };
        let d_h = clamp_f32(
            sr / freq - damp_h - ap_delay,
            6.0,
            (MAX_DELAY - 16) as f32,
        );
        let d_v = clamp_f32(
            sr / freq - damp_v - ap_delay,
            6.0,
            (MAX_DELAY - 16) as f32,
        );
        (d_h, d_v, damp_h, damp_v, ap_a)
    }

    /// Generates the pluck excitation and pre-fills both waveguide loops.
    pub fn pluck(&mut self, frequency_hz: f32, velocity: f32) {
        self.clear_string();
        let freq = clamp_f32(frequency_hz, 18.0, self.sample_rate * 0.42);
        self.note_frequency = freq;
        self.freq_target = freq;
        self.freq_current = freq;
        self.glide_time_sec = 0.0;
        self.bend_target = 0.0;
        self.bend_current = 0.0;
        self.active = true;
        self.palm_current = self.palm_target;
        let vel = clamp_f32(velocity, 0.0, 2.0);

        let (d_h, d_v, _damp_h, _damp_v, _ap_a) =
            self.effective_delays(freq, self.palm_current);
        let max_d = if d_h > d_v { d_h } else { d_v };
        let mut max_d_i = max_d as usize;
        if (max_d_i as f32) < max_d {
            max_d_i += 1;
        }
        let fill_len = (max_d_i + 10).min(MAX_DELAY - 4).max(32);
        let d_base = self.sample_rate / freq;
        let pick_delay = (((self.pick_beta * d_base) as i32).max(1)) as usize;

        let mut noise = [0.0_f32; MAX_DELAY];
        let sr = self.sample_rate;
        let cutoff_h = ((1500.0 + 6500.0 * self.brightness) * (sr / 48000.0)).min(sr * 0.42);
        let alpha_h = 1.0 - exp_approx(-TWO_PI * cutoff_h / sr);

        // Horizontal polarization excitation.
        self.rng = SEED;
        let mut lp = 0.0_f32;
        let mut peak = 1.0e-9_f32;
        for j in 0..fill_len {
            let white = next_noise(&mut self.rng);
            lp += alpha_h * (white - lp);
            let delayed = if j >= pick_delay {
                noise[j - pick_delay]
            } else {
                0.0
            };
            let v = lp - 0.85 * delayed;
            noise[j] = lp;
            self.buf_h[j] = v;
            let a = abs_f32(v);
            if a > peak {
                peak = a;
            }
        }
        let scale_h = 0.58 * vel / peak;
        for v in self.buf_h.iter_mut().take(fill_len) {
            *v *= scale_h;
        }

        // Vertical polarization excitation: slightly darker and lower energy
        // so it decays a little faster (two-stage sustain).
        let alpha_v = alpha_h * 0.62;
        self.rng = SEED ^ 0x9e37_79b9;
        lp = 0.0;
        peak = 1.0e-9;
        for j in 0..fill_len {
            let white = next_noise(&mut self.rng);
            lp += alpha_v * (white - lp);
            noise[j] = lp;
            let delayed = if j >= pick_delay {
                noise[j - pick_delay]
            } else {
                0.0
            };
            let v = lp - 0.80 * delayed;
            self.buf_v[j] = v;
            let a = abs_f32(v);
            if a > peak {
                peak = a;
            }
        }
        let scale_v = 0.44 * vel / peak;
        for v in self.buf_v.iter_mut().take(fill_len) {
            *v *= scale_v;
        }
        self.wp = fill_len;
    }

    pub fn process_sample(&mut self) -> f32 {
        let sr = self.sample_rate;
        self.palm_current += (self.palm_target - self.palm_current) * self.smooth(0.010);
        let palm = clamp_f32(self.palm_current, 0.0, 1.0);

        self.bend_current += (self.bend_target - self.bend_current) * self.smooth(self.bend_glide_sec);
        let desired = self.freq_target * pow2_approx(self.bend_current / 12.0);
        if self.glide_time_sec > 0.0 {
            let c = 1.0 - exp_approx(-5.0 / (self.glide_time_sec * sr));
            self.freq_current += (desired - self.freq_current) * c;
        } else {
            self.freq_current = desired;
        }
        let freq = clamp_f32(self.freq_current, 16.0, sr * 0.42);
        let d_base = sr / freq;

        let (d_h, d_v, damp_h, damp_v, ap_a) = self.effective_delays(freq, palm);
        let stiff_active = ap_a > 0.0;

        let t60_h = clamp_f32(self.base_sustain_sec * (1.0 - 0.92 * palm), 0.05, 20.0);
        let t60_v = clamp_f32(t60_h * 0.65, 0.04, 20.0);
        let mut gain_h = exp_approx(-6.907_755 / (t60_h * freq));
        let mut gain_v = exp_approx(-6.907_755 / (t60_v * freq));
        gain_h = clamp_f32(gain_h, 0.05, 0.99995);
        gain_v = clamp_f32(gain_v, 0.05, 0.99995);
        if !self.active {
            gain_h *= 0.992;
            gain_v *= 0.992;
        }

        let wp = self.wp;
        let delayed_h = read_lagrange(&self.buf_h, wp as f32 - d_h);
        let delayed_v = read_lagrange(&self.buf_v, wp as f32 - d_v);

        let lp_h = (1.0 - damp_h) * delayed_h + damp_h * self.prev_delayed_h;
        let lp_v = (1.0 - damp_v) * delayed_v + damp_v * self.prev_delayed_v;
        self.prev_delayed_h = delayed_h;
        self.prev_delayed_v = delayed_v;

        let (ap_h, ap_v) = if stiff_active {
            let ap_h = ap_a * lp_h + self.ap_x1_h - ap_a * self.ap_y1_h;
            self.ap_x1_h = lp_h;
            self.ap_y1_h = ap_h;
            let ap_v = ap_a * lp_v + self.ap_x1_v - ap_a * self.ap_y1_v;
            self.ap_x1_v = lp_v;
            self.ap_y1_v = ap_v;
            (ap_h, ap_v)
        } else {
            (lp_h, lp_v)
        };

        let fb_h = self.apply_buzz(gain_h * ap_h);
        let fb_v = self.apply_buzz(gain_v * ap_v);
        self.buf_h[wp & MASK] = soft_limit(fb_h, 4.0);
        self.buf_v[wp & MASK] = soft_limit(fb_v, 4.0);
        self.wp = (wp + 1) & MASK;

        let mut raw = 0.62 * delayed_h + 0.38 * delayed_v;

        // Harmonic touch/nodal filtering: a comb at the node point suppresses
        // modes with non-zero motion at the touch point.
        if self.harmonic_node > 0.0001 {
            let node_delay = clamp_f32(self.harmonic_node * d_base, 1.0, (MAX_DELAY - 8) as f32);
            let node_tap = read_lagrange(&self.pickup_buf, self.pickup_pos as f32 - node_delay);
            raw -= self.harmonic_node * 0.85 * node_tap;
        }

        // Magnetic pickup spatial comb from the pickup history.
        let pickup_delay = clamp_f32(self.pickup_beta * d_base, 0.0, (MAX_DELAY - 8) as f32);
        let pickup_tap = if pickup_delay > 0.5 {
            read_lagrange(&self.pickup_buf, self.pickup_pos as f32 - pickup_delay)
        } else {
            0.0
        };
        self.pickup_buf[self.pickup_pos & MASK] = sanitize(raw);
        self.pickup_pos = (self.pickup_pos + 1) & MASK;

        let combed = raw - 0.62 * pickup_tap;

        let bright_n = clamp_f32((self.pickup_beta - 0.12) / 0.26, 0.0, 1.0);
        let mut fc = 8500.0
            * exp_approx(bright_n * -1.7147984)
            * (0.35 + 0.65 * self.tone);
        fc *= 1.0 - 0.60 * palm;
        let fc = clamp_f32(fc * (sr / 48000.0), 250.0, sr * 0.45);
        let alpha = 1.0 - exp_approx(-TWO_PI * fc / sr);
        self.tone_lp += alpha * (combed - self.tone_lp);

        // Chamberlin SVF band-pass as magnetic pickup inductive resonance.
        let peak_fc = 4200.0
            * exp_approx(bright_n * -0.8675006)
            * (0.55 + 0.45 * self.tone);
        let fcoef = clamp_f32(2.0 * sin_approx(PI * peak_fc / sr), 0.02, 1.25);
        let svf_damp = 0.85;
        let svf_in = self.tone_lp;
        self.svf_low += fcoef * self.svf_band;
        let high = svf_in - self.svf_low - svf_damp * self.svf_band;
        self.svf_band += fcoef * high;
        let resonance = self.svf_band * 0.30 * (0.5 + 0.5 * self.tone);

        let y = self.tone_lp + resonance;
        let hp = y - self.dc_x1 + 0.996 * self.dc_y1;
        self.dc_x1 = y;
        self.dc_y1 = sanitize(hp);

        let out = self.dc_y1 * self.output_gain;
        sanitize(clamp_f32(out, -1.5, 1.5))
    }

    #[inline]
    fn apply_buzz(&self, x: f32) -> f32 {
        if self.fret_buzz <= 0.0001 || !x.is_finite() {
            return sanitize(x);
        }
        let drive = 1.0 + self.fret_buzz * 2.2;
        let clamped = soft_limit(x * drive, 1.8) / drive;
        let asym = self.fret_buzz * 0.10 * x * abs_f32(x);
        sanitize(clamped + asym)
    }
}

#[inline]
fn soft_limit(x: f32, cap: f32) -> f32 {
    let x = sanitize(x);
    if x > 8.0 * cap {
        cap
    } else if x < -8.0 * cap {
        -cap
    } else {
        cap * tanh_approx(x / cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(voice: &mut PluckedString, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames);
        for _ in 0..frames {
            out.push(voice.process_sample());
        }
        out
    }

    fn rms(slice: &[f32]) -> f32 {
        let mut sum = 0.0_f64;
        for &v in slice {
            sum += (v as f64) * (v as f64);
        }
        (sum / slice.len().max(1) as f64).sqrt() as f32
    }

    fn autocorr_pitch(signal: &[f32], sample_rate: f32, min_hz: f32, max_hz: f32) -> f32 {
        let min_lag = (sample_rate / max_hz).floor().max(2.0) as usize;
        let max_lag = (sample_rate / min_hz).ceil() as usize;
        let n = signal.len();
        let mut best_lag = min_lag;
        let mut best = -1.0_f64;
        for lag in min_lag..=max_lag.min(n - 2) {
            let mut sum = 0.0_f64;
            let mut e1 = 0.0_f64;
            let mut e2 = 0.0_f64;
            let count = n - lag;
            for i in 0..count {
                let a = signal[i] as f64;
                let b = signal[i + lag] as f64;
                sum += a * b;
                e1 += a * a;
                e2 += b * b;
            }
            let score = if e1 > 0.0 && e2 > 0.0 {
                sum / (e1.sqrt() * e2.sqrt())
            } else {
                0.0
            };
            if score > best {
                best = score;
                best_lag = lag;
            }
        }
        sample_rate / best_lag as f32
    }

    fn brightness(signal: &[f32]) -> f32 {
        let mut diff = 0.0_f64;
        let mut energy = 0.0_f64;
        for i in 1..signal.len() {
            let d = (signal[i] - signal[i - 1]) as f64;
            diff += d * d;
            energy += (signal[i] as f64) * (signal[i] as f64);
        }
        (diff / energy.max(1.0e-12)) as f32
    }

    #[test]
    fn pluck_tracks_pitch_and_sustains() {
        for &sr in &[44100.0_f32, 48000.0, 96000.0] {
            let mut voice = PluckedString::new(sr);
            voice.pluck(220.0, 1.0);
            let out = render(&mut voice, (sr * 1.0) as usize);
            assert!(out.iter().all(|v| v.is_finite()));
            let early = &out[(sr * 0.10) as usize..(sr * 0.30) as usize];
            let estimated = autocorr_pitch(early, sr, 150.0, 300.0);
            let cents = 1200.0 * (estimated / 220.0).log2();
            assert!(
                cents.abs() < 40.0,
                "sr={sr} estimated={estimated} cents={cents}"
            );
            let tail = &out[(sr * 0.6) as usize..];
            assert!(rms(tail) > 0.003, "sustain too low at sr={sr}");
        }
    }

    #[test]
    fn palm_mute_decays_faster_and_darker() {
        let sr = 48000.0;
        let mut open = PluckedString::new(sr);
        open.pluck(110.0, 1.0);
        let out_open = render(&mut open, 48000);

        let mut muted = PluckedString::new(sr);
        muted.set_palm_mute(1.0);
        muted.pluck(110.0, 1.0);
        let out_muted = render(&mut muted, 48000);

        let open_tail = rms(&out_open[24000..36000]);
        let muted_tail = rms(&out_muted[24000..36000]);
        assert!(
            muted_tail < open_tail * 0.35,
            "palm mute tail {muted_tail} vs open {open_tail}"
        );
        let b_open = brightness(&out_open[2400..12000]);
        let b_muted = brightness(&out_muted[2400..12000]);
        assert!(
            b_muted < b_open * 0.8,
            "palm mute brightness {b_muted} vs open {b_open}"
        );
    }

    #[test]
    fn bridge_pickup_is_brighter_than_neck() {
        let sr = 48000.0;
        let mut bridge = PluckedString::new(sr);
        bridge.set_pickup_beta(0.15);
        bridge.pluck(196.0, 1.0);
        let out_bridge = render(&mut bridge, 24000);

        let mut neck = PluckedString::new(sr);
        neck.set_pickup_beta(0.38);
        neck.pluck(196.0, 1.0);
        let out_neck = render(&mut neck, 24000);

        let bb = brightness(&out_bridge[2000..16000]);
        let bn = brightness(&out_neck[2000..16000]);
        assert!(
            bb > bn * 1.15,
            "bridge pickup {bb} should exceed neck {bn}"
        );
    }

    #[test]
    fn legato_and_slide_are_smooth_and_energy_preserving() {
        let sr = 48000.0;
        let mut voice = PluckedString::new(sr);
        voice.pluck(220.0, 1.0);
        let _warmup = render(&mut voice, 4800);
        let before = render(&mut voice, 2400);
        voice.legato_to(330.0, 0.006);
        let after = render(&mut voice, 4800);
        assert!(after.iter().all(|v| v.is_finite()));
        let pre_rms = rms(&before);
        let post_rms = rms(&after[1200..]);
        assert!(
            post_rms > pre_rms * 0.35,
            "legato lost energy: {pre_rms} -> {post_rms}"
        );
        let pitch = autocorr_pitch(&after[1600..], sr, 240.0, 420.0);
        let cents = 1200.0 * (pitch / 330.0).log2();
        assert!(cents.abs() < 50.0, "legato pitch {pitch} cents {cents}");

        voice.slide_to(440.0, 0.12);
        let slid = render(&mut voice, 9600);
        assert!(slid.iter().all(|v| v.is_finite()));
        let end_pitch = autocorr_pitch(&slid[7000..], sr, 330.0, 540.0);
        let end_cents = 1200.0 * (end_pitch / 440.0).log2();
        assert!(end_cents.abs() < 60.0, "slide end pitch {end_pitch}");
    }
}
