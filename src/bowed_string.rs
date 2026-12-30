//! McIntyre-Schumacher-Woodhouse (MSW) stick-slip bowed string waveguide.
//!
//! Two fractional-delay waveguides split the string at the bow contact point
//! (`beta` = bow-to-bridge fraction). A nonlinear Stribeck friction curve maps
//! relative bow/string velocity + bow force to outgoing travelling waves. The
//! same string supports bowed sustain, portamento/vibrato and pizzicato.

use crate::{
    abs_f32, clamp_f32, exp_approx, next_noise, pow2_approx, read_lagrange, sanitize, sin_approx,
    tanh_approx, TWO_PI,
};

pub(crate) const MAX_DELAY: usize = 4096;
const MASK: usize = MAX_DELAY - 1;
const SEED: u32 = 0x51ed_270b;

#[derive(Clone, Copy)]
pub struct BowedString {
    sample_rate: f32,
    note_frequency: f32,
    freq_current: f32,
    freq_target: f32,
    glide_time_sec: f32,
    bend_target: f32,
    bend_current: f32,

    beta_target: f32,
    beta_current: f32,
    bow_velocity_target: f32,
    bow_velocity: f32,
    bow_force_base: f32,
    bow_force_target: f32,
    bow_force: f32,
    finger_damping: f32,
    rosin: f32,

    active: bool,
    pizz_mode: bool,
    pizz_remaining: usize,
    pizz_total: usize,
    pizz_amp: f32,
    pizz_lp: f32,
    pizz_prev: f32,

    vibrato_rate_hz: f32,
    vibrato_depth_cents: f32,
    vibrato_onset_sec: f32,
    vibrato_phase: f32,
    vibrato_elapsed: f32,

    rng: u32,
    wp: usize,
    bridge_buf: [f32; MAX_DELAY],
    nut_buf: [f32; MAX_DELAY],
    bridge_lp_state: f32,
    nut_lp_state: f32,
    tone_lp_state: f32,
    dc_x1: f32,
    dc_y1: f32,
    output_gain: f32,
}

impl BowedString {
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 4000.0 {
            sample_rate
        } else {
            48000.0
        };
        let mut voice = Self {
            sample_rate: sr,
            note_frequency: 440.0,
            freq_current: 440.0,
            freq_target: 440.0,
            glide_time_sec: 0.0,
            bend_target: 0.0,
            bend_current: 0.0,
            beta_target: 0.14,
            beta_current: 0.14,
            bow_velocity_target: 0.32,
            bow_velocity: 0.32,
            bow_force_base: 0.55,
            bow_force_target: 0.55,
            bow_force: 0.55,
            finger_damping: 0.30,
            rosin: 0.25,
            active: true,
            pizz_mode: false,
            pizz_remaining: 0,
            pizz_total: 1,
            pizz_amp: 0.0,
            pizz_lp: 0.0,
            pizz_prev: 0.0,
            vibrato_rate_hz: 5.5,
            vibrato_depth_cents: 0.0,
            vibrato_onset_sec: 0.0,
            vibrato_phase: 0.0,
            vibrato_elapsed: 0.0,
            rng: SEED,
            wp: 0,
            bridge_buf: [0.0; MAX_DELAY],
            nut_buf: [0.0; MAX_DELAY],
            bridge_lp_state: 0.0,
            nut_lp_state: 0.0,
            tone_lp_state: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            output_gain: 0.48,
        };
        voice.clear_string();
        voice
    }

    fn clear_string(&mut self) {
        self.bridge_buf = [0.0; MAX_DELAY];
        self.nut_buf = [0.0; MAX_DELAY];
        self.wp = 0;
        self.bridge_lp_state = 0.0;
        self.nut_lp_state = 0.0;
        self.tone_lp_state = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.pizz_lp = 0.0;
        self.pizz_prev = 0.0;
        self.rng = SEED;
    }

    pub fn reset(&mut self) {
        self.clear_string();
        self.active = false;
        self.pizz_mode = false;
        self.pizz_remaining = 0;
        self.vibrato_phase = 0.0;
        self.vibrato_elapsed = 0.0;
    }

    pub fn note_on(&mut self, frequency_hz: f32, velocity: f32) {
        self.clear_string();
        let freq = clamp_f32(frequency_hz, 16.0, self.sample_rate * 0.45);
        self.note_frequency = freq;
        self.freq_target = freq;
        self.freq_current = freq;
        self.glide_time_sec = 0.0;
        self.bend_target = 0.0;
        self.bend_current = 0.0;
        self.active = true;
        self.pizz_mode = false;
        self.pizz_remaining = 0;
        self.vibrato_phase = 0.0;
        self.vibrato_elapsed = 0.0;
        self.bow_velocity = self.bow_velocity_target;
        self.bow_force_target = self.bow_force_base * clamp_f32(velocity, 0.0, 2.0);
        self.bow_force = self.bow_force_target;
        self.beta_current = self.beta_target;
    }

    pub fn note_off(&mut self) {
        self.active = false;
    }

    pub fn set_frequency(&mut self, frequency_hz: f32) {
        let freq = clamp_f32(frequency_hz, 16.0, self.sample_rate * 0.45);
        self.note_frequency = freq;
        self.freq_target = freq;
        self.freq_current = freq;
        self.glide_time_sec = 0.0;
    }

    pub fn glide_to(&mut self, frequency_hz: f32, seconds: f32) {
        self.freq_target = clamp_f32(frequency_hz, 16.0, self.sample_rate * 0.45);
        self.glide_time_sec = clamp_f32(seconds, 0.0, 2.0);
        if seconds <= 0.0 {
            self.set_frequency(self.freq_target);
        }
    }

    pub fn set_bend(&mut self, semitones: f32) {
        self.bend_target = clamp_f32(semitones, -24.0, 24.0);
        self.bend_current = self.bend_target;
    }

    pub fn set_bow_velocity(&mut self, velocity: f32) {
        self.bow_velocity_target = clamp_f32(velocity, 0.0, 3.0);
    }

    pub fn set_bow_force(&mut self, force: f32) {
        self.bow_force_base = clamp_f32(force, 0.0, 3.0);
        self.bow_force_target = self.bow_force_base;
        if !self.active {
            self.bow_force = self.bow_force_target;
        }
    }

    /// `beta` is the bow-to-bridge distance fraction (0.05..0.42).
    /// Small beta = closer to bridge = glassy *sul ponticello*.
    /// Large beta = toward fingerboard = airy *sul tasto*.
    pub fn set_beta(&mut self, beta: f32) {
        self.beta_target = clamp_f32(beta, 0.05, 0.42);
    }

    pub fn set_finger_damping(&mut self, amount: f32) {
        self.finger_damping = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_rosin(&mut self, amount: f32) {
        self.rosin = clamp_f32(amount, 0.0, 1.0);
    }

    pub fn set_vibrato(&mut self, rate_hz: f32, depth_cents: f32, onset_seconds: f32) {
        self.vibrato_rate_hz = clamp_f32(rate_hz, 0.05, 20.0);
        self.vibrato_depth_cents = clamp_f32(depth_cents, 0.0, 200.0);
        self.vibrato_onset_sec = clamp_f32(onset_seconds, 0.0, 2.0);
        if depth_cents <= 0.0 {
            self.vibrato_phase = 0.0;
        }
    }

    /// Pizzicato uses the exact same waveguide string: friction is muted and a
    /// deterministic rosin/pick noise burst is injected for one period.
    pub fn pizzicato(&mut self, velocity: f32) {
        self.clear_string();
        self.active = false;
        self.pizz_mode = true;
        self.pizz_amp = clamp_f32(velocity, 0.0, 2.0);
        let freq = clamp_f32(self.freq_current, 16.0, self.sample_rate * 0.45);
        let d = (self.sample_rate / freq) as usize;
        self.pizz_total = (d + 8).min(MAX_DELAY - 32).max(16);
        self.pizz_remaining = self.pizz_total;
        self.beta_current = self.beta_target;
        self.vibrato_phase = 0.0;
        self.vibrato_elapsed = 0.0;
    }

    #[inline]
    fn smooth(&self, seconds: f32) -> f32 {
        1.0 - exp_approx(-1.0 / (seconds.max(1.0e-4) * self.sample_rate))
    }

    pub fn process_sample(&mut self) -> f32 {
        let sr = self.sample_rate;

        // Smooth physical controls toward their targets.
        let s_bow = self.smooth(0.004);
        let s_beta = self.smooth(0.012);
        self.bow_velocity += (self.bow_velocity_target - self.bow_velocity) * s_bow;
        self.bow_force += (self.bow_force_target - self.bow_force) * s_bow;
        self.beta_current += (self.beta_target - self.beta_current) * s_beta;

        // Continuous pitch (bend, portamento glide, delayed vibrato).
        self.bend_current += (self.bend_target - self.bend_current) * self.smooth(0.03);
        let desired = self.freq_target * pow2_approx(self.bend_current / 12.0);
        if self.glide_time_sec > 0.0 {
            let c = 1.0 - exp_approx(-5.0 / (self.glide_time_sec * sr));
            self.freq_current += (desired - self.freq_current) * c;
        } else {
            self.freq_current = desired;
        }
        let mut freq_eff = self.freq_current;
        if self.vibrato_depth_cents > 0.0 {
            self.vibrato_phase += TWO_PI * self.vibrato_rate_hz / sr;
            if self.vibrato_phase > TWO_PI {
                self.vibrato_phase -= TWO_PI;
            }
            self.vibrato_elapsed += 1.0 / sr;
            let env = if self.vibrato_onset_sec > 0.0 {
                clamp_f32(self.vibrato_elapsed / self.vibrato_onset_sec, 0.0, 1.0)
            } else {
                1.0
            };
            let cents = self.vibrato_depth_cents * sin_approx(self.vibrato_phase) * env;
            freq_eff *= pow2_approx(cents / 1200.0);
        }
        freq_eff = clamp_f32(freq_eff, 15.0, sr * 0.45);

        // Reflection filters (pole convention) and phase-delay compensation so
        // tuning stays accurate at any sample rate.
        let p_b = 0.35;
        let p_n = clamp_f32(0.35 + 0.25 * self.finger_damping, 0.20, 0.65);
        let delay_b = p_b / (1.0 - p_b);
        let delay_n = p_n / (1.0 - p_n);
        let roundtrip = clamp_f32(
            sr / freq_eff - delay_b - delay_n,
            8.0,
            (MAX_DELAY - 16) as f32,
        );
        let beta = clamp_f32(self.beta_current, 0.05, 0.42);
        let d1 = clamp_f32(beta * roundtrip, 2.0, roundtrip - 2.0);
        let d2 = roundtrip - d1;

        let wp = self.wp;
        let ret_b = read_lagrange(&self.bridge_buf, wp as f32 - d1);
        let ret_n = read_lagrange(&self.nut_buf, wp as f32 - d2);

        // Frequency-dependent loss at bridge and finger/nut terminations.
        self.bridge_lp_state = (1.0 - p_b) * ret_b + p_b * self.bridge_lp_state;
        self.nut_lp_state = (1.0 - p_n) * ret_n + p_n * self.nut_lp_state;
        let r_b = 0.998;
        let r_n = clamp_f32(0.998 - 0.015 * self.finger_damping, 0.94, 0.998);
        let in_b = -r_b * self.bridge_lp_state;
        let in_n = -r_n * self.nut_lp_state;
        let string_vel = in_b + in_n;

        let mut out_b;
        let mut out_n;
        let mut slip = 0.0_f32;

        if self.pizz_mode {
            let mut exc = 0.0;
            if self.pizz_remaining > 0 {
                self.pizz_remaining -= 1;
                let noise = next_noise(&mut self.rng);
                self.pizz_lp += 0.28 * (noise - self.pizz_lp);
                let comb = self.pizz_lp - 0.65 * self.pizz_prev;
                self.pizz_prev = self.pizz_lp;
                let frac = self.pizz_remaining as f32 / self.pizz_total as f32;
                let env = if frac < 0.12 { frac / 0.12 } else { 1.0 };
                exc = comb * self.pizz_amp * env * 0.90;
            }
            out_b = in_n + exc;
            out_n = in_b + exc;
        } else if self.active {
            let rel = self.bow_velocity - string_vel;
            let stick_eps = 0.010;
            let slip_scale = 0.115;
            let shape = tanh_approx(rel / stick_eps);
            let stribeck = 0.42 + 0.58 * exp_approx(-abs_f32(rel) / slip_scale);
            let force = self.bow_force * shape * stribeck * 0.95;
            let drive = force * 0.5;
            out_b = in_n + drive;
            out_n = in_b + drive;
            slip = rel;
        } else {
            out_b = in_n;
            out_n = in_b;
        }

        // Finite, bounded string waves (smooth saturation adds no spurious DC).
        out_b = soft_limit(out_b, 3.0);
        out_n = soft_limit(out_n, 3.0);

        self.bridge_buf[wp & MASK] = out_b;
        self.nut_buf[wp & MASK] = out_n;
        self.wp = (wp + 1) & MASK;

        // Bridge-force-ish output: wave leaving bow toward the bridge.
        let raw = out_b;
        let hp = raw - self.dc_x1 + 0.995 * self.dc_y1;
        self.dc_x1 = raw;
        self.dc_y1 = sanitize(hp);

        let mut y = self.dc_y1;
        if !self.pizz_mode && self.active && self.rosin > 0.0 {
            let noise = next_noise(&mut self.rng);
            let slip_amt = clamp_f32(abs_f32(slip) / 0.06, 0.0, 1.0);
            y += noise * self.bow_force * self.rosin * 0.015 * (0.2 + 0.8 * slip_amt);
        }

        // Bow position timbre: sul ponticello (small beta) keeps highs,
        // sul tasto (large beta) rolls off into a warm fundamental-heavy tone.
        let beta_n = clamp_f32((beta - 0.05) / 0.37, 0.0, 1.0);
        let fc = ((9000.0 - 7500.0 * beta_n) * (sr / 48000.0)).min(sr * 0.45);
        let alpha = 1.0 - exp_approx(-TWO_PI * fc / sr);
        self.tone_lp_state += alpha * (y - self.tone_lp_state);

        let out = self.tone_lp_state * self.output_gain;
        sanitize(clamp_f32(out, -1.5, 1.5))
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

    fn render(voice: &mut BowedString, frames: usize) -> Vec<f32> {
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
        let min_lag = (sample_rate / max_hz).floor() as usize;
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
    fn sustained_helmholtz_oscillation_tracks_pitch() {
        for &sr in &[44100.0_f32, 48000.0, 96000.0] {
            for &target in &[440.0_f32, 196.0_f32] {
                let mut voice = BowedString::new(sr);
                voice.set_beta(0.14);
                voice.note_on(target, 1.0);
                let out = render(&mut voice, (sr * 1.2) as usize);
                assert!(out.iter().all(|v| v.is_finite()), "non-finite sample");
                let start = (sr * 0.35) as usize;
                let tail = &out[start..];
                let level = rms(tail);
                assert!(level > 0.03, "sr={sr} f={target} rms={level}");
                let estimated = autocorr_pitch(tail, sr, target * 0.7, target * 1.4);
                let cents = 1200.0 * (estimated / target).log2();
                assert!(
                    cents.abs() < 35.0,
                    "sr={sr} target={target} estimated={estimated} cents={cents}"
                );
            }
        }
    }

    #[test]
    fn beta_changes_bow_position_brightness() {
        let sr = 48000.0;
        let mut ponticello = BowedString::new(sr);
        ponticello.set_beta(0.07);
        ponticello.note_on(330.0, 1.0);
        let out_p = render(&mut ponticello, (sr * 0.8) as usize);

        let mut tasto = BowedString::new(sr);
        tasto.set_beta(0.38);
        tasto.note_on(330.0, 1.0);
        let out_t = render(&mut tasto, (sr * 0.8) as usize);

        let start = (sr * 0.3) as usize;
        let bp = brightness(&out_p[start..]);
        let bt = brightness(&out_t[start..]);
        assert!(
            bp > bt * 1.3,
            "expected sul ponticello brighter than sul tasto: {bp} vs {bt}"
        );
    }

    #[test]
    fn vibrato_portamento_and_pizzicato_are_finite_and_smooth() {
        let sr = 48000.0;
        let mut voice = BowedString::new(sr);
        voice.set_vibrato(5.5, 25.0, 0.05);
        voice.note_on(440.0, 1.0);
        let _ = render(&mut voice, 2400);
        voice.glide_to(659.25, 0.12);
        let glided = render(&mut voice, 12000);
        assert!(glided.iter().all(|v| v.is_finite()));
        let max_step = glided
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_step < 0.8, "click in glide: step={max_step}");

        voice.pizzicato(1.0);
        let pizz = render(&mut voice, 48000);
        assert!(pizz.iter().all(|v| v.is_finite()));
        let early = rms(&pizz[0..9600]);
        let late = rms(&pizz[36000..]);
        assert!(early > 0.01, "pizzicato missing energy: {early}");
        assert!(late < early, "pizzicato must decay: {early} -> {late}");
    }
}
