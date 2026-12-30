//! DAWgy shared real-time DSP core.
//!
//! The crate is `#![no_std]` outside tests and performs zero heap allocations
//! inside every `process` loop. Native tests (`cargo test`) exercise the same
//! kernels that are compiled to `wasm32-unknown-unknown` for the browser
//! AudioWorklet and headless/offline parity runner.

#![cfg_attr(all(target_arch = "wasm32", not(test)), no_std)]
#![allow(
    clippy::missing_safety_doc,
    clippy::approx_constant,
    clippy::eq_op
)]

pub mod bowed_string;
pub mod convolver;
pub mod plucked_string;

use core::ptr;

pub use bowed_string::BowedString;
pub use convolver::Convolver;
pub use plucked_string::PluckedString;

/* -------------------------------------------------------------------------- */
/* Deterministic no_std math helpers                                          */
/* -------------------------------------------------------------------------- */

pub(crate) const PI: f32 = 3.14159265358979323846;
pub(crate) const TWO_PI: f32 = 6.28318530717958647692;
pub(crate) const LN2: f32 = 0.69314718055994530942;

#[inline]
pub(crate) fn abs_f32(x: f32) -> f32 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline]
pub(crate) fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub(crate) fn sanitize(x: f32) -> f32 {
    if x > -1.0e5 && x < 1.0e5 && x == x {
        if x > -1.0e-20 && x < 1.0e-20 {
            0.0
        } else {
            x
        }
    } else {
        0.0
    }
}

#[inline]
fn round_f32(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

#[inline]
pub(crate) fn fast_floor(x: f32) -> i32 {
    let t = x as i32;
    let tf = t as f32;
    if x < tf {
        t - 1
    } else {
        t
    }
}

/// High accuracy sine/cosine pair with quadrant range reduction (max error ~1e-7).
pub(crate) fn sin_cos_approx(x: f32) -> (f32, f32) {
    let q = round_f32(x * 0.63661977236758134308); // 2/pi
    let r = x - (q as f32) * 1.57079632679489661923;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.6666667e-1
                + r2 * (8.3333333e-3
                    + r2 * (-1.9841270e-4 + r2 * (2.7557319e-6 + r2 * (-2.5052108e-8))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (4.1666667e-2
                + r2 * (-1.3888889e-3
                    + r2 * (2.4801587e-5
                        + r2 * (-2.7557319e-7 + r2 * (2.0876757e-9))))));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[inline]
pub(crate) fn sin_approx(x: f32) -> f32 {
    sin_cos_approx(x).0
}

#[inline]
pub(crate) fn cos_approx(x: f32) -> f32 {
    sin_cos_approx(x).1
}

/// Fast exponential with range reduction (max rel error ~1e-7 in [-80, 80]).
pub(crate) fn exp_approx(x: f32) -> f32 {
    if x < -80.0 {
        return 0.0;
    }
    if x > 80.0 {
        return 5.5e34;
    }
    let k = round_f32(x * 1.4426950408889634074); // log2(e)
    let r = x - (k as f32) * LN2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.6666667e-1
                    + r * (4.1666667e-2
                        + r * (8.3333333e-3 + r * (1.3888889e-3 + r * 1.9841270e-4))))));
    let bits = ((k + 127) as u32) << 23;
    let scale = f32::from_bits(bits);
    p * scale
}

#[inline]
pub(crate) fn pow2_approx(x: f32) -> f32 {
    exp_approx(x * LN2)
}

#[inline]
pub(crate) fn tanh_approx(x: f32) -> f32 {
    if x > 12.0 {
        return 1.0;
    }
    if x < -12.0 {
        return -1.0;
    }
    let e = exp_approx(-2.0 * abs_f32(x));
    let t = (1.0 - e) / (1.0 + e);
    if x < 0.0 {
        -t
    } else {
        t
    }
}

/// Deterministic xorshift32 white noise in [-1, 1]. Never allocates.
#[inline]
pub(crate) fn next_noise(state: &mut u32) -> f32 {
    let mut s = *state;
    if s == 0 {
        s = 0x9e37_79b9;
    }
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *state = s;
    ((s >> 8) as f32) * (1.0 / 8_388_608.0) - 1.0
}

/// 4-point (cubic) Lagrange fractional delay read from a power-of-two ring.
#[inline]
pub(crate) fn read_lagrange(buf: &[f32], pos: f32) -> f32 {
    let len = buf.len();
    let mask = (len - 1) as i32;
    let i = fast_floor(pos);
    let t = pos - (i as f32);
    let idx = |k: i32| -> usize { (k & mask) as usize };
    let y_m1 = buf[idx(i - 1)];
    let y_0 = buf[idx(i)];
    let y_1 = buf[idx(i + 1)];
    let y_2 = buf[idx(i + 2)];
    let tm1 = t - 1.0;
    let tm2 = t - 2.0;
    let c_m1 = -t * tm1 * tm2 * (1.0 / 6.0);
    let c_0 = (t + 1.0) * tm1 * tm2 * 0.5;
    let c_1 = -(t + 1.0) * t * tm2 * 0.5;
    let c_2 = (t + 1.0) * t * tm1 * (1.0 / 6.0);
    y_m1 * c_m1 + y_0 * c_0 + y_1 * c_1 + y_2 * c_2
}

/* -------------------------------------------------------------------------- */
/* Preallocated arena: coalescing free-list block allocator                   */
/*                                                                            */
/* `process()` never allocates. Creation/destruction use an in-band           */
/* boundary-tag free list inside the static 16 MiB arena so repeated          */
/* create/destroy cycles reclaim 100% of memory instead of growing forever.   */
/* -------------------------------------------------------------------------- */

const ARENA_SIZE: usize = 16 * 1024 * 1024;
const BLOCK_ALIGN: usize = 16;
const BLOCK_NONE: usize = usize::MAX;

#[repr(align(16))]
struct AlignedArena([u8; ARENA_SIZE]);

static mut ARENA: AlignedArena = AlignedArena([0u8; ARENA_SIZE]);

/// In-band block header. Every physical block starts at a 16-byte aligned
/// offset inside `ARENA`; `size` includes the header/padding/payload and is a
/// multiple of 16. Free blocks are linked by arena byte offsets.
#[repr(C, align(16))]
struct BlockHeader {
    size: usize,
    prev_size: usize,
    free: usize,
    next_free: usize,
    prev_free: usize,
}

const HEADER_SIZE: usize = core::mem::size_of::<BlockHeader>();
const PTR_SIZE: usize = core::mem::size_of::<usize>();

#[cfg(test)]
const fn align_up_const(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Payloads are 16-byte aligned by default; we keep one word just before the
/// payload for the owning block offset so aligned allocations (> 16) can
/// always be freed from their payload pointer alone.
#[cfg(test)]
const MIN_PAYLOAD_OFFSET: usize = align_up_const(HEADER_SIZE + PTR_SIZE, BLOCK_ALIGN);

static mut ARENA_INITIALIZED: bool = false;
static mut FREE_HEAD: usize = BLOCK_NONE;
static mut ARENA_USED_BYTES: usize = 0;
static mut ARENA_ALLOC_COUNT: usize = 0;

#[cfg(test)]
pub(crate) static ARENA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[inline]
fn normalize_align(align: usize) -> usize {
    if align <= 8 {
        return 8;
    }
    if align >= ARENA_SIZE {
        return ARENA_SIZE;
    }
    let mut a = 8usize;
    while a < align {
        a <<= 1;
    }
    a
}

#[inline]
fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

#[inline]
fn block_layout(block_addr: usize, size: usize, align: usize) -> Option<(usize, usize)> {
    let after_header = block_addr.checked_add(HEADER_SIZE)?.checked_add(PTR_SIZE)?;
    let payload_addr = checked_align_up(after_header, align)?;
    let end = payload_addr.checked_add(size)?;
    let total = checked_align_up(end.checked_sub(block_addr)?, BLOCK_ALIGN)?;
    if total < HEADER_SIZE {
        return None;
    }
    Some((total, payload_addr - block_addr))
}

#[inline]
unsafe fn arena_base() -> usize {
    ptr::addr_of_mut!(ARENA.0) as *mut u8 as usize
}

#[inline]
unsafe fn header_at(base: usize, offset: usize) -> *mut BlockHeader {
    (base + offset) as *mut BlockHeader
}

unsafe fn arena_ensure_init() {
    if !*ptr::addr_of!(ARENA_INITIALIZED) {
        arena_reset_raw();
    }
}

unsafe fn arena_reset_raw() {
    let base = arena_base();
    ptr::write(
        header_at(base, 0),
        BlockHeader {
            size: ARENA_SIZE,
            prev_size: 0,
            free: 1,
            next_free: BLOCK_NONE,
            prev_free: BLOCK_NONE,
        },
    );
    *ptr::addr_of_mut!(FREE_HEAD) = 0;
    *ptr::addr_of_mut!(ARENA_USED_BYTES) = 0;
    *ptr::addr_of_mut!(ARENA_ALLOC_COUNT) = 0;
    *ptr::addr_of_mut!(ARENA_INITIALIZED) = true;
}

unsafe fn free_list_insert(base: usize, offset: usize) {
    let head = *ptr::addr_of!(FREE_HEAD);
    let h = header_at(base, offset);
    (*h).prev_free = BLOCK_NONE;
    (*h).next_free = head;
    if head != BLOCK_NONE {
        (*header_at(base, head)).prev_free = offset;
    }
    *ptr::addr_of_mut!(FREE_HEAD) = offset;
}

unsafe fn free_list_remove(base: usize, offset: usize) {
    let h = header_at(base, offset);
    let prev = (*h).prev_free;
    let next = (*h).next_free;
    if prev == BLOCK_NONE {
        *ptr::addr_of_mut!(FREE_HEAD) = next;
    } else {
        (*header_at(base, prev)).next_free = next;
    }
    if next != BLOCK_NONE {
        (*header_at(base, next)).prev_free = prev;
    }
    (*h).next_free = BLOCK_NONE;
    (*h).prev_free = BLOCK_NONE;
}

/// Coalescing first-fit allocator for preallocated DSP objects. `process()`
/// never allocates. Returns a zero-initialized, aligned payload pointer.
pub(crate) fn arena_alloc(size: usize, align: usize) -> *mut u8 {
    if size == 0 {
        return ptr::NonNull::<u8>::dangling().as_ptr();
    }
    unsafe {
        arena_ensure_init();
        let base = arena_base();
        let align = normalize_align(align);
        let mut current = *ptr::addr_of!(FREE_HEAD);
        while current != BLOCK_NONE {
            let h = header_at(base, current);
            let block_size = (*h).size;
            let next_free = (*h).next_free;
            let block_addr = base + current;
            if let Some((need, payload_offset)) = block_layout(block_addr, size, align) {
                if block_size >= need {
                    let remainder = block_size - need;
                    if remainder >= HEADER_SIZE {
                        // Split the free block: allocated head + free tail.
                        (*h).size = need;
                        (*h).free = 0;
                        let rem_off = current + need;
                        ptr::write(
                            header_at(base, rem_off),
                            BlockHeader {
                                size: remainder,
                                prev_size: need,
                                free: 1,
                                next_free: BLOCK_NONE,
                                prev_free: BLOCK_NONE,
                            },
                        );
                        let after_rem = rem_off + remainder;
                        if after_rem < ARENA_SIZE {
                            (*header_at(base, after_rem)).prev_size = remainder;
                        }
                        free_list_remove(base, current);
                        free_list_insert(base, rem_off);
                    } else {
                        // Consume the whole free block.
                        (*h).free = 0;
                        let after = current + block_size;
                        if after < ARENA_SIZE {
                            (*header_at(base, after)).prev_size = block_size;
                        }
                        free_list_remove(base, current);
                    }
                    let payload_addr = block_addr + payload_offset;
                    let back_ptr = (payload_addr - PTR_SIZE) as *mut usize;
                    ptr::write_unaligned(back_ptr, current);
                    let payload = payload_addr as *mut u8;
                    ptr::write_bytes(payload, 0, size);
                    *ptr::addr_of_mut!(ARENA_USED_BYTES) += (*h).size;
                    *ptr::addr_of_mut!(ARENA_ALLOC_COUNT) += 1;
                    return payload;
                }
            }
            current = next_free;
        }
        ptr::null_mut()
    }
}

/// Frees a pointer previously returned by [`arena_alloc`], coalescing adjacent
/// free blocks so the arena never fragments across repeated create/destroy.
pub(crate) fn arena_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        arena_ensure_init();
        let base = arena_base();
        let addr = ptr as usize;
        if addr < base + PTR_SIZE || addr >= base + ARENA_SIZE {
            return;
        }
        let block_off = ptr::read_unaligned((addr - PTR_SIZE) as *const usize);
        if block_off >= ARENA_SIZE || (block_off & (BLOCK_ALIGN - 1)) != 0 {
            return;
        }
        let h = header_at(base, block_off);
        let block_size = (*h).size;
        if block_size < HEADER_SIZE
            || (block_size & (BLOCK_ALIGN - 1)) != 0
            || block_off + block_size > ARENA_SIZE
        {
            return;
        }
        if (*h).free != 0 {
            return;
        }
        if addr < base + block_off + HEADER_SIZE || addr >= base + block_off + block_size {
            return;
        }
        (*h).free = 1;
        let used_ptr = ptr::addr_of_mut!(ARENA_USED_BYTES);
        *used_ptr = (*used_ptr).saturating_sub(block_size);

        let mut cur_off = block_off;
        let cur_h = h;
        let mut cur_size = block_size;

        // Coalesce with the next physical block when it is free.
        let next_off = cur_off + cur_size;
        if next_off < ARENA_SIZE {
            let next_h = header_at(base, next_off);
            let next_size = (*next_h).size;
            if (*next_h).free == 1
                && next_size >= HEADER_SIZE
                && next_off + next_size <= ARENA_SIZE
            {
                free_list_remove(base, next_off);
                cur_size += next_size;
                (*cur_h).size = cur_size;
            }
        }

        // Coalesce with the previous physical block when it is free.
        let prev_size = (*cur_h).prev_size;
        if prev_size > 0 && prev_size <= cur_off {
            let prev_off = cur_off - prev_size;
            let prev_h = header_at(base, prev_off);
            if (*prev_h).free == 1 && (*prev_h).size == prev_size {
                free_list_remove(base, prev_off);
                let merged = prev_size + cur_size;
                (*prev_h).size = merged;
                cur_off = prev_off;
                cur_size = merged;
            }
        }

        let after = cur_off + cur_size;
        if after < ARENA_SIZE {
            (*header_at(base, after)).prev_size = cur_size;
        }
        free_list_insert(base, cur_off);
    }
}

/// Allocates zero-initialized linear memory inside the WASM address space.
/// Kept as a backwards-compatible 16-byte aligned alias for `dsp_alloc`.
#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    arena_alloc(size, 16)
}

/// Allocates `size` zero-initialized bytes aligned to `align` inside the arena.
#[no_mangle]
pub extern "C" fn dsp_alloc(size: usize, align: usize) -> *mut u8 {
    arena_alloc(size, align)
}

/// Frees memory returned by `dsp_alloc` and coalesces adjacent free blocks.
#[no_mangle]
pub extern "C" fn dsp_free(ptr: *mut u8) {
    arena_free(ptr);
}

/// Resets the arena back to a single empty free block (tests / restarts).
#[no_mangle]
pub extern "C" fn dsp_arena_reset() {
    unsafe {
        arena_reset_raw();
    }
}

#[no_mangle]
pub extern "C" fn dsp_arena_used_bytes() -> usize {
    unsafe { *ptr::addr_of!(ARENA_USED_BYTES) }
}

#[no_mangle]
pub extern "C" fn dsp_arena_free_bytes() -> usize {
    ARENA_SIZE.saturating_sub(dsp_arena_used_bytes())
}

#[no_mangle]
pub extern "C" fn dsp_arena_capacity_bytes() -> usize {
    ARENA_SIZE
}

#[no_mangle]
pub extern "C" fn dsp_arena_alloc_count() -> usize {
    unsafe { *ptr::addr_of!(ARENA_ALLOC_COUNT) }
}

/* -------------------------------------------------------------------------- */
/* C ABI exports                                                              */
/* -------------------------------------------------------------------------- */

#[no_mangle]
pub extern "C" fn bowed_create(sample_rate: f32) -> *mut BowedString {
    let raw = arena_alloc(core::mem::size_of::<BowedString>(), 16);
    if raw.is_null() {
        return ptr::null_mut();
    }
    let ptr = raw as *mut BowedString;
    unsafe {
        ptr::write(ptr, BowedString::new(sample_rate));
    }
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn bowed_destroy(handle: *mut BowedString) {
    if handle.is_null() {
        return;
    }
    ptr::drop_in_place(handle);
    arena_free(handle as *mut u8);
}

#[no_mangle]
pub unsafe extern "C" fn bowed_process(
    handle: *mut BowedString,
    out_ptr: *mut f32,
    frames: usize,
) {
    if handle.is_null() || (out_ptr.is_null() && frames > 0) {
        return;
    }
    let voice = &mut *handle;
    let out = core::slice::from_raw_parts_mut(out_ptr, frames);
    for sample in out.iter_mut() {
        *sample = voice.process_sample();
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_note_on(handle: *mut BowedString, frequency_hz: f32, velocity: f32) {
    if !handle.is_null() {
        (*handle).note_on(frequency_hz, velocity);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_note_off(handle: *mut BowedString) {
    if !handle.is_null() {
        (*handle).note_off();
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_frequency(handle: *mut BowedString, frequency_hz: f32) {
    if !handle.is_null() {
        (*handle).set_frequency(frequency_hz);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_glide_to(
    handle: *mut BowedString,
    frequency_hz: f32,
    seconds: f32,
) {
    if !handle.is_null() {
        (*handle).glide_to(frequency_hz, seconds);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_bow(
    handle: *mut BowedString,
    velocity: f32,
    force: f32,
    beta: f32,
) {
    if !handle.is_null() {
        let voice = &mut *handle;
        voice.set_bow_velocity(velocity);
        voice.set_bow_force(force);
        voice.set_beta(beta);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_beta(handle: *mut BowedString, beta: f32) {
    if !handle.is_null() {
        (*handle).set_beta(beta);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_bow_velocity(handle: *mut BowedString, velocity: f32) {
    if !handle.is_null() {
        (*handle).set_bow_velocity(velocity);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_bow_force(handle: *mut BowedString, force: f32) {
    if !handle.is_null() {
        (*handle).set_bow_force(force);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_finger_damping(handle: *mut BowedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_finger_damping(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_rosin(handle: *mut BowedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_rosin(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_set_vibrato(
    handle: *mut BowedString,
    rate_hz: f32,
    depth_cents: f32,
    onset_seconds: f32,
) {
    if !handle.is_null() {
        (*handle).set_vibrato(rate_hz, depth_cents, onset_seconds);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_pizzicato(handle: *mut BowedString, velocity: f32) {
    if !handle.is_null() {
        (*handle).pizzicato(velocity);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bowed_reset(handle: *mut BowedString) {
    if !handle.is_null() {
        (*handle).reset();
    }
}

#[no_mangle]
pub extern "C" fn plucked_create(sample_rate: f32) -> *mut PluckedString {
    let raw = arena_alloc(core::mem::size_of::<PluckedString>(), 16);
    if raw.is_null() {
        return ptr::null_mut();
    }
    let ptr = raw as *mut PluckedString;
    unsafe {
        ptr::write(ptr, PluckedString::new(sample_rate));
    }
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn plucked_destroy(handle: *mut PluckedString) {
    if handle.is_null() {
        return;
    }
    ptr::drop_in_place(handle);
    arena_free(handle as *mut u8);
}

#[no_mangle]
pub unsafe extern "C" fn plucked_process(
    handle: *mut PluckedString,
    out_ptr: *mut f32,
    frames: usize,
) {
    if handle.is_null() || (out_ptr.is_null() && frames > 0) {
        return;
    }
    let voice = &mut *handle;
    let out = core::slice::from_raw_parts_mut(out_ptr, frames);
    for sample in out.iter_mut() {
        *sample = voice.process_sample();
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_pluck(
    handle: *mut PluckedString,
    frequency_hz: f32,
    velocity: f32,
) {
    if !handle.is_null() {
        (*handle).pluck(frequency_hz, velocity);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_note_off(handle: *mut PluckedString) {
    if !handle.is_null() {
        (*handle).note_off();
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_pickup(handle: *mut PluckedString, beta: f32) {
    if !handle.is_null() {
        (*handle).set_pickup_beta(beta);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_pick(handle: *mut PluckedString, beta: f32) {
    if !handle.is_null() {
        (*handle).set_pick_beta(beta);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_palm_mute(handle: *mut PluckedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_palm_mute(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_tone(handle: *mut PluckedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_tone(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_bend(handle: *mut PluckedString, semitones: f32) {
    if !handle.is_null() {
        (*handle).set_bend(semitones);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_slide_to(
    handle: *mut PluckedString,
    frequency_hz: f32,
    seconds: f32,
) {
    if !handle.is_null() {
        (*handle).slide_to(frequency_hz, seconds);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_legato_to(
    handle: *mut PluckedString,
    frequency_hz: f32,
    seconds: f32,
) {
    if !handle.is_null() {
        (*handle).legato_to(frequency_hz, seconds);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_fret_buzz(handle: *mut PluckedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_fret_buzz(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_harmonic(handle: *mut PluckedString, node: f32) {
    if !handle.is_null() {
        (*handle).set_harmonic_node(node);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_set_stiffness(handle: *mut PluckedString, amount: f32) {
    if !handle.is_null() {
        (*handle).set_stiffness(amount);
    }
}

#[no_mangle]
pub unsafe extern "C" fn plucked_reset(handle: *mut PluckedString) {
    if !handle.is_null() {
        (*handle).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn convolver_create(
    ir_ptr: *const f32,
    ir_len: usize,
    sample_rate: f32,
) -> *mut Convolver {
    if ir_ptr.is_null() || ir_len == 0 {
        return ptr::null_mut();
    }
    let ir = core::slice::from_raw_parts(ir_ptr, ir_len);
    Convolver::create_in_arena(ir, sample_rate)
}

#[no_mangle]
pub unsafe extern "C" fn convolver_process(
    handle: *mut Convolver,
    in_ptr: *const f32,
    out_ptr: *mut f32,
    frames: usize,
) {
    if handle.is_null() || in_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let conv = &mut *handle;
    let input = core::slice::from_raw_parts(in_ptr, frames);
    let output = core::slice::from_raw_parts_mut(out_ptr, frames);
    for i in 0..frames {
        output[i] = conv.process_sample(input[i]);
    }
}

#[no_mangle]
pub unsafe extern "C" fn convolver_reset(handle: *mut Convolver) {
    if !handle.is_null() {
        (*handle).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn convolver_destroy(handle: *mut Convolver) {
    Convolver::destroy_in_arena(handle);
}

#[cfg(all(not(test), target_arch = "wasm32"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock_arena() -> std::sync::MutexGuard<'static, ()> {
        ARENA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn allocator_reclaims_and_coalesces_blocks() {
        let _guard = lock_arena();
        dsp_arena_reset();
        let cap = dsp_arena_capacity_bytes();
        assert_eq!(dsp_arena_used_bytes(), 0);
        assert_eq!(dsp_arena_free_bytes(), cap);

        let a = dsp_alloc(1024, 16);
        let b = dsp_alloc(4096, 16);
        let c = dsp_alloc(2048, 16);
        assert!(!a.is_null() && !b.is_null() && !c.is_null());
        assert_eq!(a as usize % 16, 0);
        assert_eq!(b as usize % 16, 0);
        assert!(dsp_arena_used_bytes() > 0);
        assert!(dsp_arena_used_bytes() < cap);

        // Freeing the middle block must let a same-sized allocation reuse it.
        dsp_free(b);
        let used_after_b = dsp_arena_used_bytes();
        let d = dsp_alloc(1024, 16);
        assert!(!d.is_null());
        assert_eq!(d, b, "freed block should be reused without growing the arena");
        assert!(dsp_arena_used_bytes() <= used_after_b + 4096);

        // Freeing in a fragmented order must coalesce everything back to one block.
        dsp_free(a);
        dsp_free(c);
        dsp_free(d);
        assert_eq!(dsp_arena_used_bytes(), 0);
        assert_eq!(dsp_arena_free_bytes(), cap);

        // A single allocation can now use the whole coalesced arena.
        let big = dsp_alloc(cap - MIN_PAYLOAD_OFFSET, 16);
        assert!(!big.is_null(), "coalesced arena should satisfy near-capacity allocation");
        assert_eq!(dsp_arena_used_bytes(), cap);
        dsp_free(big);
        assert_eq!(dsp_arena_used_bytes(), 0);
        dsp_arena_reset();
        assert_eq!(dsp_arena_used_bytes(), 0);
    }

    #[test]
    fn thousand_bowed_create_process_destroy_cycles_reclaim_all_bytes() {
        let _guard = lock_arena();
        dsp_arena_reset();
        let mut out = [0.0_f32; 64];
        for cycle in 0..1000 {
            let handle = bowed_create(48000.0);
            assert!(!handle.is_null(), "bowed_create failed at cycle {cycle}");
            unsafe {
                bowed_note_on(handle, 220.0, 1.0);
                bowed_process(handle, out.as_mut_ptr(), out.len());
                bowed_destroy(handle);
            }
            assert!(out.iter().all(|v| v.is_finite()));
            assert_eq!(
                dsp_arena_used_bytes(),
                0,
                "bowed cycle {cycle} leaked arena bytes"
            );
        }
        assert_eq!(dsp_arena_alloc_count(), 1000);
        assert_eq!(dsp_arena_free_bytes(), dsp_arena_capacity_bytes());
    }

    #[test]
    fn thousand_plucked_create_process_destroy_cycles_reclaim_all_bytes() {
        let _guard = lock_arena();
        dsp_arena_reset();
        let mut out = [0.0_f32; 64];
        for cycle in 0..1000 {
            let handle = plucked_create(48000.0);
            assert!(!handle.is_null(), "plucked_create failed at cycle {cycle}");
            unsafe {
                plucked_pluck(handle, 220.0, 1.0);
                plucked_process(handle, out.as_mut_ptr(), out.len());
                plucked_destroy(handle);
            }
            assert!(out.iter().all(|v| v.is_finite()));
            assert!(
                out.iter().any(|v| v.abs() > 1.0e-6),
                "plucked cycle {cycle} produced silence"
            );
            assert_eq!(
                dsp_arena_used_bytes(),
                0,
                "plucked cycle {cycle} leaked arena bytes"
            );
        }
        assert_eq!(dsp_arena_alloc_count(), 1000);
        assert_eq!(dsp_arena_free_bytes(), dsp_arena_capacity_bytes());
    }

    #[test]
    fn thousand_convolver_create_process_destroy_cycles_reclaim_all_bytes() {
        let _guard = lock_arena();
        dsp_arena_reset();
        let mut ir = [0.0_f32; 96];
        ir[0] = 0.5;
        ir[1] = -0.25;
        ir[2] = 0.125;
        let mut input = [0.0_f32; 64];
        input[0] = 1.0;
        let mut output = [0.0_f32; 64];
        for cycle in 0..1000 {
            let handle = unsafe { convolver_create(ir.as_ptr(), ir.len(), 48000.0) };
            assert!(!handle.is_null(), "convolver_create failed at cycle {cycle}");
            unsafe {
                convolver_process(handle, input.as_ptr(), output.as_mut_ptr(), output.len());
                convolver_destroy(handle);
            }
            assert!(output.iter().all(|v| v.is_finite()));
            assert!(
                (output[0] - 0.5).abs() < 1.0e-4,
                "convolver cycle {cycle} impulse response mismatch: {}",
                output[0]
            );
            assert_eq!(
                dsp_arena_used_bytes(),
                0,
                "convolver cycle {cycle} leaked arena bytes"
            );
        }
        assert_eq!(dsp_arena_alloc_count(), 5000);
        assert_eq!(dsp_arena_free_bytes(), dsp_arena_capacity_bytes());
    }
}
