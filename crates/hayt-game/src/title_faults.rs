//! Faults of the title that end or freeze the game, or lose what it kept, for
//! the supported build only. Adapted from Tequila 2.0.0 (GPL-3.0-or-later; see
//! NOTICE), which names Mandy, Hustler AMD, OreoFR and EngineHook.
//!
//! - A deadly hit on somebody without the part that remembers who hit last:
//!   the part is asked for, and without one the hit is left out
//!   (`HAYT_HIT_FIX`).
//! - Two workers bringing one animated object up to date at once: one at a
//!   time (`HAYT_BONE_RACE_FIX`).
//! - More than 255 doors and windows in sight: counted in the whole register,
//!   where a byte wraps and the loop may never end (`HAYT_DOORS_FIX`).
//! - The indirect light cache after a change from the lowest setting: made
//!   with the levels of the new setting, and emptied (`HAYT_LIGHT_CACHE_FIX`).
//! - A save being made as the title is put aside: waited for, within the
//!   second the title has (`HAYT_SAVE_QUIT_FIX`).
//!
//! All on; `0` leaves one out. Every byte a fix relies on is compared before it
//! changes anything, so another build stays as it is.

#[cfg(windows)]
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Code of the title: its offset in the image, and its bytes there.
struct Site {
    at: usize,
    bytes: &'static [u8],
}

/// Where the 32-bit displacement at `at` in the code `bytes` at `rva` leads,
/// with `behind` bytes of its instruction after it.
const fn names(rva: usize, b: &[u8], at: usize, behind: usize) -> usize {
    let by = i32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    (rva + at + 4 + behind).wrapping_add_signed(by as isize)
}

/// Where the call or jump in the last five bytes of `site` leads.
const fn branches(site: &Site) -> usize {
    names(site.at, site.bytes, site.bytes.len() - 4, 0)
}

/// The last five bytes of a site, and where they are.
fn last_five(site: &Site) -> (usize, [u8; 5]) {
    let (before, branch) = site.bytes.split_last_chunk::<5>().expect("a branch at the end");
    (site.at + before.len(), *branch)
}

/// How often something happened, said at 1, 2, 4, 8, ...
fn told(count: &AtomicU64, what: &str) {
    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        println!("title fault    {what}; {n} so far");
    }
}

// ---- A deadly hit on somebody without the part that remembers it ----

/// The hit (its first six bytes, `push r15; push r14; push r12`, are what the detour takes) up to where it reads the
/// object's number, and the work that was put off (`push r15; push r14; push rsi`, five).
const HIT_AT: Site = Site {
    at: 0x2B8_31E0,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x50, 0x02, 0x00, 0x00, 0x44, 0x8B, 0xB1,
        0x9C, 0x00, 0x00, 0x00,
    ],
};
const HIT_TAKES: usize = 6;
const PUT_OFF_AT: Site = Site { at: 0x3BB_31A0, bytes: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x28, 0x03, 0x00, 0x00] };
const PUT_OFF_TAKES: usize = 5;
/// The look-up, whole, and how the request begins.
const PART_AT: Site = Site {
    at: 0x504_9640,
    bytes: &[
        0xB8, 0x11, 0x05, 0x00, 0x00, 0x48, 0x8D, 0x15, 0x64, 0x5D, 0xB7, 0x05, 0xC4, 0xE2, 0x78, 0xF7, 0xC1, 0x4C, 0x69, 0xC0,
        0x38, 0x02, 0x00, 0x00, 0x41, 0x8B, 0x44, 0x10, 0x14, 0x85, 0xC0, 0x74, 0x41, 0x4C, 0x01, 0xC2, 0x44, 0x0F, 0xB6, 0x42,
        0x4D, 0x41, 0x81, 0xF8, 0xFF, 0x00, 0x00, 0x00, 0x74, 0x30, 0x81, 0xE1, 0xFF, 0xFF, 0x01, 0x00, 0x4C, 0x8B, 0x4A, 0x20,
        0x0F, 0xAF, 0xC1, 0x44, 0x01, 0xC0, 0x41, 0x0F, 0xB7, 0x04, 0x41, 0x48, 0x3D, 0xFF, 0xFF, 0x00, 0x00, 0x74, 0x13, 0x48,
        0x8B, 0x4A, 0x30, 0x41, 0xC1, 0xE0, 0x04, 0x4A, 0x0F, 0xAF, 0x44, 0x01, 0x08, 0x4A, 0x03, 0x04, 0x01, 0xC3, 0x31, 0xC0,
        0xC3,
    ],
};
const ASK_AT: Site = Site { at: 0x52_A0C0, bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x58, 0x0A, 0x00, 0x00] };
/// Where the hit loads what the request is made to, `mov rcx, [rip+..]`, and where that is.
const MAKER_LOAD: Site = Site { at: 0x2B8_364F, bytes: &[0x48, 0x8B, 0x0D, 0xDA, 0x37, 0xFD, 0x07] };
const MAKER_AT: usize = 0xAB5_6E30;

static HIT: AtomicUsize = AtomicUsize::new(0);
static PUT_OFF: AtomicUsize = AtomicUsize::new(0);
static PART: AtomicUsize = AtomicUsize::new(0);
static ASK: AtomicUsize = AtomicUsize::new(0);
static MAKER: AtomicUsize = AtomicUsize::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// `(object, flag, hit)`.
type Hit = unsafe extern "system" fn(*const u8, u8, *mut u8);
/// `(what was kept for it)`: the object comes first in it.
type PutOff = unsafe extern "system" fn(*const *const u8);
/// `(number) -> the part`, or null.
type Part = unsafe extern "system" fn(u32) -> *const u8;
/// `(maker, object, kind, part, 1, 1, 1, 1, 5)`.
type Ask = unsafe extern "system" fn(*const u8, *const u8, u32, u32, u8, u8, u8, u8, i32);

/// Offsets in an object: its number, its kind (16 bits).
const NUMBER_AT: usize = 0x9C;
const KIND_AT: usize = 0xC0;
/// The part's own number in a request.
const THE_PART: u32 = 0x15;

/// Whether `object` has the part, which is asked for once if it is not there.
///
/// # Safety
/// `object` is one of the title's, and the title's functions were stored.
unsafe fn has_part(object: *const u8) -> bool {
    // SAFETY: the title's functions with their signatures, called as the title
    // calls them at this very point.
    unsafe {
        let part = std::mem::transmute::<usize, Part>(PART.load(Ordering::Relaxed));
        let there = || !part(object.add(NUMBER_AT).cast::<u32>().read()).is_null();
        if there() {
            return true;
        }
        let ask = std::mem::transmute::<usize, Ask>(ASK.load(Ordering::Relaxed));
        let maker = (MAKER.load(Ordering::Relaxed) as *const *const u8).read_volatile();
        let kind = u32::from(object.add(KIND_AT).cast::<u16>().read());
        ask(maker, object, kind, THE_PART, 1, 1, 1, 1, 5);
        there()
    }
}

/// In place of the hit.
unsafe extern "system" fn hit(object: *const u8, flag: u8, what: *mut u8) {
    // SAFETY: called by the title with the arguments of the function it stands
    // for, which was stored before the detour could be reached.
    unsafe {
        if !has_part(object) {
            return told(&LEFT_OUT, "a deadly hit left out (no part to remember it)");
        }
        std::mem::transmute::<usize, Hit>(HIT.load(Ordering::Acquire))(object, flag, what);
    }
}

/// In place of the work that was put off.
unsafe extern "system" fn put_off(kept: *const *const u8) {
    // SAFETY: as in [`hit`].
    unsafe {
        if !has_part(kept.read()) {
            return told(&LEFT_OUT, "a deadly hit left out (no part to remember it)");
        }
        std::mem::transmute::<usize, PutOff>(PUT_OFF.load(Ordering::Acquire))(kept);
    }
}

// ---- One thread at a time for an animated object ----

/// What the detours take from each function: whole instructions, none with a relative operand.
/// (The two kinds of objects both begin by saving the same eight registers.)
const SAVES: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];
const UPDATE: [Site; 2] = [Site { at: 0x35B_3B30, bytes: SAVES }, Site { at: 0x3A_DF90, bytes: SAVES }];
const FILLS: Site = Site { at: 0x523_C690, bytes: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x45, 0x31, 0xC0, 0x48, 0x89, 0xD6, 0x48, 0x89, 0xCF] };

static UPDATES: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static FILL: AtomicUsize = AtomicUsize::new(0);

/// `(what is drawn of it, the object, the frame, bits)`.
type Update = unsafe extern "system" fn(usize, usize, u32, u64);
/// `(list, bones)`: lists the bones.
type Fill = unsafe extern "system" fn(*mut List, usize);
/// The four kinds of bones, each a place and two numbers.
type List = [u64; 8];

/// An object in the hands of a thread.
struct Hand {
    /// Which (0: none).
    holds: AtomicUsize,
    /// Somebody waited for it in vain: until it is free again the others go
    /// ahead at once.
    stuck: AtomicBool,
}

/// Objects share these. There are far more than workers.
static HANDS: [Hand; 256] = [const { Hand { holds: AtomicUsize::new(0), stuck: AtomicBool::new(false) } }; 256];

#[cfg(windows)]
thread_local! {
    /// This thread has one in hand already.
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

static MET: AtomicU64 = AtomicU64::new(0);
/// It takes some microseconds. Whoever has an object for this long waits for
/// something itself, maybe for us.
const LONG: Duration = Duration::from_millis(100);

fn hand(object: usize) -> &'static Hand {
    &HANDS[(object >> 4 ^ object >> 12) % HANDS.len()]
}

#[cfg(windows)]
impl Hand {
    /// Runs `update` for `object` once nobody else has it. Who has one in hand
    /// already takes the next only if it is free, and goes ahead either way: so
    /// nobody waits in a circle.
    fn alone(&self, object: usize, long: Duration, update: impl FnOnce()) {
        if BUSY.get() {
            let ours = self.holds.compare_exchange(0, object, Ordering::AcqRel, Ordering::Acquire).is_ok();
            update();
            if ours {
                self.free();
            }
            return;
        }
        let ours = self.take(object, long);
        BUSY.set(true);
        update();
        BUSY.set(false);
        if ours {
            self.free();
        }
    }

    fn free(&self) {
        self.stuck.store(false, Ordering::Relaxed);
        self.holds.store(0, Ordering::Release);
    }

    fn take(&self, object: usize, long: Duration) -> bool {
        let mut met = false;
        let mut since = None;
        for n in 0_u32.. {
            match self.holds.compare_exchange(0, object, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(holds) if holds == object && !met => {
                    met = true;
                    told(&MET, "two workers came for one animated object, one waited");
                }
                Err(_) => {}
            }
            if n < 64 {
                std::hint::spin_loop();
            } else if since.get_or_insert_with(Instant::now).elapsed() < long && !self.stuck.load(Ordering::Relaxed) {
                std::thread::yield_now();
            } else {
                self.stuck.store(true, Ordering::Relaxed);
                return false;
            }
        }
        self.stuck.store(false, Ordering::Relaxed);
        true
    }
}

#[cfg(windows)]
unsafe extern "system" fn update<const N: usize>(drawn: usize, object: usize, frame: u32, bits: u64) {
    // SAFETY: the function whose place this took, and its caller's arguments.
    hand(drawn).alone(drawn, LONG, || unsafe {
        std::mem::transmute::<usize, Update>(UPDATES[N].load(Ordering::Acquire))(drawn, object, frame, bits);
    });
}

/// Makes the list aside and puts it in the object after: whoever else is at it,
/// the copying writes to memory that is there.
unsafe extern "system" fn fill(list: *mut List, bones: usize) {
    let mut new = List::default();
    // SAFETY: the function whose place this took, with its caller's bones, and
    // a list as the object has.
    unsafe {
        std::mem::transmute::<usize, Fill>(FILL.load(Ordering::Acquire))(&mut new, bones);
        list.write_volatile(new);
    }
}

// ---- More than 255 doors in sight ----

/// What it goes by, left as it is: how many there are, the count at nought (all of its register), and where it is kept meanwhile (all of it).
const KNOWN: [Site; 3] = [
    Site { at: 0x4D_B3BC, bytes: &[0x44, 0x8B, 0x25, 0xF5, 0x74, 0x05, 0x07] },
    Site { at: 0x4D_B448, bytes: &[0x45, 0x31, 0xF6] },
    Site { at: 0x4D_B549, bytes: &[0x44, 0x89, 0x74, 0x24, 0x58] },
];
/// Where the byte of the count is read.
const PLACES: [Site; 2] = [
    // movzx eax, r14b
    Site { at: 0x4D_B4E2, bytes: &[0x41, 0x0F, 0xB6, 0xC6] },
    // inc r14b; movzx eax, r14b
    Site { at: 0x4D_BD4E, bytes: &[0x41, 0xFE, 0xC6, 0x41, 0x0F, 0xB6, 0xC6] },
];
/// What stands there now: the count, whole.
const NEW: [&[u8]; 2] = [
    // mov eax, r14d; nop
    &[0x44, 0x89, 0xF0, 0x90],
    // inc r14d; mov eax, r14d; nop
    &[0x41, 0xFF, 0xC6, 0x44, 0x89, 0xF0, 0x90],
];
/// What goes on from them: `cmp rsi, 350; je out` before the first, `cmp [rsp+0xAC], eax; jg again` behind the second.
const AROUND: [Site; 2] = [
    Site { at: 0x4D_B4D5, bytes: &[0x48, 0x81, 0xFE, 0x5E, 0x01, 0x00, 0x00, 0x0F, 0x84, 0x89, 0x09, 0x00, 0x00] },
    Site { at: 0x4D_BD55, bytes: &[0x39, 0x84, 0x24, 0xAC, 0x00, 0x00, 0x00, 0x0F, 0x8F, 0x6C, 0xF7, 0xFF, 0xFF] },
];

// ---- The indirect light cache after a change from the lowest setting ----

const RESET: Site = Site {
    at: 0x570_97C0,
    bytes: &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0xE7, 0x29, 0x94, 0xFF, 0x8B, 0x48, 0x58, 0xE8, 0x6F, 0xA3, 0x5C, 0xFB],
};
/// `mov byte [empty it], 1`, and the same for the byte behind.
const ASK_EMPTY: Site = Site { at: 0x570_97D1, bytes: &[0xC6, 0x05, 0x00, 0x47, 0x44, 0x01, 0x01] };
const ASK_BEHIND: [u8; 7] = [0xC6, 0x05, 0x01, 0x47, 0x44, 0x01, 0x01];
/// The frame: `cmp [loading before], bl`, and `mov [empty it], dil` made of that and of `bl`.
const FRAME: Site = Site {
    at: 0x22_CCDE,
    bytes: &[
        0x38, 0x1D, 0xF5, 0x11, 0x92, 0x06, 0x89, 0xDF, 0x0F, 0x95, 0xC0, 0x40, 0x80, 0xF7, 0x01, 0x40, 0x20, 0xC7,
        0x89, 0xF8, 0x40, 0x88, 0x3D, 0xDF, 0x11, 0x92, 0x06,
    ],
};
/// In `make`: `call row`, `mov eax, [rax+0xf8]`, and the two stores at its end.
const ROW: Site = Site { at: 0xCD_3B69, bytes: &[0xE8, 0xA2, 0xE2, 0x77, 0x04] };
const LEVELS: Site = Site { at: 0xCD_3B7E, bytes: &[0x8B, 0x80, 0xF8, 0, 0, 0] };
const STORES: Site =
    Site { at: 0xCD_7241, bytes: &[0x89, 0x15, 0x31, 0x6B, 0xE7, 0x05, 0x89, 0x15, 0xB7, 0x6B, 0xE7, 0x05] };

const MAKE: usize = branches(&RESET);
const ROW_OF: usize = branches(&ROW);
const LEVELS_AT: usize = 0xF8;
/// How many levels the cache's two parts have.
const COUNTS: [usize; 2] = [names(STORES.at, STORES.bytes, 2, 0), names(STORES.at, STORES.bytes, 8, 0)];

static LIGHT_BASE: AtomicUsize = AtomicUsize::new(0);

/// In place of the one call that makes the cache, for a level of the setting.
extern "system" fn make(level: u32) -> u64 {
    let base = LIGHT_BASE.load(Ordering::Relaxed);
    // SAFETY: two functions and two numbers of the title's, all named by the
    // code compared before, on the thread that makes the cache.
    unsafe {
        let row: extern "system" fn(u32) -> usize = std::mem::transmute(base + ROW_OF);
        let levels = ((row(level) + LEVELS_AT) as *const u32).read_unaligned();
        for at in COUNTS {
            (*((base + at) as *const AtomicU32)).store(levels, Ordering::Release);
        }
        let make: extern "system" fn(u32) -> u64 = std::mem::transmute(base + MAKE);
        make(level)
    }
}

// ---- A save that is being made as the title is put aside ----

/// What Windows tells of a game put aside (`cl`) or going on: `test rdx, rdx; je; test cl, cl; je; mov rcx, rdx; jmp
/// aside`.
const TOLD: Site = Site {
    at: 0x221_7C70,
    bytes: &[0x48, 0x85, 0xD2, 0x74, 0x0C, 0x84, 0xC9, 0x74, 0x09, 0x48, 0x89, 0xD1, 0xE9, 0xFF, 0x04, 0, 0],
};
/// The question the title's shutdown waits with: `mov eax, [state]; add eax, -5; cmp eax, 2; setb al; ret`.
const SAVING: Site = Site {
    at: 0x28B_7E40,
    bytes: &[0x8B, 0x05, 0x7E, 0xF9, 0x53, 0x07, 0x83, 0xC0, 0xFB, 0x83, 0xF8, 0x02, 0x0F, 0x92, 0xC0, 0xC3],
};
/// The beginning of "has the queue of saves work?": `cmp dword [waiting], 0`.
const QUEUE: Site = Site { at: 0x57_3670, bytes: &[0x83, 0x3D, 0xF1, 0x96, 0x35, 0x07, 0x00] };

const ASIDE: usize = branches(&TOLD);
const STATE: usize = names(SAVING.at, SAVING.bytes, 2, 0);
const WAITING: usize = names(QUEUE.at, QUEUE.bytes, 2, 1);

/// How long the save may take (the title has a second for all of it), and how
/// often to look.
const PATIENCE: Duration = Duration::from_millis(750);
const LOOK: Duration = Duration::from_millis(5);

static SAVE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Whether a save is being made, or one waits for its turn.
fn saving(state: u32, waiting: u32) -> bool {
    matches!(state, 5 | 6) || waiting != 0
}

/// Waits while `saving` says so, at most `patience`. True if it is done.
fn wait(saving: impl Fn() -> bool, patience: Duration) -> bool {
    let began = Instant::now();
    while saving() {
        if began.elapsed() >= patience {
            return false;
        }
        std::thread::sleep(LOOK);
    }
    true
}

/// In place of the jump to the routine that puts the title aside.
extern "system" fn aside(context: usize) {
    let base = SAVE_BASE.load(Ordering::Relaxed);
    // SAFETY: two aligned numbers of the title's, which the code compared reads
    // the same way and without a lock.
    let now = |at: usize| unsafe { &*((base + at) as *const AtomicU32) }.load(Ordering::Acquire);
    if saving(now(STATE), now(WAITING)) {
        let done = wait(|| saving(now(STATE), now(WAITING)), PATIENCE);
        println!("title fault    a save was being made as the title was put aside: {}", if done { "finished first" } else { "still not done" });
    }
    // SAFETY: where the jump went, with what it went there with.
    unsafe { std::mem::transmute::<usize, extern "system" fn(usize)>(base + ASIDE)(context) }
}

/// A call in the place of a jump: drops the return address and jumps on.
fn jump_stub(hook: usize) -> [u8; 16] {
    // add rsp, 8; mov rax, hook; jmp rax
    let mut stub = [0x48, 0x83, 0xC4, 0x08, 0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0];
    stub[6..14].copy_from_slice(&(hook as u64).to_le_bytes());
    stub
}

// ---- Placing ----

fn wanted(var: &str) -> bool {
    !matches!(std::env::var(var).ok().as_deref().map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Compares all of `sites` with the image, before any is written.
///
/// # Safety
/// The image is mapped at `base` past every site.
#[cfg(windows)]
unsafe fn compare(base: usize, sites: &[&Site]) -> Result<(), String> {
    for site in sites {
        // SAFETY: inside the image, by the contract.
        if unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) } != site.bytes {
            return Err(format!("title+{:#x} is not as expected", site.at));
        }
    }
    Ok(())
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn missing_part(base: usize) -> Result<(), String> {
    use hayt_loader::detour::detour;
    // SAFETY: by contract.
    unsafe { compare(base, &[&HIT_AT, &PUT_OFF_AT, &PART_AT, &ASK_AT, &MAKER_LOAD]) }?;
    PART.store(base + PART_AT.at, Ordering::Relaxed);
    ASK.store(base + ASK_AT.at, Ordering::Relaxed);
    MAKER.store(base + MAKER_AT, Ordering::Relaxed);
    // SAFETY: two functions of this image, compared above, with the hooks'
    // signatures; whole instructions without a relative operand. Each is good
    // without the other.
    unsafe {
        detour(base + HIT_AT.at, &HIT_AT.bytes[..HIT_TAKES], &[], hit as *const () as usize, &HIT)
            .map_err(|e| e.to_string())?;
        detour(base + PUT_OFF_AT.at, &PUT_OFF_AT.bytes[..PUT_OFF_TAKES], &[], put_off as *const () as usize, &PUT_OFF)
            .map_err(|e| e.to_string())
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn bone_race(base: usize) -> Result<(), String> {
    use hayt_loader::detour::detour;
    // SAFETY: by contract.
    unsafe { compare(base, &[&FILLS, &UPDATE[0], &UPDATE[1]]) }?;
    // The list first: each is good without the others.
    for (site, ours, original) in [
        (&FILLS, fill as *const () as usize, &FILL),
        (&UPDATE[0], update::<0> as *const () as usize, &UPDATES[0]),
        (&UPDATE[1], update::<1> as *const () as usize, &UPDATES[1]),
    ] {
        // SAFETY: compared above; whole instructions, none with a relative operand.
        unsafe { detour(base + site.at, site.bytes, &[], ours, original) }.map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn many_doors(base: usize) -> Result<(), String> {
    let sites: Vec<&Site> = KNOWN.iter().chain(&PLACES).chain(&AROUND).collect();
    // SAFETY: by contract.
    unsafe { compare(base, &sites) }?;
    // The first alone changes nothing the title does.
    for (site, new) in PLACES.iter().zip(NEW) {
        // SAFETY: whole instructions of the same length, compared above.
        unsafe { hayt_loader::detour::patch(base + site.at, site.bytes, new) }.map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn light_cache(base: usize) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { compare(base, &[&RESET, &ASK_EMPTY, &FRAME, &ROW, &LEVELS, &STORES]) }?;
    LIGHT_BASE.store(base, Ordering::Relaxed);
    let (at, old) = last_five(&RESET);
    // SAFETY: a direct call and a store of this image, compared above; `make`
    // has the signature of the function called there.
    unsafe {
        hayt_loader::detour::call_site(base + at, &old, make as *const () as usize).map_err(|e| e.to_string())?;
        hayt_loader::detour::patch(base + ASK_EMPTY.at, ASK_EMPTY.bytes, &ASK_BEHIND).map_err(|e| e.to_string())
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn save_quit(base: usize) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { compare(base, &[&TOLD, &SAVING, &QUEUE]) }?;
    SAVE_BASE.store(base, Ordering::Relaxed);
    let (at, old) = last_five(&TOLD);
    // SAFETY: the tail jump of this image, compared above; the stub goes on to a
    // function of one argument, which `aside` has too.
    unsafe { hayt_loader::detour::call_stub(base + at, &old, &jump_stub(aside as *const () as usize)) }
        .map_err(|e| e.to_string())
}

/// Places the fixes in the image at `base` where the bytes they rely on match.
///
/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize) {
    type Place = unsafe fn(usize) -> Result<(), String>;
    let fixes: [(&str, &str, Place); 5] = [
        ("HAYT_HIT_FIX", "deadly hit without its part", missing_part),
        ("HAYT_BONE_RACE_FIX", "one worker per animated object", bone_race),
        ("HAYT_DOORS_FIX", "more than 255 doors in sight", many_doors),
        ("HAYT_LIGHT_CACHE_FIX", "light cache after a setting change", light_cache),
        ("HAYT_SAVE_QUIT_FIX", "save finished before quitting", save_quit),
    ];
    for (switch, what, place) in fixes {
        if !wanted(switch) {
            continue;
        }
        // SAFETY: the caller's promise.
        match unsafe { place(base) } {
            Ok(()) => println!("title fault    {what}: on"),
            Err(why) => println!("title fault    {what}: left out: {why}"),
        }
    }
}

#[cfg(not(windows))]
pub unsafe fn install(_base: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_branch_goes_where_the_title_does() {
        assert_eq!(branches(&RESET), MAKE);
        assert_eq!(last_five(&RESET).1[0], 0xE8);
        assert_eq!(last_five(&TOLD).1[0], 0xE9);
        // The reset asks in the byte its frame writes, ours in the one it reads.
        assert_eq!(names(ASK_EMPTY.at, ASK_EMPTY.bytes, 2, 1), names(FRAME.at, FRAME.bytes, 23, 0));
        assert_eq!(names(ASK_EMPTY.at, &ASK_BEHIND, 2, 1), names(FRAME.at, FRAME.bytes, 2, 0));
        for (site, new) in PLACES.iter().zip(NEW) {
            assert_eq!(site.bytes.len(), new.len());
        }
    }

    #[test]
    fn a_save_is_waited_for_and_not_for_ever() {
        assert!(saving(5, 0) && saving(6, 0) && saving(0, 1) && !saving(7, 0));
        let seen = std::cell::Cell::new(2_u32);
        assert!(wait(|| seen.replace(seen.get().saturating_sub(1)) > 0, Duration::from_secs(5)));
        assert!(!wait(|| true, Duration::from_millis(20)));
    }

    #[cfg(windows)]
    #[test]
    fn every_fix_goes_into_a_title_that_has_its_code() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
            VirtualFree,
        };
        const SIZE: usize = 0x0B00_0000;
        type Place = unsafe fn(usize) -> Result<(), String>;
        let all: [(Place, Vec<&Site>); 5] = [
            (missing_part, vec![&HIT_AT, &PUT_OFF_AT, &PART_AT, &ASK_AT, &MAKER_LOAD]),
            (bone_race, vec![&FILLS, &UPDATE[0], &UPDATE[1]]),
            (many_doors, KNOWN.iter().chain(&PLACES).chain(&AROUND).collect()),
            (light_cache, vec![&RESET, &ASK_EMPTY, &FRAME, &ROW, &LEVELS, &STORES]),
            (save_quit, vec![&TOLD, &SAVING, &QUEUE]),
        ];
        // SAFETY: address space of our own, the pages of the sites alone backed;
        // nothing in it is run.
        unsafe {
            for (place, sites) in all {
                let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) as usize;
                assert_ne!(base, 0);
                // Another build's bytes are refused.
                for site in &sites {
                    let page = VirtualAlloc(
                        (base + site.at) as *const _,
                        site.bytes.len(),
                        MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE,
                    );
                    assert!(!page.is_null());
                }
                assert!(place(base).is_err());
                for site in &sites {
                    std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), (base + site.at) as *mut u8, site.bytes.len());
                }
                place(base).unwrap();
                VirtualFree(base as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
