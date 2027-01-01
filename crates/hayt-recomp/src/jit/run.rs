//! Maps and runs what [`super::translate`] makes (arm64 only).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, RwLock};

use super::{Ctx, decode, exit, translate};

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}
#[cfg(not(target_os = "macos"))]
unsafe extern "C" {
    fn __clear_cache(start: *mut c_void, end: *mut c_void);
}

/// What the translator needs from the runtime.
#[derive(Clone, Copy)]
pub struct Runtime {
    /// Whether the dispatcher knows the address (lifted code or an import).
    pub resolves: fn(u64) -> bool,
    /// Runs the function at an address on the given `Cpu`, as lifted code calls it.
    pub dispatch: unsafe fn(*mut c_void, u64),
    /// The executable memory holding an address: its start and length. It never changes or goes away.
    pub code_at: fn(u64) -> Option<(u64, usize)>,
    /// The runtime's `rt_ldmxcsr` and `rt_stmxcsr`, on the calling thread.
    pub ldmxcsr: unsafe extern "C" fn(u32),
    pub stmxcsr: unsafe extern "C" fn() -> u32,
}

#[derive(Clone, Copy)]
struct Entry {
    run: unsafe extern "C" fn(*mut Ctx),
    reads_flags: bool,
    passes_flags: bool,
}

/// Room for translated code. Address space only until it is used.
const AREA: usize = 64 << 20;

struct Area {
    base: *mut u32,
    used: usize,
}
// SAFETY: plain memory, written under the mutex that holds this.
unsafe impl Send for Area {}

pub struct Jit {
    rt: Runtime,
    entries: RwLock<HashMap<u64, Entry>>,
    area: Mutex<Option<Area>>,
}

impl Jit {
    pub fn new(rt: Runtime) -> Self {
        Jit { rt, entries: RwLock::new(HashMap::new()), area: Mutex::new(None) }
    }

    /// Runs the title's code at `target` until the function it is in returns, as a lifted function would. `Err` says
    /// what it stopped at; the guest state is that of the instruction before.
    ///
    /// # Safety
    /// `cpu` is the runtime's live `Cpu` on this thread, its stack pointer at the return address, and `target` is
    /// title code. The dispatcher may leave by `longjmp` (an exception), so nothing here owns anything meanwhile.
    pub unsafe fn run(&self, cpu: *mut c_void, target: u64) -> Result<(), String> {
        let mut ctx = Ctx { cpu, flags: 0, parity: 0, kind: 0, target: 0, next: 0 };
        let mut ip = target;
        // Lifted code keeps its flags to itself, and a call leaves none.
        let mut flags_known = false;
        loop {
            let e = self.entry(ip)?;
            if e.reads_flags && !flags_known {
                return Err(format!("the code at {ip:#x} needs flags from before it was entered"));
            }
            // SAFETY: words `translate` made for this address, and a live context.
            unsafe { (e.run)(&mut ctx) };
            match ctx.kind {
                exit::RET => return Ok(()),
                exit::CALL => {
                    // SAFETY: the return address is pushed; the callee pops it.
                    unsafe { (self.rt.dispatch)(cpu, ctx.target) };
                    ip = ctx.next;
                    flags_known = false;
                }
                exit::JUMP => {
                    if (self.rt.resolves)(ctx.target) || (self.rt.code_at)(ctx.target).is_none() {
                        // SAFETY: a tail call: the callee returns to our caller.
                        unsafe { (self.rt.dispatch)(cpu, ctx.target) };
                        return Ok(());
                    }
                    ip = ctx.target;
                    flags_known |= !e.passes_flags;
                }
                exit::LDMXCSR => {
                    // SAFETY: the instruction's operand, in guest memory; addresses are the host's.
                    unsafe { (self.rt.ldmxcsr)((ctx.target as *const u32).read_unaligned()) };
                    ip = ctx.next;
                    flags_known = true;
                }
                exit::STMXCSR => {
                    // SAFETY: as above.
                    unsafe { (ctx.target as *mut u32).write_unaligned((self.rt.stmxcsr)()) };
                    ip = ctx.next;
                    flags_known = true;
                }
                kind => return Err(self.describe(kind, ctx.target)),
            }
        }
    }

    fn code(&self, ip: u64) -> Option<(&'static [u8], u64)> {
        let (base, len) = (self.rt.code_at)(ip)?;
        // SAFETY: mapped for good, per `Runtime::code_at`.
        Some((unsafe { std::slice::from_raw_parts(base as *const u8, len) }, base))
    }

    fn describe(&self, kind: u64, ip: u64) -> String {
        let Some((code, base)) = self.code(ip) else {
            return format!("{ip:#x} is not executable title code");
        };
        let Some(i) = decode(code, base, ip) else {
            return format!("the bytes at {ip:#x} are no x86-64 instruction");
        };
        if kind == exit::DIVIDE {
            format!("`{i}` at {ip:#x} divides by zero, overflows or has a dividend over 64 bits")
        } else if kind == exit::SPLIT_LOCK {
            format!("the locked instruction `{i}` at {ip:#x} crosses a 16-byte line, which arm64 cannot do in one piece")
        } else {
            format!("the instruction `{i}` at {ip:#x} is not supported by the run-time translator")
        }
    }

    fn entry(&self, ip: u64) -> Result<Entry, String> {
        if let Some(e) = self.entries.read().unwrap_or_else(|e| e.into_inner()).get(&ip) {
            return Ok(*e);
        }
        let (code, base) = self.code(ip).ok_or_else(|| self.describe(exit::UNSUPPORTED, ip))?;
        let region = translate(code, base, ip, &self.rt.resolves);
        let at = self.publish(&region.words)?;
        let e = Entry {
            // SAFETY: the words are a function of this type.
            run: unsafe { std::mem::transmute::<*const u32, unsafe extern "C" fn(*mut Ctx)>(at) },
            reads_flags: region.reads_flags,
            passes_flags: region.passes_flags,
        };
        // Two threads can translate the same code at once; both copies are good.
        self.entries.write().unwrap_or_else(|e| e.into_inner()).insert(ip, e);
        Ok(e)
    }

    fn publish(&self, words: &[u32]) -> Result<*const u32, String> {
        let mut area = self.area.lock().unwrap_or_else(|e| e.into_inner());
        if area.is_none() {
            // PROT_READ | WRITE | EXEC; MAP_PRIVATE | MAP_ANON, and MAP_JIT on macOS, where a thread either writes or
            // runs such memory.
            let flags = if cfg!(target_os = "macos") { 0x0002 | 0x1000 | 0x0800 } else { 0x0002 | 0x0020 };
            // SAFETY: a fresh anonymous mapping.
            let p = unsafe { mmap(std::ptr::null_mut(), AREA, 7, flags, -1, 0) };
            if p as isize == -1 {
                return Err(format!("no memory for translated code: {}", std::io::Error::last_os_error()));
            }
            *area = Some(Area { base: p.cast(), used: 0 });
        }
        let area = area.as_mut().expect("just mapped");
        if (area.used + words.len()) * 4 > AREA {
            return Err(format!("the {} MiB for translated code are full", AREA >> 20));
        }
        // SAFETY: inside the area, past everything other threads run, under the mutex; no translated code runs on this
        // thread between the two switches of its write protection.
        unsafe {
            let at = area.base.add(area.used);
            #[cfg(target_os = "macos")]
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(words.as_ptr(), at, words.len());
            #[cfg(target_os = "macos")]
            {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(at.cast(), words.len() * 4);
            }
            #[cfg(not(target_os = "macos"))]
            __clear_cache(at.cast(), at.add(words.len()).cast());
            area.used += words.len();
            Ok(at)
        }
    }
}
