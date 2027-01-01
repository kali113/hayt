//! A minimal native arm64 host for statically recompiled title code (`hayt-recomp`).
//!
//! The lifted C units plus the runtime (`rt_host.c`) are built into a dylib. This crate loads that dylib
//! into the current process, maps the PE image where the lifted code expects it (`IMG`), applies the base
//! relocations, writes an import thunk into every IAT slot, and runs exports natively on the calling
//! thread. There is no `gs:` segment and no calling-convention bridge: a lifted call through an
//! IAT slot lands in the runtime's dispatcher, which marshals the Windows x64 arguments out of the lifted
//! `Cpu` struct and calls an ordinary `extern "C"` Rust function. See `docs/recompiler.md`, "Native arm64 host".
//!
//! One host per process: the runtime keeps its state in the dylib's globals, and import functions reach
//! the callback entry point through [`call_guest`]. A process can hold several lifted images (the exe and the
//! DLLs it ships): build the runtime alone with `-DRT_MULTI`, each image as a dylib with `rt_unit.c`, and attach
//! each with [`attach_unit`]; with one dylib holding the runtime and the lifted code, [`attach_image`] is the call.

use std::alloc::{Layout, alloc_zeroed};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use anyhow::{Context, Result, bail};
use hayt_recomp::image::{Image, ImageId};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> i32;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
}

/// Mirror of the runtime's `Cpu` (rt.h): the architectural state lifted functions share.
#[repr(C)]
#[derive(Clone)]
pub struct Cpu {
    pub r: [u64; 16],
    pub x: [[u8; 16]; 16],
    pub xh: [[u8; 16]; 16],
    /// What `gs:` addresses: the thread's TEB.
    pub gs_base: u64,
    /// The guest address of the last instruction that may fault, in functions with landing pads.
    pub rip: u64,
}

/// Index of a general register in `Cpu::r`.
pub mod reg {
    pub const RAX: usize = 0;
    pub const RCX: usize = 1;
    pub const RDX: usize = 2;
    pub const RSP: usize = 4;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
}

/// A lifted function, or a host function that stands in for one.
pub type Lifted = unsafe extern "C" fn(*mut Cpu);
type RtFn = Option<Lifted>;

/// Mirror of `RtEntry` (rt.h): a lifted function in its unit's dispatch table, which is sorted by `rva`.
#[repr(C)]
struct RtEntry {
    rva: u32,
    func: RtFn,
    pad: u32,
}

/// Mirror of `RtUnit` (rt.h).
#[repr(C)]
struct RtUnit {
    img: *const *mut u8,
    tab: *mut RtEntry,
    n: *const u32,
}

/// Mirror of `RtImport` (rt.h).
#[repr(C)]
struct RtImport {
    name: *const c_char,
    func: *const c_void,
    raw: RtFn,
    argc: u8,
    fmask: u16,
    smask: u16,
    ret: u8,
    bmask: u16,
    hmask: u16,
}

/// How an import is called.
#[derive(Clone, Copy)]
pub enum Binding {
    /// A native function with arguments by the native (AAPCS64) rules, described by a signature string:
    /// one letter per argument (`i` integer or pointer, `d` double, `f` float), then `>` and the result
    /// (`i` 64-bit, `w` 32-bit, `d`, `f`, `v` none). `"iid>d"` is `f64 (u64, u64, f64)`.
    Typed(*const c_void, &'static str),
    /// A function that takes the lifted `Cpu` and reads its own arguments.
    Raw(unsafe extern "C" fn(*mut Cpu)),
}

/// Maps well-known Windows DLL ordinal imports to their canonical export name.
pub fn ordinal_name(dll: &str, ord: u16) -> Option<&'static str> {
    let base = dll.to_ascii_lowercase();
    match (base.as_str(), ord) {
        ("ws2_32.dll", 1) => Some("accept"),
        ("ws2_32.dll", 2) => Some("bind"),
        ("ws2_32.dll", 3) => Some("closesocket"),
        ("ws2_32.dll", 4) => Some("connect"),
        ("ws2_32.dll", 6) => Some("getsockname"),
        ("ws2_32.dll", 7) => Some("getsockopt"),
        ("ws2_32.dll", 9) => Some("htons"),
        ("ws2_32.dll", 10) => Some("ioctlsocket"),
        ("ws2_32.dll", 11) => Some("inet_addr"),
        ("ws2_32.dll", 13) => Some("listen"),
        ("ws2_32.dll", 16) => Some("recv"),
        ("ws2_32.dll", 17) => Some("recvfrom"),
        ("ws2_32.dll", 18) => Some("select"),
        ("ws2_32.dll", 19) => Some("send"),
        ("ws2_32.dll", 20) => Some("sendto"),
        ("ws2_32.dll", 21) => Some("setsockopt"),
        ("ws2_32.dll", 22) => Some("shutdown"),
        ("ws2_32.dll", 23) => Some("socket"),
        ("ws2_32.dll", 52) => Some("gethostbyname"),
        ("ws2_32.dll", 57) => Some("gethostname"),
        ("ws2_32.dll", 111) => Some("WSAGetLastError"),
        ("ws2_32.dll", 115) => Some("WSAStartup"),
        ("ws2_32.dll", 151) => Some("__WSAFDIsSet"),
        ("gameinput.dll", 1) => Some("GameInputCreate"),
        _ => None,
    }
}

/// An import the host provides, by name (the DLL name is not checked in this prototype).
pub struct Import {
    pub name: &'static str,
    pub binding: Binding,
}

fn parse_sig(sig: &str) -> Result<(u8, u16, u16, u8, u16, u16)> {
    let (args, ret) = sig
        .split_once('>')
        .with_context(|| format!("signature {sig:?} has no `>`"))?;
    let (mut fmask, mut smask, mut bmask, mut hmask) = (0u16, 0u16, 0u16, 0u16);
    for (i, c) in args.chars().enumerate() {
        match c {
            'i' => {}
            'd' => fmask |= 1 << i,
            'f' => smask |= 1 << i,
            'b' => bmask |= 1 << i,
            'h' => hmask |= 1 << i,
            _ => bail!("bad argument letter {c:?} in {sig:?}"),
        }
    }
    let ret = match ret {
        "i" => 0,
        "w" => 1,
        "d" => 2,
        "f" => 3,
        "v" => 4,
        _ => bail!("bad result {ret:?} in {sig:?}"),
    };
    Ok((args.len() as u8, fmask, smask, ret, bmask, hmask))
}

/// Entry points of the runtime inside the dylib.
#[derive(Clone, Copy)]
struct Rt {
    ldmxcsr: unsafe extern "C" fn(u32),
    stmxcsr: unsafe extern "C" fn() -> u32,
    call_guest: CallGuest,
    resume_guest: Option<unsafe extern "C" fn(u64, *const u64) -> u64>,
    thread_init: ThreadInit,
    set_fallback: SetFallback,
    unresolved_count: UnresolvedCount,
    cpuid: Cpuid,
    bind: Bind,
    init: Init,
    cur_import: CurImport,
    fault_install: FaultInstall,
    resume: Resume,
    image_add: ImageAdd,
    image_of_pc: ImageOfPc,
    callback_context: CallbackContext,
    unresolved_caller: UnresolvedCount,
    dispatch: Dispatch,
    #[cfg(target_arch = "aarch64")]
    resolves: Resolves,
    #[cfg(target_arch = "aarch64")]
    dispatch_from_fallback: Dispatch,
    #[cfg(target_arch = "aarch64")]
    guest_mode: unsafe extern "C" fn(i32),
}
#[cfg(target_arch = "aarch64")]
type Resolves = unsafe extern "C" fn(u64) -> i32;
type Dispatch = unsafe extern "C" fn(*mut Cpu, u64);
type ImageAdd = unsafe extern "C" fn(*mut u8, u64, *const c_void);
type ImageOfPc = unsafe extern "C" fn(u64) -> u64;
type FaultInstall = unsafe extern "C" fn(unsafe extern "C" fn(*const Fault));
type Resume = unsafe extern "C" fn(*const u64, *const [u8; 16], u64, u64) -> !;
type CallbackContext = unsafe extern "C" fn(u64, *mut Cpu, *mut u64, *mut u64) -> i32;
type Init = unsafe extern "C" fn(*mut u8, u64);
type CurImport = unsafe extern "C" fn() -> *const c_char;
type Bind = unsafe extern "C" fn(*const RtImport) -> u64;
type CallGuest = unsafe extern "C" fn(u64, *const u64, u32, u32, *mut u64) -> u64;
type ThreadInit = unsafe extern "C" fn(*mut u8, *mut u8, *mut u8);
type SetFallback = unsafe extern "C" fn(unsafe extern "C" fn(*mut Cpu, u64));
type UnresolvedCount = unsafe extern "C" fn() -> u64;
type Cpuid = unsafe extern "C" fn(u32, u32, *mut u32, *mut u32, *mut u32, *mut u32);

static RT: OnceLock<Rt> = OnceLock::new();

/// Calls a lifted guest function (a callback pointer the title gave us) with Windows x64 arguments; bit `i`
/// of `fmask` says argument `i` is a double given as its bit pattern. Returns `rax` and the low qword of `xmm0`.
/// Usable from import functions: the call runs below the lifted frame that called the import.
pub fn call_guest(target: u64, args: &[u64], fmask: u32) -> (u64, u64) {
    let rt = RT.get().expect("no host loaded");
    let mut x0 = 0u64;
    // SAFETY: `target` is a guest function address; the runtime resolves it or reports it unresolved.
    let rax = unsafe { (rt.call_guest)(target, args.as_ptr(), args.len() as u32, fmask, &mut x0) };
    (rax, x0)
}

/// [`Host::set_fallback`] for the runtime [`open`] loaded.
pub fn set_fallback(f: unsafe extern "C" fn(*mut Cpu, u64)) -> Result<()> {
    let rt = RT.get().context("no host loaded")?;
    // SAFETY: f has the RtFallback signature.
    unsafe { (rt.set_fallback)(f) };
    Ok(())
}

/// In the fallback: the guest address of the lifted function the unresolved dispatch returns into (for a jump, the
/// caller of the function that jumped), or 0.
pub fn unresolved_caller() -> u64 {
    // SAFETY: a plain query of the runtime's thread-local state.
    RT.get().map_or(0, |rt| unsafe { (rt.unresolved_caller)() })
}

/// For the fallback: runs title code the lifter has no function for, translated on the spot (`hayt_recomp::jit`).
/// `None` if `target` is not in an executable section of an attached image; `Err` says what the translation cannot do.
///
/// # Safety
/// `cpu` and `target` are what the runtime gave the fallback.
#[cfg(target_arch = "aarch64")]
pub unsafe fn run_missed(cpu: *mut Cpu, target: u64) -> Option<Result<(), String>> {
    use hayt_recomp::jit;
    const _: () = assert!(
        std::mem::size_of::<Cpu>() == jit::CPU_SIZE
            && std::mem::offset_of!(Cpu, x) == jit::CPU_X as usize
            && std::mem::offset_of!(Cpu, xh) == jit::CPU_XH as usize
            && std::mem::offset_of!(Cpu, gs_base) == jit::CPU_GS_BASE as usize
    );
    fn resolves(target: u64) -> bool {
        // SAFETY: a plain query.
        RT.get().is_some_and(|rt| unsafe { (rt.resolves)(target) } != 0)
    }
    unsafe fn dispatch(cpu: *mut c_void, target: u64) {
        let rt = RT.get().expect("no host loaded");
        // SAFETY: forwarded.
        unsafe { (rt.dispatch_from_fallback)(cpu.cast(), target) };
    }
    static JIT: OnceLock<jit::run::Jit> = OnceLock::new();
    code_at(target)?;
    let (ldmxcsr, stmxcsr) = RT.get().map(|rt| (rt.ldmxcsr, rt.stmxcsr))?;
    let jit = JIT.get_or_init(|| {
        jit::run::Jit::new(jit::run::Runtime { resolves, dispatch, code_at, ldmxcsr, stmxcsr })
    });
    let guest_mode = RT.get()?.guest_mode;
    // SAFETY: forwarded; the switches of the floating-point mode go around title code, on its thread.
    unsafe {
        guest_mode(1);
        let done = jit.run(cpu.cast(), target);
        guest_mode(0);
        Some(done)
    }
}

/// The executable section of an attached image that holds `addr`: its start and length.
#[cfg(target_arch = "aarch64")]
fn code_at(addr: u64) -> Option<(u64, usize)> {
    let base = image_containing(addr)?;
    // SAFETY: an attached image is mapped with its headers in front and stays so; the offsets are the PE format's.
    unsafe {
        let u16_at = |at: usize| ((base + at) as *const u16).read_unaligned();
        let u32_at = |at: usize| ((base + at) as *const u32).read_unaligned();
        if u16_at(0) != 0x5a4d {
            return None;
        }
        let pe = u32_at(0x3c) as usize;
        let table = pe + 24 + u16_at(pe + 20) as usize;
        (0..u16_at(pe + 6) as usize).map(|i| table + 40 * i).find_map(|s| {
            let (len, rva, flags) = (u32_at(s + 8) as usize, u32_at(s + 12) as usize, u32_at(s + 36));
            let start = (base + rva) as u64;
            (flags & 0x2000_0000 != 0 && (start..start + len as u64).contains(&addr)).then_some((start, len))
        })
    }
}

static IMAGE: AtomicUsize = AtomicUsize::new(0);
/// Every attached image, `(base, end)`; the first is the main one.
static RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

fn note_image(base: usize, len: usize) {
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    if ranges.is_empty() {
        IMAGE.store(base, Ordering::Release);
    }
    ranges.push((base, base + len));
}

/// Whether an image is loaded: until then there is no guest to hand a function or an object to.
pub fn is_loaded() -> bool {
    IMAGE.load(Ordering::Acquire) != 0
}

/// Where the first image (the main one) is (0 before one is attached).
pub fn image_base() -> usize {
    IMAGE.load(Ordering::Acquire)
}

/// Returns the base address of the mapped guest image containing `addr`, if any.
pub fn image_containing(addr: u64) -> Option<usize> {
    let a = addr as usize;
    RANGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|&&(b, e)| (b..e).contains(&a))
        .map(|&(b, _)| b)
}

/// Whether `addr` is inside an attached guest image: a callback pointer there is lifted code and must be
/// called through [`call_guest`]; any other address is a function of ours.
pub fn contains(addr: u64) -> bool {
    let addr = addr as usize;
    RANGES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(b, e)| (b..e).contains(&addr))
}

/// The base of the attached image whose lifted code holds the host instruction `pc`.
pub fn image_of_pc(pc: u64) -> Option<usize> {
    let rt = RT.get()?;
    // SAFETY: plain lookup.
    match unsafe { (rt.image_of_pc)(pc) } {
        0 => None,
        base => Some(base as usize),
    }
}

/// The runtime's thunk for a host function: the address lifted code calls (through an IAT slot, or from a
/// pointer the title got from `GetProcAddress` or a method table). Needs a loaded host.
pub fn import_thunk(name: &str, binding: Binding) -> Result<u64> {
    let rt = RT.get().context("no host loaded")?;
    let cname = CString::new(name)?;
    let (func, raw, sig) = match binding {
        Binding::Typed(f, s) => (f, None, parse_sig(s)?),
        Binding::Raw(f) => (std::ptr::null(), Some(f), (0, 0, 0, 4, 0, 0)),
    };
    let desc = RtImport {
        name: cname.as_ptr(),
        func,
        raw,
        argc: sig.0,
        fmask: sig.1,
        smask: sig.2,
        ret: sig.3,
        bmask: sig.4,
        hmask: sig.5,
    };
    // SAFETY: desc is valid for the call; the runtime copies it and the name.
    Ok(unsafe { (rt.bind)(&desc) })
}

/// Gives the calling thread its TEB and guest stack (`stack_lo..stack_hi`): what `gs:` reads in lifted code.
/// A thread that never calls it gets a private TEB on its first guest call. Needs a loaded host.
///
/// # Safety
/// `teb` is a TEB block (self pointer at 0x30) and `stack_lo..stack_hi` a stack, both outliving the thread's
/// guest calls.
pub unsafe fn thread_init(teb: *mut u8, stack_lo: *mut u8, stack_hi: *mut u8) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.thread_init)(teb, stack_lo, stack_hi) };
}

/// A mapped image with its runtime.
pub struct Host {
    rt: Rt,
    img: *mut u8,
    size: usize,
    exports: HashMap<String, u32>,
    /// Entry points `(base, entry_rva)` of attached side-by-side DLLs for `DLL_PROCESS_ATTACH`.
    dll_entries: Vec<(u64, u32)>,
    /// The thread environment block the calling thread's `gs:` accesses read.
    pub teb: *mut u8,
}

/// Loads `dylib` (lifted units and runtime, built by the caller) into the process and finds the runtime's
/// entry points. Once per process; the image is attached separately ([`attach_image`]).
pub fn open(dylib: &Path) -> Result<()> {
    let path = CString::new(dylib.to_str().context("dylib path")?)?;
    // SAFETY: plain dlopen of a library we just built.
    // RTLD_NOW | RTLD_GLOBAL: lifted images built as dylibs of their own bind the runtime's symbols from here.
    let lib = unsafe { dlopen(path.as_ptr(), 2 | 8) };
    if lib.is_null() {
        // SAFETY: dlerror returns a NUL-terminated string after a failed dlopen.
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        bail!("dlopen {}: {}", dylib.display(), e.to_string_lossy());
    }
    // SAFETY (for every use): each symbol is declared with exactly this signature in rt.h, and a function
    // pointer is the size of the `*mut c_void` dlsym returns.
    let sym = |n: &str| -> Result<*mut c_void> {
        let c = CString::new(n)?;
        // SAFETY: lib is a live handle.
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            bail!("{n} not found in {}", dylib.display());
        }
        Ok(p)
    };
    // SAFETY: see above.
    let rt = unsafe {
        Rt {
            ldmxcsr: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32)>(sym("rt_ldmxcsr")?),
            stmxcsr: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(sym("rt_stmxcsr")?),
            call_guest: std::mem::transmute::<*mut c_void, CallGuest>(sym("rt_call_guest")?),
            resume_guest: sym("rt_resume_guest")
                .ok()
                .map(|p| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64, *const u64) -> u64>(p)),
            thread_init: std::mem::transmute::<*mut c_void, ThreadInit>(sym("rt_thread_init")?),
            set_fallback: std::mem::transmute::<*mut c_void, SetFallback>(sym("rt_set_fallback")?),
            unresolved_count: std::mem::transmute::<*mut c_void, UnresolvedCount>(sym(
                "rt_unresolved_count",
            )?),
            cpuid: std::mem::transmute::<*mut c_void, Cpuid>(sym("rt_cpuid")?),
            bind: std::mem::transmute::<*mut c_void, Bind>(sym("rt_import_bind")?),
            init: std::mem::transmute::<*mut c_void, Init>(sym("rt_init")?),
            cur_import: std::mem::transmute::<*mut c_void, CurImport>(sym("rt_current_import")?),
            fault_install: std::mem::transmute::<*mut c_void, FaultInstall>(sym(
                "rt_fault_install",
            )?),
            resume: std::mem::transmute::<*mut c_void, Resume>(sym("rt_resume")?),
            image_add: std::mem::transmute::<*mut c_void, ImageAdd>(sym("rt_image_add")?),
            image_of_pc: std::mem::transmute::<*mut c_void, ImageOfPc>(sym("rt_image_of_pc")?),
            callback_context: std::mem::transmute::<*mut c_void, CallbackContext>(sym(
                "rt_callback_context",
            )?),
            unresolved_caller: std::mem::transmute::<*mut c_void, UnresolvedCount>(sym(
                "rt_unresolved_caller",
            )?),
            dispatch: std::mem::transmute::<*mut c_void, Dispatch>(sym("rt_dispatch")?),
            #[cfg(target_arch = "aarch64")]
            resolves: std::mem::transmute::<*mut c_void, Resolves>(sym("rt_resolves")?),
            #[cfg(target_arch = "aarch64")]
            dispatch_from_fallback: std::mem::transmute::<*mut c_void, Dispatch>(sym(
                "rt_dispatch_from_fallback",
            )?),
            #[cfg(target_arch = "aarch64")]
            guest_mode: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i32)>(sym(
                "rt_guest_mode",
            )?),
        }
    };
    if RT.set(rt).is_err() {
        bail!("a host is already loaded in this process");
    }
    Ok(())
}

/// Tells the runtime where the image is (`base`, `len` bytes, relocations applied: what
/// `NativeImage::map` leaves) and builds its dispatch table. After it, guest calls and import thunks work.
///
/// # Safety
/// `base..base+len` is the mapped image the lifted code was made from, and stays mapped.
pub unsafe fn attach_image(base: *mut u8, len: usize) -> Result<()> {
    let rt = RT.get().context("no host loaded")?;
    // SAFETY: forwarded.
    unsafe { (rt.init)(base, len as u64) };
    note_image(base as usize, len);
    Ok(())
}

/// Attaches one more lifted image, built as a dylib of its own (`rt_unit.c`, the runtime built with `-DRT_MULTI`):
/// loads `unit`, registers its dispatch table for the image mapped at `base`, and from then on a call or a jump to
/// any of its functions, from any image, finds it. Once per image, in any order; the first is the main image.
/// Fails, attaching nothing, if the unit was lifted from another build of the image (its `rt_image_id` does not match
/// the headers at `base`) or by a lifter that did not record one: a stale lift would run the wrong code.
///
/// # Safety
/// `base..base+len` is a mapped PE image (headers at `base`, relocations applied), and stays mapped.
pub unsafe fn attach_unit(unit: &Path, base: *mut u8, len: usize) -> Result<()> {
    let rt = RT.get().context("no host loaded")?;
    let lib = load_unit(unit)?;
    // SAFETY: lib is a live handle; base..base+len is a mapped image.
    if let Err(e) = unsafe { check_image_id(lib, base, len) } {
        // SAFETY: lib is a live handle, and nothing of the unit has been used.
        unsafe { dlclose(lib) };
        return Err(e.context(format!("cannot attach {}", unit.display())));
    }
    let record = unit_record(lib, unit)?;
    // SAFETY: `rt_unit` is the RtUnit record of rt_unit.c.
    unsafe { (rt.image_add)(base, len as u64, record.cast()) };
    note_image(base as usize, len);
    Ok(())
}

fn load_unit(unit: &Path) -> Result<*mut c_void> {
    let path = CString::new(unit.to_str().context("unit path")?)?;
    // SAFETY: plain dlopen of a library we just built; local, so its function names stay its own.
    let lib = unsafe { dlopen(path.as_ptr(), 2 | 4) };
    if lib.is_null() {
        // SAFETY: dlerror returns a NUL-terminated string after a failed dlopen.
        let e = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        bail!("dlopen {}: {}", unit.display(), e.to_string_lossy());
    }
    Ok(lib)
}

fn unit_record(lib: *mut c_void, unit: &Path) -> Result<*const RtUnit> {
    // SAFETY: lib is a live handle.
    let record = unsafe { dlsym(lib, c"rt_unit".as_ptr()) };
    if record.is_null() {
        bail!(
            "rt_unit not found in {} (built without rt_unit.c?)",
            unit.display()
        );
    }
    Ok(record.cast())
}

/// The dispatch table entry of the lifted function at `rva` in `unit`, which is never unloaded.
fn entry(unit: &Path, rva: u32) -> Result<*mut RtEntry> {
    // SAFETY: the record and the table it names are data of a loaded unit.
    let table = unsafe {
        let record = &*unit_record(load_unit(unit)?, unit)?;
        std::ptr::slice_from_raw_parts_mut(record.tab, *record.n as usize)
    };
    // SAFETY: as above; nothing writes the table meanwhile.
    let i = unsafe { &*table }.binary_search_by_key(&rva, |e| e.rva);
    let i = i.ok().with_context(|| format!("no lifted function at {rva:#x} in {}", unit.display()))?;
    // SAFETY: i is in the table.
    Ok(unsafe { table.cast::<RtEntry>().add(i) })
}

/// Whether `unit` has a lifted function that starts at `rva`: a guest call to any other address ends the program.
pub fn is_lifted(unit: &Path, rva: u32) -> bool {
    entry(unit, rva).is_ok()
}

/// Puts `f` in the place of the lifted function at `rva` of `unit` and returns that function, which `f` ends by running.
/// Before [`attach_unit`], which reads the table. Seen are the calls by pointer; one whose target the lifter knew goes
/// straight to the lifted function.
pub fn replace(unit: &Path, rva: u32, f: Lifted) -> Result<Lifted> {
    const PAGE: usize = 0x4000;
    let entry = entry(unit, rva)?;
    // SAFETY: the entry is live data of the unit; its page is made writable first (the table is constant data).
    unsafe {
        let slot = &raw mut (*entry).func;
        let page = (slot as usize & !(PAGE - 1)) as *mut c_void;
        if mprotect(page, PAGE, 1 | 2) != 0 {
            bail!("mprotect of the dispatch table: {}", std::io::Error::last_os_error());
        }
        (*slot).replace(f).context("an empty dispatch table entry")
    }
}

/// Runs the host function behind `thunk` ([`import_thunk`]) as if the title had called it where it called the function that
/// [`replace`] put a host function in the place of: [`call_guest`] works below the title's live frame then. The registers
/// are afterwards what they were.
///
/// # Safety
/// `c` is what the host function was entered with, and it has not run the lifted function yet.
pub unsafe fn call_aside(c: *mut Cpu, thunk: u64) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: the caller's Cpu; the runtime takes the return address off the stack again.
    unsafe {
        let before = (*c).clone();
        (*c).r[reg::RSP] -= 8;
        (rt.dispatch)(c, thunk);
        *c = before;
    }
}

/// The attached unit's `rt_told`, which its descriptor stores mark by, if it was lifted with any such store.
pub fn told_cells(unit: &Path) -> Option<*mut c_void> {
    let path = CString::new(unit.to_str()?).ok()?;
    // SAFETY: RTLD_LAZY | RTLD_NOLOAD finds the unit `attach_unit` loaded and runs nothing. The handle is kept, so the
    // cells stay.
    let lib = unsafe { dlopen(path.as_ptr(), 1 | 0x10) };
    if lib.is_null() {
        return None;
    }
    // SAFETY: lib is a live handle.
    let cells = unsafe { dlsym(lib, c"rt_told".as_ptr()) };
    (!cells.is_null()).then_some(cells)
}

/// Checks that the unit `lib` was lifted from the image mapped at `base`: its `rt_image_id` against
/// the image's headers.
///
/// # Safety
/// `lib` is a live dlopen handle; `base..base+len` is a mapped image, readable.
unsafe fn check_image_id(lib: *mut c_void, base: *const u8, len: usize) -> Result<()> {
    // SAFETY: lib is a live handle.
    let id = unsafe { dlsym(lib, c"rt_image_id".as_ptr()) };
    if id.is_null() {
        bail!("the unit has no rt_image_id: it was lifted before units recorded their image; lift it again");
    }
    // SAFETY: `rt_image_id` is an RtImageId, the C layout of ImageId.
    let lifted = unsafe { id.cast::<ImageId>().read() };
    // The headers: the start, for `SizeOfHeaders`, then all of them, within the mapping.
    // SAFETY: the caller's mapping holds `len` readable bytes at base.
    let start = unsafe { std::slice::from_raw_parts(base, len.min(0x1000)) };
    let mapped = ImageId::size_of_headers(start)
        .filter(|&n| n <= len)
        // SAFETY: as above, `n <= len`.
        .and_then(|n| ImageId::of_headers(unsafe { std::slice::from_raw_parts(base, n) }))
        .context("the mapped image has no PE32+ headers")?;
    if lifted != mapped {
        bail!(
            "the unit was lifted from another build of the image (lifted: timestamp {:#x}, size {:#x}, header hash \
             {:#x}; mapped: {:#x}, {:#x}, {:#x}); lift it again",
            lifted.timestamp,
            lifted.size_of_image,
            lifted.header_hash,
            mapped.timestamp,
            mapped.size_of_image,
            mapped.header_hash
        );
    }
    Ok(())
}

/// A fault in lifted code, as the runtime's signal handler saw it (`RtFault`).
#[repr(C)]
pub struct Fault {
    pub signo: u32,
    pub code: u32,
    /// `ESR_EL1`: the syndrome (class in bits 26..32, write-not-read in bit 6 of a data abort).
    pub esr: u32,
    /// The host instruction that faulted, and the address it touched.
    pub pc: u64,
    pub addr: u64,
    /// The Cpu lifted code was running on: its state as of the last spill.
    pub run: *mut Cpu,
}

/// Has the runtime catch faults in lifted code (SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP) and run `hook` on the
/// faulting thread, below the fault. The hook must not return: it ends in [`resume`] or aborts. Needs a loaded host.
pub fn install_fault_hook(hook: unsafe extern "C" fn(*const Fault)) {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.fault_install)(hook) };
    // Vectored handlers (the GPU side's write guards) are asked before the hook.
    #[cfg(target_os = "macos")]
    hayt_platform::fault::take_precedence();
}

/// Continues lifted code at `rip`: the innermost handler frame above `gpr[4]` (rsp) gets the registers (`gpr` in
/// Windows CONTEXT order, `xmm0..15`) and runs on from there, dropping the host frames of everything below it.
/// `rip` is a landing pad (or, in a function that has some, the address of an instruction that can fault) of the
/// frame's function; or the start of a function, which the frame's function then calls with `ret` as the return
/// address (what an unwind to a target that is a function does). Does not return.
///
/// # Safety
/// `rip` is one of those, in a lifted function with a live frame above `gpr[4]` on this thread.
pub unsafe fn resume(gpr: &[u64; 16], xmm: &[[u8; 16]; 16], rip: u64, ret: u64) -> ! {
    let rt = RT.get().expect("no host loaded");
    // SAFETY: forwarded.
    unsafe { (rt.resume)(gpr.as_ptr(), xmm.as_ptr(), rip, ret) }
}

/// The guest frame a callback was made from: where an unwind that reaches the bottom of the callback (a zero return
/// address at `slot`, which is the stack pointer before it is popped) continues. `None` if the callback was not
/// made from guest code (the bottom of the thread).
pub struct CallbackFrame {
    pub gpr: [u64; 16],
    pub xmm: [[u8; 16]; 16],
    /// The return address of the host call (in the guest frame that made it) and the stack pointer after it.
    pub rip: u64,
    pub rsp: u64,
}

pub fn callback_frame(slot: u64) -> Option<CallbackFrame> {
    let rt = RT.get()?;
    // SAFETY: Cpu is plain data.
    let mut cpu: Cpu = unsafe { std::mem::zeroed() };
    let (mut rip, mut rsp) = (0u64, 0u64);
    // SAFETY: valid out pointers.
    (unsafe { (rt.callback_context)(slot, &mut cpu, &mut rip, &mut rsp) } != 0).then_some(
        CallbackFrame {
            gpr: cpu.r,
            xmm: cpu.x,
            rip,
            rsp,
        },
    )
}

/// Name of the import the calling thread's lifted code is inside (the runtime's `rt_current_import`), for a
/// `Binding::Raw` function shared by several imports. `None` outside an import.
pub fn current_import() -> Option<String> {
    let rt = RT.get()?;
    // SAFETY: returns a NUL-terminated name owned by the runtime, or null.
    let p = unsafe { (rt.cur_import)() };
    (!p.is_null()).then(|| {
        // SAFETY: `p` is a non-null, NUL-terminated name owned by the runtime.
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    })
}

/// Resumes guest execution at `target` with all 16 GPRs restored from `gprs`
/// (used by `RtlUnwindEx` to transfer control to a `catch` / `__except` landing pad).
pub fn resume_guest(target: u64, gprs: &[u64; 16]) -> u64 {
    let rt = RT.get().expect("no host loaded");
    if let Some(f) = rt.resume_guest {
        // SAFETY: `gprs` is a valid 16-element slice; `target` is a guest landing pad.
        unsafe { f(target, gprs.as_ptr()) }
    } else {
        call_guest(target, &[gprs[1], gprs[2], gprs[8], gprs[9]], 0).0
    }
}

/// Maps a PE32+ image into 16 KiB-aligned memory and applies DIR64 relocations.
fn map_pe(pe: &[u8]) -> Result<(Image<'_>, *mut u8, usize)> {
    let image = Image::parse(pe)?;
    let size = (image.info.size_of_image as usize).next_multiple_of(0x4000);
    // SAFETY: non-zero size, 16 KiB alignment (the arm64 page size).
    let img = unsafe { alloc_zeroed(Layout::from_size_align(size, 0x4000)?) };
    if img.is_null() {
        bail!("cannot allocate {size} bytes for the image");
    }
    let hdr_len = image
        .info
        .sections
        .iter()
        .map(|s| s.rva as usize)
        .min()
        .unwrap_or(0)
        .min(pe.len())
        .min(size);
    if hdr_len > 0 {
        // SAFETY: headers sit at offset 0 and precede the first section.
        unsafe { std::ptr::copy_nonoverlapping(pe.as_ptr(), img, hdr_len) };
    }
    for s in &image.info.sections {
        let raw = pe
            .get(s.file_offset as usize..(s.file_offset + s.file_size) as usize)
            .context("section outside the file")?;
        // SAFETY: the section lies inside size_of_image.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), img.add(s.rva as usize), raw.len())
        };
    }
    let delta = (img as u64).wrapping_sub(image.info.image_base);
    for rva in image.dir64_relocs() {
        // SAFETY: a relocation slot inside the image.
        unsafe {
            let p = img.add(rva as usize).cast::<u64>();
            p.write_unaligned(p.read_unaligned().wrapping_add(delta));
        }
    }
    Ok((image, img, size))
}

impl Host {
    /// Loads a `-DRT_MULTI` runtime dylib, maps the main PE + its unit dylib, maps & attaches
    /// any side-by-side DLLs, and resolves imports across attached DLL exports and host `imports`.
    pub fn load_multi(
        rt_dylib: &Path,
        pe: &[u8],
        main_unit: &Path,
        extra_dlls: &[(String, Vec<u8>, std::path::PathBuf)],
        imports: &[Import],
    ) -> Result<Host> {
        open(rt_dylib)?;
        let rt = *RT.get().expect("just opened");
        let (image, img, size) = map_pe(pe)?;
        // SAFETY: img/size describe the mapping just made.
        unsafe { attach_unit(main_unit, img, size)? };

        let mut mapped_dlls: Vec<(String, Image, *mut u8, usize)> = Vec::new();
        let mut dll_by_name: HashMap<(String, String), u64> = HashMap::new();
        let mut dll_by_ord: HashMap<(String, u16), u64> = HashMap::new();
        for (dll_name, dll_bytes, unit_path) in extra_dlls {
            let (dimg, dptr, dsize) = map_pe(dll_bytes)?;
            // SAFETY: dptr/dsize describe the mapping just made.
            unsafe { attach_unit(unit_path, dptr, dsize)? };
            let key = dll_name.to_ascii_lowercase();
            for exp in &dimg.info.exports {
                if let Some(rva) = exp.rva {
                    let va = dptr as u64 + u64::from(rva);
                    if let Some(n) = &exp.name {
                        dll_by_name.insert((key.clone(), n.clone()), va);
                    }
                    dll_by_ord.insert((key.clone(), exp.ordinal), va);
                }
            }
            mapped_dlls.push((key, dimg, dptr, dsize));
        }

        let by_name: HashMap<&str, &Import> = imports.iter().map(|i| (i.name, i)).collect();
        let mut thunks: HashMap<String, u64> = HashMap::new();
        let mut missing = Vec::new();

        let mut bind_image = |im: &Image, base: *mut u8| -> Result<()> {
            for m in &im.info.imports {
                let dkey = m.dll.to_ascii_lowercase();
                for e in &m.entries {
                    let dll_target = match &e.symbol {
                        hayt_pe::ImportSymbol::Name { name, .. } => {
                            dll_by_name.get(&(dkey.clone(), name.clone())).copied()
                        }
                        hayt_pe::ImportSymbol::Ordinal(ord) => {
                            dll_by_ord.get(&(dkey.clone(), *ord)).copied()
                        }
                    };
                    let target = if let Some(va) = dll_target {
                        va
                    } else {
                        let sym = match &e.symbol {
                            hayt_pe::ImportSymbol::Name { name, .. } => name.as_str(),
                            hayt_pe::ImportSymbol::Ordinal(ord) => match ordinal_name(&m.dll, *ord) {
                                Some(n) => n,
                                None => {
                                    missing.push(format!("{}!{}", m.dll, e.symbol));
                                    continue;
                                }
                            },
                        };
                        let Some(imp) = by_name.get(sym) else {
                            missing.push(format!("{}!{sym}", m.dll));
                            continue;
                        };
                        if let Some(&t) = thunks.get(sym) {
                            t
                        } else {
                            let t = import_thunk(sym, imp.binding)?;
                            thunks.insert(sym.to_string(), t);
                            t
                        }
                    };
                    // SAFETY: IAT slot lies inside the mapped image.
                    unsafe {
                        base.add(e.iat_slot_rva as usize)
                            .cast::<u64>()
                            .write_unaligned(target)
                    };
                }
            }
            Ok(())
        };

        bind_image(&image, img)?;
        for (_, dimg, dptr, _) in &mapped_dlls {
            bind_image(dimg, *dptr)?;
        }
        if !missing.is_empty() {
            bail!("unbound imports: {}", missing.join(", "));
        }
        let dll_entries: Vec<(u64, u32)> = mapped_dlls
            .iter()
            .filter(|(_, dimg, _, _)| dimg.info.entry_rva != 0)
            .map(|(_, dimg, dptr, _)| (*dptr as u64, dimg.info.entry_rva))
            .collect();
        let exports = image
            .info
            .exports
            .iter()
            .filter_map(|e| Some((e.name.clone()?, e.rva?)))
            .collect();
        Ok(Host {
            rt,
            img,
            size,
            exports,
            dll_entries,
            teb: std::ptr::null_mut(),
        })
    }

    /// Loads `dylib` (lifted units and runtime, built by the caller), maps `pe` into it and binds `imports`.
    /// Fails if the image imports something not in `imports`.
    pub fn load(dylib: &Path, pe: &[u8], imports: &[Import]) -> Result<Host> {
        open(dylib)?;
        let rt = *RT.get().expect("just opened");
        // Map the image: PE headers + sections at their RVAs, then base relocations.
        let (image, img, size) = map_pe(pe)?;
        // SAFETY: img/size describe the mapping just made.
        unsafe { attach_image(img, size)? };

        // Imports: one runtime thunk per host function, written into the IAT slots.
        let by_name: HashMap<&str, &Import> = imports.iter().map(|i| (i.name, i)).collect();
        let mut thunks: HashMap<&str, u64> = HashMap::new();
        let mut missing = vec![];
        for m in &image.info.imports {
            for e in &m.entries {
                let name = match &e.symbol {
                    hayt_pe::ImportSymbol::Name { name, .. } => name.as_str(),
                    hayt_pe::ImportSymbol::Ordinal(ord) => {
                        match ordinal_name(&m.dll, *ord) {
                            Some(n) => n,
                            None => {
                                missing.push(format!("{}!{}", m.dll, e.symbol));
                                continue;
                            }
                        }
                    }
                };
                let Some(imp) = by_name.get(name) else {
                    missing.push(format!("{}!{name}", m.dll));
                    continue;
                };
                let thunk = match thunks.get(name) {
                    Some(t) => *t,
                    None => {
                        let t = import_thunk(name, imp.binding)?;
                        thunks.insert(name, t);
                        t
                    }
                };
                // SAFETY: the IAT slot lies inside the image.
                unsafe {
                    img.add(e.iat_slot_rva as usize)
                        .cast::<u64>()
                        .write_unaligned(thunk)
                };
            }
        }
        if !missing.is_empty() {
            bail!("unbound imports: {}", missing.join(", "));
        }
        let exports = image
            .info
            .exports
            .iter()
            .filter_map(|e| Some((e.name.clone()?, e.rva?)))
            .collect();
        let mut host = Host {
            rt,
            img,
            size,
            exports,
            dll_entries: Vec::new(),
            teb: std::ptr::null_mut(),
        };
        host.init_thread();
        Ok(host)
    }

    /// Gives the calling thread a TEB (self pointer at 0x30, stack bounds at 0x08/0x10) and a 1 MiB guest stack.
    /// The memory is leaked: a prototype has no thread teardown.
    pub fn init_thread(&mut self) {
        const STACK: usize = 1 << 20;
        // SAFETY: fresh zeroed allocations of non-zero size.
        let (teb, lo) = unsafe {
            (
                alloc_zeroed(Layout::from_size_align(0x2000, 0x1000).unwrap()),
                alloc_zeroed(Layout::from_size_align(STACK, 0x1000).unwrap()),
            )
        };
        // SAFETY: both allocations are large enough for these fields.
        unsafe {
            let hi = lo.add(STACK);
            teb.add(0x30).cast::<u64>().write(teb as u64);
            teb.add(0x08).cast::<u64>().write(hi as u64);
            teb.add(0x10).cast::<u64>().write(lo as u64);
            (self.rt.thread_init)(teb, lo, hi);
        }
        self.teb = teb;
    }

    /// Guest address of an export.
    pub fn export(&self, name: &str) -> Result<u64> {
        let rva = *self
            .exports
            .get(name)
            .with_context(|| format!("no export {name}"))?;
        Ok(self.img as u64 + rva as u64)
    }

    /// Calls an export with integer arguments; returns `rax`.
    pub fn call(&self, name: &str, args: &[u64]) -> Result<u64> {
        Ok(call_guest(self.export(name)?, args, 0).0)
    }

    /// Calls an export with floating-point arguments (bit `i` of `fmask`); returns `rax` and `xmm0`'s low qword.
    pub fn call_ex(&self, name: &str, args: &[u64], fmask: u32) -> Result<(u64, u64)> {
        Ok(call_guest(self.export(name)?, args, fmask))
    }

    /// Installs the handler for dispatch targets the lifter has no function for. It must behave like the
    /// callee: set `rax` and pop the return address (`rsp += 8`).
    pub fn set_fallback(&self, f: unsafe extern "C" fn(*mut Cpu, u64)) {
        // SAFETY: f has the RtFallback signature.
        unsafe { (self.rt.set_fallback)(f) };
    }

    pub fn unresolved_count(&self) -> u64 {
        // SAFETY: plain getter.
        unsafe { (self.rt.unresolved_count)() }
    }

    /// The runtime's CPUID answer.
    pub fn cpuid(&self, leaf: u32, sub: u32) -> [u32; 4] {
        let mut r = [0u32; 4];
        let [a, b, c, d] = &mut r;
        // SAFETY: four valid out pointers.
        unsafe { (self.rt.cpuid)(leaf, sub, a, b, c, d) };
        r
    }

    pub fn image(&self) -> (*mut u8, usize) {
        (self.img, self.size)
    }

    /// Calls `DllMain(base, DLL_PROCESS_ATTACH, 0)` on each attached side-by-side DLL in order.
    pub fn init_dlls(&self) {
        // Initialize dependencies before dependents (BFS discovered dependents first).
        for &(base, entry_rva) in self.dll_entries.iter().rev() {
            let entry = base.wrapping_add(u64::from(entry_rva));
            let _ = call_guest(entry, &[base, 1, 0], 0);
        }
    }
}
