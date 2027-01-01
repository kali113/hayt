//! The layer between the lifted code's runtime (`hayt-rt`) and the native loader (`hayt-native-loader`) that these
//! tests need and that no crate provides: the guest caller, resume and fault hooks the loader's exception dispatcher
//! asks for, thunks for the host functions the fixtures import, and an import binder. What is under test stays the
//! product code: the lifter, the runtime, the loader and its `ntdll` functions.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, Once};

use hayt_native_loader::seh::context::{self, Context, ExceptionRecord};
use hayt_native_loader::seh::{self, api, unwind};
use hayt_native_loader::{ImportResolver, NativeImage, Provenance, Resolution, dll, guest, teb};
use hayt_pe::ImportSymbol;
use hayt_rt::{Binding, Cpu, Fault, reg};

/// Gives this thread's lifted code the loader's TEB (`gs:`: static TLS, last error) and guest stack.
pub fn attach_thread() {
    thread_local!(static ATTACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if ATTACHED.replace(true) {
        return;
    }
    let teb = teb::current();
    // SAFETY: the loader's TEB block holds the bounds of its guest stack, both live as long as the thread.
    unsafe {
        let hi = teb.add(teb::OFF_STACK_BASE).cast::<*mut u8>().read();
        let lo = teb.add(teb::OFF_STACK_LIMIT).cast::<*mut u8>().read();
        hayt_rt::thread_init(teb, lo, hi);
    }
}

unsafe fn enter(f: usize, args: &[u64]) -> u64 {
    attach_thread();
    hayt_rt::call_guest(f as u64, args, 0).0
}

unsafe fn resume(ctx: &Context, ret: u64) -> ! {
    let xmm: [[u8; 16]; 16] = std::array::from_fn(|i| *ctx.xmm(i));
    // SAFETY: the dispatcher's context: a landing pad or a function start of a live frame.
    unsafe { hayt_rt::resume(&ctx.gpr, &xmm, ctx.rip, ret) }
}

fn callback_frame(slot: u64) -> Option<guest::CallbackFrame> {
    hayt_rt::callback_frame(slot).map(|f| guest::CallbackFrame { gpr: f.gpr, xmm: f.xmm, rip: f.rip, rsp: f.rsp })
}

fn context_of(c: &Cpu, rip: u64) -> Context {
    let mut ctx = Context::zeroed();
    ctx.context_flags = context::CONTEXT_FULL;
    ctx.gpr = c.r;
    ctx.rip = rip;
    ctx.eflags = 0x202;
    ctx.set_mxcsr(0x1f80);
    for (i, x) in c.x.iter().enumerate() {
        *ctx.xmm_mut(i) = *x;
    }
    ctx
}

/// The guest address of the fault. `Cpu::rip` records it only in functions with landing pads; a fault in a function
/// without any is found from the host instruction, whose lifted function is named after its RVA (`f_1000`,
/// `fb_1000`). The unwinder then takes it at that function's start.
fn faulting_at(host_pc: u64, marked: u64) -> u64 {
    #[repr(C)]
    struct Symbol {
        file: *const c_char,
        base: usize,
        name: *const c_char,
        address: usize,
    }
    unsafe extern "C" {
        fn dladdr(address: *const c_void, info: *mut Symbol) -> i32;
    }
    let mut symbol = Symbol { file: std::ptr::null(), base: 0, name: std::ptr::null(), address: 0 };
    // SAFETY: a valid out pointer.
    if unsafe { dladdr(host_pc as *const c_void, &mut symbol) } == 0 || symbol.name.is_null() {
        return marked;
    }
    // SAFETY: a name of the loaded dylib.
    let name = unsafe { CStr::from_ptr(symbol.name) }.to_string_lossy();
    let Some(rva) = name.strip_prefix("f_").or_else(|| name.strip_prefix("fb_")) else {
        return marked;
    };
    let Ok(rva) = u32::from_str_radix(rva, 16) else {
        return marked;
    };
    // SAFETY: an entry of a mapped image's function table.
    let marked_here = unwind::lookup(marked as usize).is_some_and(|(_, f)| unsafe { (*f).begin } == rva);
    if marked_here { marked } else { hayt_rt::image_base() as u64 + u64::from(rva) }
}

/// A fault in lifted code becomes the exception Windows would raise for it.
unsafe extern "C" fn fault(f: *const Fault) {
    const SIGILL: u32 = 4;
    const SIGTRAP: u32 = 5;
    const SIGFPE: u32 = 8;
    // SAFETY: the runtime's record and the Cpu it names.
    let (f, cpu) = unsafe { (&*f, &*(*f).run) };
    let rip = faulting_at(f.pc, cpu.rip);
    let mut ctx = context_of(cpu, rip);
    let code = match f.signo {
        SIGFPE if f.code == 2 => context::EXCEPTION_INT_OVERFLOW,
        SIGFPE => context::EXCEPTION_INT_DIVIDE_BY_ZERO,
        SIGILL => context::EXCEPTION_ILLEGAL_INSTRUCTION,
        SIGTRAP => context::EXCEPTION_BREAKPOINT,
        _ => context::EXCEPTION_ACCESS_VIOLATION,
    };
    let mut rec = ExceptionRecord::new(code, 0, rip as usize);
    if code == context::EXCEPTION_ACCESS_VIOLATION {
        rec.number_parameters = 2;
        rec.information[0] = (f.esr >> 6 & 1) as usize; // write, not read
        rec.information[1] = f.addr as usize;
    }
    // SAFETY: both live on this thread's stack until it resumes.
    unsafe { seh::raise_record(&mut ctx, &mut rec) }
}

/// Installs the hooks. Needs a loaded runtime.
pub fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        guest::install(enter);
        guest::install_resume(resume);
        guest::install_callback_frame(callback_frame);
        hayt_rt::install_fault_hook(fault);
    });
}

/// `RaiseException`, from the guest's registers.
unsafe extern "C" fn raise_exception(c: *mut Cpu) {
    // SAFETY: the Cpu of the import call.
    let c = unsafe { &mut *c };
    let (code, flags, count, args) = (c.r[reg::RCX], c.r[reg::RDX], c.r[reg::R8], c.r[reg::R9]);
    // SAFETY: the guest's return address is on top of its stack.
    let ret = unsafe { (c.r[reg::RSP] as *const u64).read_unaligned() };
    let mut ctx = context_of(c, ret);
    ctx.gpr[reg::RSP] += 8;
    let mut rec = ExceptionRecord::new(code as u32, flags as u32 & context::EXCEPTION_NONCONTINUABLE, ret as usize);
    let count = if args == 0 { 0 } else { (count as usize).min(15) };
    rec.number_parameters = count as u32;
    for (i, slot) in rec.information.iter_mut().enumerate().take(count) {
        // SAFETY: the guest passes `count` arguments.
        *slot = unsafe { (args as *const usize).add(i).read_unaligned() };
    }
    // SAFETY: `ctx` describes the guest call being served.
    if unsafe { seh::raise_record_continuable(&mut ctx, &mut rec) } {
        c.r = ctx.gpr;
        c.r[reg::RSP] -= 8; // the runtime pops the return address
        c.x = std::array::from_fn(|i| *ctx.xmm(i));
    }
}

/// `RtlCaptureContext`: the caller's registers as they are after the call returns.
unsafe extern "C" fn capture_context(c: *mut Cpu) {
    // SAFETY: the Cpu of the import call; rcx is the guest's CONTEXT.
    unsafe {
        let c = &*c;
        let ret = (c.r[reg::RSP] as *const u64).read_unaligned();
        let mut ctx = context_of(c, ret);
        ctx.gpr[reg::RSP] += 8;
        (c.r[reg::RCX] as *mut Context).write_unaligned(ctx);
    }
}

extern "C" fn load_library_a(name: *const c_char) -> usize {
    // SAFETY: the guest's NUL-terminated name.
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let file = if name.contains('.') { name.into_owned() } else { format!("{name}.dll") };
    dll::find(&file).map_or(0, |d| d.image.base())
}

extern "C" fn get_proc_address(module: usize, name: *const c_char) -> usize {
    // SAFETY: the guest's NUL-terminated name.
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
    let symbol = ImportSymbol::Name { hint: 0, name };
    match dll::resolve_mapped_export(module, &symbol, &Host::default()) {
        Some(Resolution::Found { address, .. }) => address,
        _ => 0,
    }
}

extern "C" fn current_thread_id() -> u32 {
    hayt_platform::thread::current_id()
}

/// The host functions the fixtures import, and any the test adds, each behind a thunk of the runtime.
#[derive(Default)]
pub struct Host {
    extra: HashMap<&'static str, Binding>,
    thunks: Mutex<HashMap<String, usize>>,
}

impl Host {
    pub fn with(mut self, name: &'static str, binding: Binding) -> Self {
        self.extra.insert(name, binding);
        self
    }

    fn binding(&self, name: &str) -> Option<Binding> {
        let typed = |f: *const (), sig| Some(Binding::Typed(f as *const c_void, sig));
        if let Some(&b) = self.extra.get(name) {
            return Some(b);
        }
        match name {
            "__C_specific_handler" => typed(api::c_specific_handler as *const (), "iiii>w"),
            "AddVectoredExceptionHandler" => typed(api::add_vectored as *const (), "ii>i"),
            "RaiseException" => Some(Binding::Raw(raise_exception)),
            "RtlCaptureContext" => Some(Binding::Raw(capture_context)),
            "RtlLookupFunctionEntry" => typed(api::lookup_function_entry as *const (), "iii>i"),
            "RtlVirtualUnwind" => typed(api::virtual_unwind as *const (), "iiiiiiii>i"),
            "RtlUnwindEx" => typed(api::unwind_ex as *const (), "iiiiii>v"),
            "RtlRestoreContext" => typed(api::restore_context as *const (), "ii>v"),
            "RtlPcToFileHeader" => typed(api::pc_to_file_header as *const (), "ii>i"),
            "LoadLibraryA" => typed(load_library_a as *const (), "i>i"),
            "GetProcAddress" => typed(get_proc_address as *const (), "ii>i"),
            "GetCurrentThreadId" => typed(current_thread_id as *const (), ">w"),
            _ => None,
        }
    }
}

impl ImportResolver for Host {
    fn resolve(&self, _dll: &str, symbol: &ImportSymbol) -> Resolution {
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
        let Some(binding) = self.binding(name) else {
            return Resolution::Missing;
        };
        let mut thunks = self.thunks.lock().unwrap();
        let address = *thunks
            .entry(name.clone())
            .or_insert_with(|| hayt_rt::import_thunk(name, binding).expect("thunk") as usize);
        Resolution::Found { address, provenance: Provenance::Host }
    }
}

/// What happens to an import nobody serves.
#[derive(Clone, Copy, PartialEq)]
pub enum Unserved {
    Refuse,
    ReturnZero,
}

#[derive(Debug, Default)]
pub struct BindReport {
    pub host: usize,
    pub title: usize,
    /// `(dll, symbol)`.
    pub missing: Vec<(String, String)>,
}

extern "C" fn return_zero() -> u64 {
    0
}

/// Fills `image`'s import slots from `resolver`.
pub fn bind_imports(image: &NativeImage, resolver: &dyn ImportResolver, unserved: Unserved) -> BindReport {
    let mut report = BindReport::default();
    let mut slots = Vec::new();
    for module in &image.info().imports {
        for entry in &module.entries {
            let address = match resolver.resolve(&module.dll, &entry.symbol) {
                Resolution::Found { address, provenance } => {
                    match provenance {
                        Provenance::Title => report.title += 1,
                        _ => report.host += 1,
                    }
                    address
                }
                Resolution::Missing => {
                    let symbol = entry.symbol.to_string();
                    report.missing.push((module.dll.clone(), symbol.clone()));
                    if unserved == Unserved::Refuse {
                        continue;
                    }
                    let stub = Binding::Typed(return_zero as *const () as *const c_void, ">i");
                    hayt_rt::import_thunk(&symbol, stub).expect("stub") as usize
                }
            };
            slots.push((entry.iat_slot_rva, address));
        }
    }
    image.write_slots(&slots).expect("import slots");
    report
}
