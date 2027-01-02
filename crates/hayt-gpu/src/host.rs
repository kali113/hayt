//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap;
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::AtomicU32;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{ PCWSTR, w};



thread_local! {
    /// The thread holds the submission lock ([`Host::execute`] or
    /// [`Host::quiet`]).
    static HOLDS_SUBMISSIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The thread holds the submission lock while this lives.
struct Holding(bool);

impl Holding {
    fn enter() -> Self {
        Holding(HOLDS_SUBMISSIONS.with(|h| h.replace(true)))
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        HOLDS_SUBMISSIONS.with(|h| h.set(self.0));
    }
}

/// mac: whether this thread holds the submission lock.
pub(crate) fn holds_submissions() -> bool {
    HOLDS_SUBMISSIONS.with(std::cell::Cell::get)
}

/// mac: runs `f` on this thread as a holder of the submission lock if
/// `holds`: for a thread that works for one that holds it and waits for
/// that work (`crate::descriptor::pool`), so that [`Host::quiet`] does not
/// wait there for the lock its own caller holds.
pub(crate) fn as_holder<R>(holds: bool, f: impl FnOnce() -> R) -> R {
    let _holding = holds.then(Holding::enter);
    f()
}

pub(crate) mod unwaited;
/// mac: the copy-back on a thread of its own (`HAYT_LANDER`).
pub(crate) mod lander;
/// mac: several submissions in the air (`HAYT_LANDER=2`).
pub(crate) mod relay;
// mac (`HAYT_LANDER=2`): the present's copy sent behind the flights.
pub(crate) mod present_ahead;
// mac: `HAYT_COALESCE_PIECES`.
pub(crate) mod joined;
// mac: `HAYT_WIDENED_IN_PLACE`.
mod widened_in_place;
// mac: `HAYT_FREE_LOCKS=1`.
mod free_locks;



pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The direct queue; a new one replaces it when it stops running work
    /// ([`Host::lost`]).
    queue: Mutex<ID3D12CommandQueue>,
    pub(crate) depth_bounds_supported: bool,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    /// The list every submission ends with, made on first use ([`Mark`]).
    mark: OnceLock<Option<Mark>>,
    /// Extra marks for native calls before the final call of a split submission.
    split_marks: Mutex<Option<Vec<Mark>>>,
    /// mac: barrier lists put between segments of a piece joined across
    /// queues (`HAYT_COALESCE_PIECES`, [`joined`]).
    joined_barriers: Mutex<Vec<joined::BarrierList>>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// A ring of CPU-only views, for the CPU handles of unordered access
    /// clears, used as `rtvs`.
    cpu_views: ID3D12DescriptorHeap,
    cpu_view_size: u32,
    next_cpu_view: AtomicU32,
    /// With `HAYT_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on, and the mark's mapped
// buffers only used, under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// What shows that a submission ran: a list run last in every submission,
/// which copies the submission's number from upload memory into read-back
/// memory. Under D3DMetal, macOS ends a command buffer when the GPU locks up
/// on it (`kIOGPUCommandBufferCallbackErrorHang`: about 50 ms into a draw
/// whose every pixel runs long) or takes a page fault in it ("MMU
/// interrupt" in the gpuEvent report), and after some
/// of those the queue ignores everything submitted to it, presents included
/// (`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`), while its fence
/// still completes and the device is not removed. A
/// list after the ended one in the same submission does not run either.
/// `WriteBufferImmediate` writes nothing under D3DMetal 4.0 beta 3, so this
/// is a copy.
struct Mark {
    list: ID3D12GraphicsCommandList,
    _allocator: ID3D12CommandAllocator,
    _buffers: [ID3D12Resource; 2],
    /// The number the list copies (upload memory).
    number: *mut u64,
    /// Where it lands (read-back memory).
    seen: *const u64,
}







/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}




/// Diagnostics: our process's private commit and working set, bytes.
#[cfg(feature = "diagnostics")]
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.WorkingSetSize as u64)
}


/// Diagnostics, `HAYT_GPU_TIMING`: GPU time per kind of command and
/// pipeline (ms, commands) and lists' wall time against the sum of their
/// commands' (ms), since the last frame-rate line.
#[cfg(feature = "diagnostics")]
type GpuTimes = (std::collections::HashMap<String, (f64, u64)>, f64, f64);
#[cfg(feature = "diagnostics")]
static GPU_TIMES: Mutex<Option<GpuTimes>> = Mutex::new(None);

/// Adds a timed list's commands (from [`HostList::slowest`]) to [`GPU_TIMES`],
/// by the command's kind and pipeline: its note before the first ` | `,
/// without counts and addresses.
#[cfg(feature = "diagnostics")]
fn gpu_times(wall: Duration, commands: &[(f64, String)]) {
    let mut times = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let (by, wall_ms, sum) = times.get_or_insert_with(Default::default);
    *wall_ms += wall.as_secs_f64() * 1e3;
    for (ms, note) in commands {
        // "draw 3x1 [mesh 1f.., pixel 2e..] | ...": the kind and the pipeline.
        let head = note.split(" | ").next().unwrap_or_default();
        let kind = head.split(' ').next().unwrap_or_default();
        let key = match head.find('[') {
            Some(at) => format!("{kind} {}", &head[at..]),
            None => kind.to_owned(),
        };
        let e = by.entry(key).or_default();
        (e.0, e.1) = (e.0 + ms, e.1 + 1);
        *sum += ms;
    }
}

/// Logs [`GPU_TIMES`] per frame over `frames` frames: the 25 costliest.
#[cfg(feature = "diagnostics")]
fn log_gpu_times(frames: f64) {
    let Some((by, wall, sum)) = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    tracing::info!(
        "GPU timing: lists {:.1} ms/frame of wall time, their commands {:.1} ms/frame",
        wall / frames,
        sum / frames
    );
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    for (key, (ms, n)) in by.iter().take(25) {
        tracing::info!("  GPU {:.2} ms/frame in {:.1} commands/frame: {key}", ms / frames, *n as f64 / frames);
    }
}


#[cfg(test)]
pub(crate) mod tests {
    #[allow(unused_imports)]
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    #[test]
    fn mesh_support_requires_both_feature_queries_to_confirm_support() {
        use super::MeshSupport;

        for (mesh_shaders, shader_model_6_6, supported) in [
            (Some(true), Some(true), true),
            (Some(false), Some(true), false),
            (Some(true), Some(false), false),
            (None, Some(true), false),
            (Some(true), None, false),
        ] {
            let features = MeshSupport {
                mesh_shaders,
                shader_model_6_6,
            };
            assert_eq!(features.supported(), supported);
        }
    }


    #[derive(Default)]
    struct NativeCallTrace {
        groups: Vec<(Vec<usize>, bool)>,
        calls: Vec<usize>,
    }

    thread_local! {
        static NATIVE_CALLS: std::cell::RefCell<Option<NativeCallTrace>> =
            const { std::cell::RefCell::new(None) };

        /// Every transition barrier built on this thread (resource, before,
        /// after), in order.
        pub(crate) static ISSUED: std::cell::RefCell<Vec<(usize, u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The barriers built on this thread since the last call.
    pub(crate) fn issued() -> Vec<(usize, u32, u32)> {
        ISSUED.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    pub(crate) fn start_native_call_trace() {
        NATIVE_CALLS.with(|trace| {
            assert!(trace.borrow_mut().replace(NativeCallTrace::default()).is_none());
        });
    }

    pub(crate) fn take_native_call_trace() -> Vec<(Vec<usize>, bool)> {
        NATIVE_CALLS.with(|trace| trace.borrow_mut().take().unwrap().groups)
    }

    pub(super) fn native_call(lists: usize) {
        NATIVE_CALLS.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.calls.push(lists);
            }
        });
    }

    pub(super) fn native_call_group(fence_waited: bool) {
        NATIVE_CALLS.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.groups.push((std::mem::take(&mut trace.calls), fence_waited));
            }
        });
    }

    /// Replays transitions in the order the GPU runs them from the states
    /// in `states` (resources not in it are not checked), by the debug
    /// layer's rule: each barrier's before-state is the resource's current
    /// one. The first that is not, else the states after.
    pub(crate) fn replay(issued: &[(usize, u32, u32)], states: &mut std::collections::HashMap<usize, u32>) -> Result<(), String> {
        for (k, &(resource, before, after)) in issued.iter().enumerate() {
            if let Some(state) = states.get_mut(&resource) {
                if *state != before {
                    return Err(format!("barrier {k} on {resource:#x}: before {before:#x}, but the resource is in {state:#x}"));
                }
                *state = after;
            }
        }
        Ok(())
    }



    use super::*;














}



type WidenedWrite = (std::sync::Arc<crate::shadow::Shadow>, usize, usize);

/// UAV writes and heap-writing draws in command-recording order.
enum WidenedEvent {
    Write(WidenedWrite),
    Heap(std::sync::Arc<crate::bindless::Viewed>),
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) depth_bounds: Option<ID3D12GraphicsCommandList1>,
    /// mac (`HAYT_TABLE_MEMO`): changed, to a
    /// value no list had, whenever a texture's state in the list or a depth
    /// twin's changes, and with `deferred_epoch`; that one whenever the
    /// list's sets of refreshes and slots asked are cleared (a title copy,
    /// a reset). [`HostList::epoch`].
    epoch: std::sync::atomic::AtomicU64,
    deferred_epoch: std::sync::atomic::AtomicU64,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset (`trim_scratch` gives up what a peak grew).
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Depth textures with a writable twin the list uses (`crate::twin`),
    /// by host copy: the side its first use needs and the side it leaves
    /// newer.
    twins: Mutex<std::collections::HashMap<usize, crate::twin::Use>>,
    /// A copy of ours replaced the list's compute root signature and
    /// pipeline: draws and dispatches set theirs again.
    rebind: std::sync::atomic::AtomicBool,
    /// Shadow ranges written through UAVs: the history late views may need,
    /// and ordered events written since the last barrier.
    widened_writes: Mutex<Vec<WidenedWrite>>,
    widened_pending: Mutex<Vec<WidenedEvent>>,
    /// mac: with `HAYT_WIDENED_IN_PLACE=1`, the writes taken from
    /// `widened_pending` that no barrier widened yet (heap events expanded),
    /// kept from barrier to barrier and use to use (`widened_in_place`).
    /// Empty without the switch.
    widened_new: Mutex<Vec<WidenedWrite>>,
    /// Exact source shadows whose buffers widening commands read. Their COM
    /// objects alone do not keep an arena slice out of the reuse pool.
    widened_sources: Mutex<Vec<std::sync::Arc<crate::shadow::Shadow>>>,
    /// Widened buffers that have consumed every write recorded so far.
    widened_ready: Mutex<std::collections::HashSet<usize>>,
    /// Widened buffers this list has transitioned, by host address.
    widened_states: Mutex<
        std::collections::HashMap<usize, (ID3D12Resource, D3D12_RESOURCE_STATES)>,
    >,
    /// A list of ours (uploads), whose uses are no use of the title's
    /// (`crate::resource::evict`).
    ours: std::sync::atomic::AtomicBool,
    /// The draw or dispatch being recorded runs a program using title
    /// memory ([`HostList::writer_uses_memory`]).
    memory_writer: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one.
    prelude: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// mac: those of them using title memory (their writes can be withheld,
    /// `crate::memory::withholding`), for reports of withheld writes.
    memory_programs: Mutex<std::collections::BTreeSet<String>>,
    /// Which list this is, for the name that tells it apart in device-removed
    /// data (see [`HostList::is_node`]).
    id: u64,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The budget this list's indirect executions charge instead of its
    /// own: that of the host list before it, where the title list was cut
    /// only for a run of indirect draws ([`HostList::continue_budget`]).
    /// The buffer, its host address and where it is mapped.
    budget_from: Mutex<Option<(ID3D12Resource, u64, usize)>>,
    /// Clamped indirect arguments (`crate::indirect`), reused by each
    /// execution in turn; replaced by a bigger one when too small.
    arguments: Mutex<Option<ID3D12Resource>>,
    /// Dispatches, buffer copies, clears and immediate writes recorded since
    /// the reset: what may have written indirect arguments (hoisted clamps,
    /// `crate::indirect`).
    writes: std::sync::atomic::AtomicU64,
    /// Title barriers, pipeline syncs, buffer copies, clears and immediate
    /// writes recorded since the reset: what may make an earlier write
    /// readable as indirect arguments (hoisted clamps of indirect
    /// dispatches, `crate::indirect`). Not the title's dispatches: by
    /// D3D12's rules what one writes is not read as arguments before a
    /// barrier.
    orders: std::sync::atomic::AtomicU64,
    /// The title's dispatches recorded since the last reset (of `writes`,
    /// which counts draws too): the native Metal census of lists.
    dispatches: std::sync::atomic::AtomicU64,
    /// Why the list can't run on the native queue as it stands
    /// (`crate::native_metal::recorder` bits), since the last reset.
    native_blockers: std::sync::atomic::AtomicU32,
    /// How its native-copied programs write (`recorder::WRITES_*`), for the
    /// shadow compare.
    native_kinds: std::sync::atomic::AtomicU32,
    /// The list's native copy since the last reset, while the recorder
    /// runs (native copy, step 1).
    native_ops: Mutex<Vec<crate::native_metal::recorder::NativeOp>>,
    /// Clamped arguments of the list's indirect draws that the list before
    /// it writes ([`HostList::clamp_room`]).
    hoisted: Mutex<Hoisted>,
    /// Clamps of the list after it recorded here but not yet run
    /// (`crate::indirect`, batches): recorded where the run of clamps ends.
    pub(crate) clamp_batch: Mutex<Option<crate::indirect::Pending>>,
    /// mac: the clamps of runs of indirect dispatches batched in the list
    /// itself (`HAYT_DISPATCH_BATCH`, `crate::indirect::dispatch_batch`).
    pub(crate) dispatch_batch: Mutex<crate::indirect::dispatch_batch::Batches>,
    /// mac: the `HAYT_AB` side (`crate::ab`) of the title list it records
    /// for, taken at that list's reset ([`HostList::ab`]).
    ab: std::sync::atomic::AtomicBool,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// In a frame `crate::capture` lists: the textures the list renders to
    /// or writes, and the pipeline that first wrote each (diagnostics).
    #[cfg(feature = "diagnostics")]
    targets: Mutex<Vec<(usize, String)>>,
    /// With `HAYT_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's buffers for hoisted clamped arguments, how many are in use
/// since the reset, the bytes taken of the last of those, and whether the
/// list before has left them readable as arguments.
#[derive(Default)]
struct Hoisted {
    all: Vec<ID3D12Resource>,
    used: usize,
    at: u64,
    readable: bool,
}

// SAFETY: D3D12 objects are free-threaded; a host list is recorded by the
// title list's one recording thread, then run by one submission at a time
// (the queues hold it between, `crate::hold`).
unsafe impl Send for HostList {}
// SAFETY: as above.
unsafe impl Sync for HostList {}


/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States =
    std::collections::HashMap<usize, (u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;


/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`HAYT_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `HAYT_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_GPU_TIMING"))
}








/// Upload chunks handed out front to back: the chunks, the one in use and
/// the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<ScratchChunk>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}


struct ScratchChunk {
    buffer: ID3D12Resource,
    mapped: usize,
    gpu: u64,
    capacity: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer and memory copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy between overlapping title ranges (destination, source, bytes).
    Move(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory.
    Fill(usize, usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a copy into it.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings the current buffer view of a table slot up to date: the title
    /// may have rewritten the slot since the draw was recorded.
    Slot(std::sync::Arc<crate::bindless::Viewed>, u32),
    /// Work that writes host memory only.
    // mac: made only by tests and diagnostics since the rest is `Own`.
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    Host(Box<dyn Fn() + Send>),
    /// mac: work that writes only the list's own memory or our own flags,
    /// and reads no title memory but `[address, address + bytes)` (none if
    /// 0 bytes): run as [`Step::Host`]; a submission prepared while the one
    /// before still runs need not wait for that one first
    /// (`unwaited::flights`), unless that one may write what it reads.
    Own(Box<dyn Fn() + Send>, usize, usize),
    /// Shaders write a range (address, bytes) of a buffer's host copy;
    /// whether they mark the pages they write (no snapshot then), and
    /// whether their program uses title memory (then the range is withheld
    /// when such a list misses, `crate::memory::withholding`).
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool, bool),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a title copy intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>, std::sync::Arc<crate::resource::HostTexture>),
    /// Brings every buffer range a view heap's views reach up to date
    /// (`crate::bindless`).
    Heap(std::sync::Arc<crate::bindless::Viewed>),
    /// Shaders read title memory through a view heap's page table (the
    /// heap's key, `crate::memory`): the table names every copy, each
    /// brought up to date.
    Memory(usize),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Pipelines [`HostList::bind_pipeline`] already kept and noted since reset.
    bound_pipelines: std::collections::HashSet<usize>,
    /// Unaligned root-CBV scratch copies (`(source, bytes)` → host GPU address)
    /// valid until the next title copy or list reset.
    filled_scratch: std::collections::HashMap<(usize, usize), u64>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    /// Table slots asked for since the last title write (heap, index).
    slots: std::collections::HashSet<(usize, u32)>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// The memory values the list waits for before it starts (a list the
    /// title records with a wait after commands is cut there,
    /// `crate::list`).
    waits: Vec<crate::hold::ValueWait>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    /// Work done once the list has run, before the bottom-of-pipe writes
    /// (title memory shaders wrote at addresses they computed goes back).
    after: Vec<Box<dyn Fn() + Send>>,
    /// Asked once the list has run, before anything goes back: whether its
    /// shaders read title memory with no copy (`crate::memory`); then what
    /// they wrote through views does not go back either.
    missed: Vec<Box<dyn Fn() -> bool + Send>>,
    /// Native Metal: the list's native page bitmaps, by view heap
    /// (`crate::memory::NativeMarks`).
    native_marks: Vec<(usize, std::sync::Arc<crate::memory::NativeMarks>)>,
    /// With `HAYT_COPY_ORDER=split` (else all empty): the buffer ranges
    /// (title addresses) the list's commands read so far, as their
    /// refreshes name them ([`HostList::defer_refresh`]: table views,
    /// vertex and index buffers, root views, indirect arguments).
    reads: crate::ranges::Ranges,
    /// The ranges the title's copies recorded in the list write (address,
    /// bytes).
    copied: Vec<(usize, usize)>,
    /// The list is the part of a title list after a copy that changes what
    /// the part before it reads (`crate::list`): it starts a host
    /// submission ([`copy_order_parts`]).
    after_copy: bool,
    /// Title textures of the kinds copied back (`crate::texback`) that the
    /// list's shaders write, copied when it closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, which land in title memory once the list has run.
    texture_backs: Vec<std::sync::Arc<crate::texback::Back>>,
    /// mac: title memory the list's work for after writes (address, bytes):
    /// textures read back into buffers ([`HostList::note_landing`]).
    lands: Vec<(usize, usize)>,
    /// mac (`relay::heaps`): the view heaps a pipeline of the list may write
    /// through ([`HostList::defer_heap`]; not [`HostList::defer_heap_reads`]),
    /// each once.
    heap_writers: Vec<std::sync::Arc<crate::bindless::Viewed>>,
    /// mac (prep115, `HAYT_READ_MARKS=host`): the heap slots the list's
    /// shaders read texture views at that the host marks for them
    /// ([`HostList::note_host_reads`]), handed over at each submission.
    host_reads: std::collections::BTreeSet<u32>,
    /// mac (prep115): the draws whose host read marks read title memory,
    /// worked out at each submission ([`HostList::note_host_draw`]).
    host_draws: Vec<crate::marks::HostDraw>,
}

/// Features reported by the D3D12 device used for rendering. A failed
/// feature query leaves its result unknown.
#[derive(Clone, Copy)]
pub struct MeshSupport {
    pub mesh_shaders: Option<bool>,
    pub shader_model_6_6: Option<bool>,
}

impl MeshSupport {
    /// Translated mesh shaders need both features.
    pub fn supported(self) -> bool {
        self.mesh_shaders == Some(true) && self.shader_model_6_6 == Some(true)
    }
}

/// Checks the active host without loading a title. Returns `None` if
/// Hayt could not initialise its D3D12 host.




impl HostList {


    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The list's noted commands by kind (and pipeline, for draws,
    /// dispatches and passes of ours), the `n` most frequent first, as
    /// "count kind" (diagnostics; the commands are noted with
    /// `HAYT_D3D12_DRED` on).
    #[cfg(feature = "diagnostics")]
    fn kinds(&self, n: usize) -> String {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut by: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        for (note, _) in notes.iter() {
            let head = note.split(" | ").next().unwrap_or_default();
            let kind = head.split(' ').next().unwrap_or_default();
            let pipeline = ["[compute ", "[vertex ", "[mesh ", "[ambient "].iter().find_map(|p| head.find(p));
            let key = match pipeline {
                Some(at) => format!("{kind} {}", head[at..].chars().take(96).collect::<String>()),
                None => kind.to_owned(),
            };
            *by.entry(key).or_default() += 1;
        }
        if by.is_empty() {
            return "none noted (HAYT_D3D12_DRED=1 notes them)".to_owned();
        }
        let mut by: Vec<(String, u32)> = by.into_iter().collect();
        by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut text = by.iter().take(n).map(|(kind, count)| format!("{count} {kind}")).collect::<Vec<_>>().join(", ");
        if by.len() > n {
            text.push_str(&format!(", and {} other kinds", by.len() - n));
        }
        text
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran);
    /// `None` when its timestamps did not advance (D3DMetal reads them all
    /// as 0, at a frequency of 60).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Option<Vec<(f64, String)>> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Some(Vec::new());
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Some(Vec::new());
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        if count > 0 && stamps.windows(2).all(|w| w[0] == w[1]) {
            return None;
        }
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (
                    ticks as f64 * 1e3 / frequency.max(1) as f64,
                    notes[i].0.chars().take(300).collect(),
                )
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        Some(times)
    }


































    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if dred_on() {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps()
                && at < STAMPS - 1
            {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            traced(&what);
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list
                    .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
        }
    }

    /// Notes a texture the list renders to or writes, in a listed frame.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_target(&self, resource: usize, by: &str) {
        let mut targets = self.targets.lock().unwrap_or_else(|e| e.into_inner());
        if !targets.iter().any(|t| t.0 == resource) {
            targets.push((resource, by.to_owned()));
        }
    }



    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }






















    /// Native Metal: the title memory the list's native run marked as
    /// written (start, bytes; 64 KiB pages, or 256 MiB regions with no page
    /// table block), read once that run is done and before the next
    /// submission writes the page tables again. For comparing a native run
    /// against D3D12: shaders that use title memory write where their
    /// pointers land, which no declared range holds.
    #[allow(dead_code)] // for the native compare (native copy, step 2)
    pub(crate) fn native_written(&self) -> Vec<(u64, u64)> {
        let marks = self.deferred().native_marks.clone();
        let mut out: Vec<(u64, u64)> = marks
            .iter()
            .flat_map(|(heap, m)| crate::memory::native_written(*heap, m))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }


















    /// The work charged so far to the budget the list's indirect executions
    /// charge, as its word is now (read when the list is not running).
    #[cfg(test)]
    pub(crate) fn budget_spent(&self) -> u32 {
        let from = self.budget_from.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|b| b.2);
        let at = from.or_else(|| self.budget.get().and_then(|b| b.as_ref()).map(|b| b.1)).unwrap_or(0);
        // SAFETY: a mapped word of a live buffer.
        if at == 0 { 0 } else { unsafe { (at as *const u32).read_volatile() } }
    }





















    /// Runs `work` on host memory at submission, in order with the copies.
    // mac: used only by tests and diagnostics since the rest is `defer_own`.
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }



}























/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped takes nothing from its
/// first unmapped page on.
///
/// The copy runs in the kernel (`ReadProcessMemory`), which reports an
/// unmapped page of the source, or of the destination it writes, instead of
/// faulting. Asking `VirtualQuery` first cost about 2 ms per copy in the
/// title's big pools (it walks the page tables to the region's end), which
/// made copies run at 100-200 MB/s; a title destination is asked only once
/// its copy has failed (asked before each, the world's 80 copies per frame
/// cost 60 ms).
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // `HAYT_NMT_COPIES=wide`:
    // a big copy into a host copy in pieces, on several threads; each piece
    // is copied (and its unmapped pages found) as the whole would be. Big
    // copies counted either way.
    if !title_dst && crate::nmt_copies::wide(len) {
        let (to, from) = (dst as usize, src as usize);
        crate::nmt_copies::cut(len, move |at, n| copy_mapped((to + at) as *mut u8, (from + at) as *const u8, n, false));
        return;
    }
    // The kernel writes the destination: it must not be guarded meanwhile.
    let _writing = title_dst.then(|| crate::watch::writing(dst as usize, len));
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::MoveUs,
        moved.elapsed().as_micros() as u64,
    );
    if whole {
        return;
    }
    // The copy stopped at an unmapped page. One of a title destination ends
    // it: the retries below write the destination themselves (zeros for
    // what cannot be read), and would fault there.
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(test)]
    COPY_MAPPED_FALLBACKS.with(|n| n.set(n.get() + 1));
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::FallbackUs);
    // The whole copy failed. Copy each readable region in one call and
    // zero the holes. In particular, a hole that starts inside a 64 KiB
    // block does not require a faulting read of each remaining 4 KiB page.
    let (start, end) = (src as usize, src as usize + len);
    let mut at = start;
    while at < end {
        let (region_end, readable) = source_region(at);
        let next = region_end.min(end);
        let to = dst.wrapping_add(at - start);
        if !readable {
            // Wine's view of memory can omit host mappings. Keep trying
            // the initial 64 KiB piece before treating the region as a hole.
            let piece = ((at >> 16) + 1).saturating_mul(1 << 16).min(end);
            if read(at as *const u8, to, piece - at) {
                at = piece;
                continue;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, (next - at) as u64);
            // SAFETY: inside the destination, which is mapped.
            unsafe { to.write_bytes(0, next - at) };
        } else if !read(at as *const u8, to, next - at) {
            // Protection can change after the query. Keep trying smaller
            // pieces and zero only the pages the kernel cannot read.
            for_pieces(at, next - at, 64 << 10, |block, len| {
                let to = dst.wrapping_add(block - start);
                if !read(block as *const u8, to, len) {
                    for_pieces(block, len, 4 << 10, |page, len| {
                        let to = dst.wrapping_add(page - start);
                        if !read(page as *const u8, to, len) {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Unmapped, len as u64);
                            // SAFETY: inside the mapped destination.
                            unsafe { to.write_bytes(0, len) };
                        }
                    });
                }
            });
        }
        at = next;
    }
}

#[cfg(test)]
thread_local! {
    static COPY_MAPPED_FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Number of `copy_mapped` calls on the current thread that fell back to
/// piece-by-piece region reads after encountering an unreadable page.
#[cfg(test)]
pub(crate) fn copy_mapped_fallbacks() -> u64 {
    COPY_MAPPED_FALLBACKS.with(std::cell::Cell::get)
}


/// The end and readability of the region containing `at`.
pub(crate) fn source_region(at: usize) -> (usize, bool) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let page_end = (at | 0xfff).saturating_add(1);
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
        return (page_end, false);
    }
    let readable = info.State == MEM_COMMIT
        && info.Protect != 0
        && info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0;
    let end = (info.BaseAddress as usize)
        .saturating_add(info.RegionSize)
        .max(page_end);
    (end, readable)
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` in the kernel: false if a source
/// page is not readable or a destination page not writable (the bytes
/// before that page may have been copied).
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is `len` bytes the caller may write, host
    // memory or title memory; the kernel checks both ranges, and a page it
    // cannot read or write fails the call instead of faulting.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
///
/// Through [`read`]: the kernel refuses an unmapped destination page as it
/// does a source page. `WriteProcessMemory` makes the same copy, but asks
/// for the destination's region first, at `VirtualQuery`'s cost (see
/// [`copy_mapped`]): 0.35 ms for each piece of the world's copy-back, 39 ms
/// per frame.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    let write = |at: usize, n: usize| read(src.wrapping_add(at - dst as usize), at as *mut u8, n);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

#[cfg(test)]
mod title_copies {
    use super::{copy_mapped, write_mapped};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    const BLOCK: usize = 64 << 10;

    /// Three reserved blocks, the first and the last committed and filled
    /// with `fill`: title memory with an unmapped block in it.
    fn holed(fill: u8) -> *mut u8 {
        // SAFETY: a fresh reservation; the committed blocks are ours to fill.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            for block in [0, 2] {
                let at = base.add(block * BLOCK);
                assert!(!VirtualAlloc(at.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.write_bytes(fill, BLOCK);
            }
            base
        }
    }

    fn block<'a>(base: *const u8, n: usize) -> &'a [u8] {
        // SAFETY: tests ask for committed blocks only.
        unsafe { std::slice::from_raw_parts(base.add(n * BLOCK), BLOCK) }
    }

    fn release(base: *mut u8) {
        // SAFETY: a reservation of `holed`.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }

    fn pattern() -> Vec<u8> {
        (0..3 * BLOCK).map(|i| (i % 251) as u8 + 1).collect()
    }

    #[test]
    fn title_copies_reach_mapped_destinations_and_stop_at_unmapped_pages() {
        let from = pattern();
        // All mapped: copied, through a destination that was never asked.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), BLOCK, true);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        release(to);
        // An unmapped block in the destination: nothing faults, and nothing
        // arrives from that block on.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), 3 * BLOCK, true);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
        // An unmapped block in the source reads as zeros.
        let holes = holed(7);
        let mut to = vec![0xeeu8; 3 * BLOCK];
        copy_mapped(to.as_mut_ptr(), holes, 3 * BLOCK, true);
        assert!(to[..BLOCK].iter().all(|&b| b == 7));
        assert!(to[BLOCK..2 * BLOCK].iter().all(|&b| b == 0));
        assert!(to[2 * BLOCK..].iter().all(|&b| b == 7));
        release(holes);
    }

    #[test]
    fn long_unmapped_stretches_read_as_zeros() {
        // 64 reserved blocks: the first and 8 KiB of the second committed,
        // and the last: a hole starting inside a block and spanning many.
        const N: usize = 64;
        let commit = |at: *mut u8, len: usize, fill: u8| {
            // SAFETY: inside the reservation below, ours to fill.
            unsafe {
                assert!(!VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.write_bytes(fill, len);
            }
        };
        // SAFETY: a fresh reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), N * BLOCK, MEM_RESERVE, PAGE_NOACCESS) };
        let base = base.cast::<u8>();
        assert!(!base.is_null());
        commit(base, BLOCK + (8 << 10), 7);
        // SAFETY: the last block of the reservation.
        commit(unsafe { base.add((N - 1) * BLOCK) }, BLOCK, 9);
        // Neither end aligned.
        let mut to = vec![0xeeu8; N * BLOCK - 200];
        // SAFETY: inside the reservation.
        copy_mapped(
            to.as_mut_ptr(),
            unsafe { base.add(100) },
            N * BLOCK - 200,
            false,
        );
        let (hole, last) = (BLOCK + (8 << 10) - 100, (N - 1) * BLOCK - 100);
        assert!(to[..hole].iter().all(|&b| b == 7));
        assert!(to[hole..last].iter().all(|&b| b == 0));
        assert!(to[last..].iter().all(|&b| b == 9));
        release(base);
    }

    #[test]
    fn protected_holes_inside_a_copy_preserve_the_readable_bytes() {
        // Protection is by the host's page: 16 KiB natively on an Apple chip, where one 4 KiB hole
        // would take the three beside it.
        #[cfg(target_os = "macos")]
        #[allow(non_snake_case)]
        let PAGE = hayt_platform::mem::page_size();
        #[cfg(not(target_os = "macos"))]
        const PAGE: usize = 4 << 10;
        // SAFETY: a fresh allocation, filled and protected by this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .cast::<u8>()
        };
        assert!(!base.is_null());
        let mut old = 0;
        // SAFETY: these are pages of the allocation above.
        unsafe {
            base.write_bytes(7, 4 * BLOCK);
            for offset in [3 * PAGE, BLOCK + PAGE] {
                assert_ne!(
                    VirtualProtect(base.add(offset).cast(), PAGE, PAGE_NOACCESS, &mut old),
                    0
                );
            }
        }
        let mut to = vec![0xee; 4 * BLOCK - 200];
        copy_mapped(to.as_mut_ptr(), base.wrapping_add(100), to.len(), false);
        for (i, byte) in to.into_iter().enumerate() {
            let page = (i + 100) / PAGE;
            let expected = if [3, BLOCK / PAGE + 1].contains(&page) { 0 } else { 7 };
            assert_eq!(byte, expected, "byte {i:#x}");
        }
        release(base);
    }

    #[test]
    fn copy_back_writes_mapped_pages_only() {
        let from = pattern();
        let to = holed(0xee);
        write_mapped(to, from.as_ptr(), 3 * BLOCK);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        assert_eq!(block(to, 2), &from[2 * BLOCK..]);
        release(to);
        // Neither aligned nor whole: the bytes around the range stay.
        let to = holed(0xee);
        // SAFETY: inside the first block.
        write_mapped(unsafe { to.add(100) }, from.as_ptr(), BLOCK - 300);
        let first = block(to, 0);
        assert_eq!(first[100..BLOCK - 200], from[..BLOCK - 300]);
        let around = first[..100].iter().chain(&first[BLOCK - 200..]);
        assert!(around.into_iter().all(|&b| b == 0xee));
        // A page that is mapped but not writable is not written either
        // (guarded title blocks are opened before they are copied back).
        let mut old = 0;
        // SAFETY: a committed block of ours.
        let protected =
            unsafe { VirtualProtect(to.add(2 * BLOCK).cast(), BLOCK, PAGE_READONLY, &mut old) };
        assert_ne!(protected, 0);
        // SAFETY: the third block.
        write_mapped(unsafe { to.add(2 * BLOCK) }, from.as_ptr(), BLOCK);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
    }
}




#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}


struct Presenter {
    swap_chain: IDXGISwapChain3,
    /// The queue the swap chain presents on.
    queue: ID3D12CommandQueue,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    hwnd: HWND,
    meter: Meter,
    /// The overlay blend pass, once tried.
    compositor: Option<std::result::Result<crate::composite::Compositor, ()>>,
    /// The texture the blend pass writes.
    blended: Option<ID3D12Resource>,
    /// mac (`HAYT_LANDER=2`): the present lists sent ahead.
    ahead: present_ahead::Ring,
}

#[derive(Clone, Copy)]
struct FrameWindow {
    since: Instant,
    frames: u64,
    drawn: u64,
}



/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    frames: u64,
    caption_window: FrameWindow,
    report_window: FrameWindow,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}



/// A visible top-level window of this process: the one the title made, if
/// it made one.
pub(crate) fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}




impl Host {
    /// Diagnostics, `HAYT_COPIES_IN_VIDEO_MEMORY`: [`Host::shared_buffer`]s
    /// (host copies of title memory among them) in video memory the CPU maps
    /// (a GPU upload heap, where the host has one), to measure how much of
    /// the GPU's time is shaders reading the copies over the bus. CPU reads
    /// of them (snapshots, copy-backs) become slow: for that measurement only.
    #[cfg(feature = "diagnostics")]
    fn copies_in_video_memory(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            if !crate::switch::on("HAYT_COPIES_IN_VIDEO_MEMORY") {
                return false;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: the query writes its own structure of the given size.
            let ok = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.GPUUploadHeapSupported.as_bool();
            tracing::warn!(on = ok, "host copies of title memory in video memory (diagnostics)");
            ok
        })
    }

}

/// Host resources that view heap slots stopped viewing while a submission
/// may have been running ([`retire`]).
static RETIRED: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());

/// Keeps `resource` alive until the GPU work running now (or the next
/// submission's) has run: title threads rewrite view heap slots while the
/// GPU runs, and a shader that took the old descriptor still reads what it
/// views.
pub(crate) fn retire(resource: ID3D12Resource) {
    // mac: taken as before; counted, and tried again first, with
    // `HAYT_HEAP_LOCKS` (`crate::descriptor::slots`).
    crate::descriptor::slots::locked(&RETIRED, crate::descriptor::slots::RETIRED).push(resource);
}




/// Diagnostics: a noted command running a shader `HAYT_TRACE_SHADERS`
/// names (hashes, comma-separated) is logged with what it binds: all of
/// them in listed capture frames, the first 500 elsewhere.
#[cfg(feature = "diagnostics")]
fn traced(what: &str) {
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if is_traced(what)
        && (crate::capture::listed(crate::queue::presented() + 1)
            || LOGGED.fetch_add(1, Ordering::Relaxed) < 500)
    {
        tracing::info!("traced command: {what}");
    }
}

/// The shader hashes `HAYT_TRACE_SHADERS` lists (comma-separated;
/// diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn traced_shaders() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let v = std::env::var("HAYT_TRACE_SHADERS").unwrap_or_default();
        v.split(',').map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned).collect()
    })
}

/// The shader hashes `HAYT_TRACE_READS` lists (comma-separated;
/// diagnostics): in listed capture frames, what a pipeline with one of
/// them reads is logged (`crate::draw`).
#[cfg(feature = "diagnostics")]
pub(crate) fn traced_reads() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let v = std::env::var("HAYT_TRACE_READS").unwrap_or_default();
        v.split(',').map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned).collect()
    })
}

/// Whether `what` names a shader [`traced_shaders`] lists.
#[cfg(feature = "diagnostics")]
pub(crate) fn is_traced(what: &str) -> bool {
    traced_shaders().iter().any(|h| what.contains(h.as_str()))
}



/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}




/// A window of the given client size, owned by its own message thread.
pub(crate) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("hayt-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("Hayt");
    let title: Vec<_> = crate::window_title().encode_utf16().chain([0]).collect();
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod batch {
    // `mod tests` is already taken at the top of this file
    use crate::shadow::Shadow;
    use crate::watch::PAGE;
    use std::sync::Arc;



    /// A list asking again for what the submission already brought up to
    /// date copies nothing, and the copystat line says so: the skipped
    /// bytes are what staying current saved the later lists.
    #[test]
    #[cfg(feature = "diagnostics")]
    fn a_still_current_ask_is_counted_skipped() {
        let Some((p, copy)) = plain(2) else {
            return;
        };
        let len = 2 * PAGE;
        let mut batch = Batch::default();
        batch.add(&copy, p, len);
        assert!(batch.flush() > 0, "all of it at first");
        let (skips, bytes) = (
            crate::copystat::count(crate::copystat::C::Skipped),
            crate::copystat::count(crate::copystat::C::SkippedBytes),
        );
        batch.add(&copy, p, len);
        assert_eq!(batch.flush(), 0, "nothing again in the submission");
        assert!(
            crate::copystat::count(crate::copystat::C::Skipped) > skips,
            "the ask counted"
        );
        assert!(
            crate::copystat::count(crate::copystat::C::SkippedBytes) >= bytes + len as u64,
            "its bytes"
        );
        done(p, Some(copy));
    }

    /// A copy of `pages` pages of plain private memory, which is not the
    /// runtime's: untracked, copied whole whatever was asked for. None
    /// without a host GPU.
    fn plain(pages: usize) -> Option<(usize, Arc<Shadow>)> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: a fresh allocation, freed by `done`.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0);
        crate::shadow::register(p, p as u64, (pages * PAGE) as u64);
        let copy = crate::shadow::find(p as u64, (pages * PAGE) as u64);
        if copy.is_none() {
            done(p, None);
        }
        copy.map(|c| (p, c))
    }

    fn done(p: usize, copy: Option<Arc<Shadow>>) {
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// Fills `len` bytes of title memory at `at`.
    fn fill(at: usize, len: usize, byte: u8) {
        // SAFETY: memory of the test's own allocations.
        unsafe { std::ptr::write_bytes(at as *mut u8, byte, len) };
    }










}

#[cfg(test)]
mod withholding {

}

#[cfg(test)]
mod marks {
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;



    /// A draw over a `width` x `height` target whose pixels each loop `n`
    /// times, then write `tag` into their own word of a buffer the CPU reads.
    struct Spin {
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        _target: ID3D12Resource,
        _rtvs: ID3D12DescriptorHeap,
        rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
        buffer: ID3D12Resource,
        words: *const u32,
        width: u32,
        height: u32,
    }

    const SPIN: &str = r#"
RWByteAddressBuffer o : register(u1);
cbuffer c : register(b0) { uint n; uint tag; uint width; }
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps(float4 pos : SV_Position) : SV_Target {
    uint id = (uint)pos.y * width + (uint)pos.x;
    uint a = id;
    for (uint i = 0; i < n; i++) { a = a * 1664525u + 1013904223u; }
    o.Store(id * 8 + 4, a);
    o.Store(id * 8, tag);
    return float4(a & 1, 0, 0, 1);
}
"#;

    impl Spin {

    }


}

