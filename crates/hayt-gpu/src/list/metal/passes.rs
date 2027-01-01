//! mac: what a list notes for the pass log (`hayt snap --passes`, [`crate::pass_log`]): the memory each
//! dispatch, draw, copy and clear names, read from its bindings as they are when it is recorded. Nothing here
//! runs unless a log was asked for, and nothing here changes what is recorded.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use super::{Recording, Root, VIEW_TAG_WORD};
use crate::descriptor::View;
use crate::object::This;
use crate::pass_log::{self, Access, HEAP, HEAP_WRITES, Kind, LOST_VIEW, Op, POINTERS, REPLACED, UNREAD, Use, What};
use crate::pipeline::Shader;
use crate::pipeline::metal::MetalPipeline;
use hayt_shader::native::{ResourceType, RootType};

/// The bytes looked at of a constant buffer, and the views taken from it, when a program picks its views from
/// the heap itself.
const GUESS_BYTES: usize = 1024;
const GUESSES: usize = 24;

/// The programs noted, by hash, until their names are asked for.
static PROGRAMS: Mutex<Option<HashMap<u64, Arc<Shader>>>> = Mutex::new(None);

/// Notes program `shader`; its hash as a number.
fn program(shader: &Arc<Shader>) -> u64 {
    let hash = u64::from_str_radix(&shader.hash, 16).unwrap_or(0);
    PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .entry(hash)
        .or_insert_with(|| shader.clone());
    hash
}

/// The names of the programs noted since the last call, as `HAYT_PROGRAM_NAMES` gives them.
pub(crate) fn names() -> BTreeMap<u64, String> {
    let all = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    all.into_iter().filter_map(|(hash, s)| Some((hash, crate::ray_skip::program_name(&s.raw_container()?)?))).collect()
}

/// An indirect dispatch's group counts in title memory as it is now.
pub(crate) fn groups_at(address: u64) -> Option<[u32; 3]> {
    let mut b = [0u8; 12];
    crate::host::read_into(address as *const u8, &mut b)
        .then(|| std::array::from_fn(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])))
}

/// Resource `this` of the title, all of it.
fn whole(this: This, how: Use) -> Option<Access> {
    if !crate::resource::is_resource(this) {
        return None;
    }
    if let Some((at, bytes)) = crate::resource::buffer_bytes(this) {
        return Some(pass_log::buffer(at as u64, bytes, 0, 0, how));
    }
    let (at, _) = crate::resource::texture_memory(this)?;
    Some(pass_log::resource(at as u64, &crate::resource::texture_desc(this)?, how))
}

/// The part of `all` a view with description `desc` shows.
fn part(mut all: Access, desc: Option<&[u32; 10]>, unordered: bool) -> Access {
    let Some(d) = desc else { return all };
    match all.what {
        What::Texture { mips, .. } => all.level = pass_log::view_level(d, unordered, u32::from(mips)),
        What::Buffer { .. } if d[1] == 1 => {
            let (offset, size) = crate::descriptor::metal::buffer_range(d, unordered, all.end - all.start);
            let stride = d[if unordered { 5 } else { 7 }];
            return pass_log::buffer(all.start + offset, size, d[0], stride, all.how);
        }
        _ => {}
    }
    all
}

/// What the view in the descriptor slot at `handle` shows; `Err` where there is a view that cannot be read.
fn view(handle: u64, unordered: bool) -> Result<Vec<Access>, ()> {
    let mut words = [0u8; 12];
    if !crate::host::read_into(handle as *const u8, &mut words) {
        return Err(());
    }
    // No view was ever written there, or a null one.
    if words[..4] != VIEW_TAG_WORD.to_le_bytes() || words[4..] == [0; 8] {
        return Ok(Vec::new());
    }
    let Some(pin) = crate::descriptor::view(handle) else { return Err(()) };
    let how = |u: bool| if u { Use::Uav } else { Use::Srv };
    Ok(match &*pin {
        View::Constant(0, _) | View::Sampler(_) | View::ConsoleSampler(_) => Vec::new(),
        &View::Constant(at, bytes) => vec![constants(at, u64::from(bytes))],
        View::Shader(r, d) => whole(*r as This, how(unordered)).map(|a| part(a, d.as_ref(), false)).into_iter().collect(),
        View::Unordered(r, counter, d) => {
            let of = whole(*r as This, Use::Uav).map(|a| part(a, d.as_ref(), true));
            of.into_iter().chain(whole(*counter as This, Use::Uav)).collect()
        }
        View::Placed(u, resource, desc) => {
            let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if at == 0 {
                return Ok(Vec::new());
            }
            let plain: Option<[u32; 10]> = desc[..10].try_into().ok();
            vec![part(pass_log::resource(at, resource, how(*u)), plain.as_ref(), *u)]
        }
    })
}

fn constants(at: u64, bytes: u64) -> Access {
    Access { start: at, end: at.saturating_add(bytes.max(1)), what: What::Constants, how: Use::Cbv, level: None }
}

/// What one program of a draw or dispatch reaches.
#[derive(Default)]
struct Reach {
    reads: Vec<Access>,
    writes: Vec<Access>,
    maybe: Vec<Access>,
    unknown: u8,
}

impl Recording {
    /// What `shader` reaches with the root arguments of `compute` or of draws: as
    /// [`Recording::dispatch_reach`], but what can be told is told where the rest cannot.
    fn log_reach(&self, shader: &Shader, compute: bool) -> Reach {
        let mut reach = Reach::default();
        let Some(translated) = shader.translated() else {
            reach.unknown = UNREAD;
            return reach;
        };
        let (host, roots) = (&translated.host, &self.roots[usize::from(compute)]);
        for (on, why) in [
            (host.heap, HEAP),
            (host.heap_writes, HEAP_WRITES),
            (host.memory, POINTERS),
            (host.root_srvs.contains(&crate::shader_replace::SLOT_TABLES), REPLACED),
        ] {
            reach.unknown |= if on { why } else { 0 };
        }
        let mut add = |a: Access| {
            pass_log::push_once(if a.how == Use::Uav { &mut reach.writes } else { &mut reach.reads }, a);
        };
        let mut lost = false;
        for u in &translated.used {
            let unordered = u.kind == ResourceType::Uav;
            match (u.root, roots.get(usize::from(u.slot))) {
                (RootType::Table, Some(&Root::Table(table))) => {
                    let at = table + u64::from(u.table_offset_dwords) * 4;
                    if u.kind == ResourceType::Sampler {
                        continue;
                    }
                    if !self.heap_spans.iter().flatten().any(|span| at >= span.0 && at + 12 <= span.1) {
                        lost = true;
                        continue;
                    }
                    match view(at, unordered) {
                        Ok(all) => all.into_iter().for_each(&mut add),
                        Err(()) => lost = true,
                    }
                }
                (RootType::Descriptor, Some(&Root::View(at))) if at != 0 => {
                    if u.kind == ResourceType::Cbv {
                        add(constants(at, 256));
                        continue;
                    }
                    let end = crate::shadow::buffer_holding(at, 1).map_or(at + 65536, |(start, len)| start + len);
                    let how = if unordered { Use::Uav } else { Use::Srv };
                    add(Access { start: at, end: end.max(at + 1), what: What::Address, how, level: None });
                }
                _ => {}
            }
        }
        if lost {
            reach.unknown |= LOST_VIEW;
        }
        if host.heap {
            reach.maybe = self.guesses(roots, &reach.reads);
            let known = |a: &Access| reach.reads.contains(a) || reach.writes.contains(a);
            reach.maybe.retain(|a| !known(a));
        }
        reach
    }

    /// Views of the bound heap whose numbers are among the root constants or at the start of the constant
    /// buffers a program reads. Small numbers are left out: they are seldom a view's.
    fn guesses(&self, roots: &[Root], reads: &[Access]) -> Vec<Access> {
        let mut found = Vec::new();
        let Some((start, end, step, _)) = self.heap_spans[0] else { return found };
        let mut guess = |word: u32| {
            let at = start + u64::from(word) * step;
            if word >= 16 && at + step <= end && found.len() < GUESSES {
                for a in view(at, false).unwrap_or_default() {
                    if a.how != Use::Cbv {
                        pass_log::push_once(&mut found, a);
                    }
                }
            }
        };
        for root in roots {
            if let Root::Constants(words) = root {
                words.iter().copied().for_each(&mut guess);
            }
        }
        for a in reads.iter().filter(|a| a.how == Use::Cbv) {
            let mut bytes = vec![0u8; ((a.end - a.start) as usize).min(GUESS_BYTES)];
            if crate::host::read_into(a.start as *const u8, &mut bytes) {
                bytes.as_chunks::<4>().0.iter().for_each(|&w| guess(u32::from_le_bytes(w)));
            }
        }
        found
    }

    /// Notes a dispatch of `p` just recorded: of `groups`, or of up to `max` records (`indirect`: where they
    /// are, their bytes, how many).
    #[cold]
    pub(super) fn log_dispatch(&mut self, p: &MetalPipeline, groups: [u32; 3], indirect: Option<(u64, u64, u32)>) {
        let Some((shader, _)) = p.stages.first() else { return };
        let reach = self.log_reach(shader, true);
        let kind = match indirect {
            Some((records, _, max)) => Kind::Indirect { records, max },
            None => Kind::Dispatch { groups },
        };
        let mut op = Op { program: program(shader), threads: p.threads.map(|t| t as u32), ..Op::new(kind) };
        (op.reads, op.writes, op.maybe, op.unknown) = (reach.reads, reach.writes, reach.maybe, reach.unknown);
        if let Some((records, bytes, _)) = indirect {
            op.reads.push(Access { how: Use::Args, ..pass_log::buffer(records, bytes, 0, 0, Use::Args) });
        }
        self.note(op);
    }

    /// Notes a draw with `p` that was just bound.
    #[cold]
    pub(super) fn log_draw(&mut self, p: &MetalPipeline) {
        let colours = self.colors.iter().flatten().filter_map(|c| whole(c.resource, Use::Target));
        let mut targets: Vec<Access> = colours.chain(self.depth.and_then(|d| whole(d.resource, Use::Depth))).collect();
        let (mut programs, mut reads, mut unknown) = (Vec::new(), Vec::new(), 0);
        for (shader, _) in &p.stages {
            programs.push(program(shader));
            let reach = self.log_reach(shader, false);
            reads.extend(reach.reads);
            reach.writes.into_iter().for_each(|a| pass_log::push_once(&mut targets, a));
            unknown |= reach.unknown;
        }
        if let Some(notes) = &mut self.passes {
            notes.draw(targets, programs.into_iter(), unknown);
            notes.draw_reads(reads.into_iter());
        }
    }

    /// Notes an operation that reads and writes whole resources (or parts of them).
    #[cold]
    pub(super) fn log_plain(&mut self, kind: Kind, reads: &[Option<Access>], writes: &[Option<Access>]) {
        let all = |of: &[Option<Access>]| of.iter().flatten().copied().collect();
        self.note(Op { reads: all(reads), writes: all(writes), ..Op::new(kind) });
    }

    fn note(&mut self, op: Op) {
        if let Some(notes) = &mut self.passes {
            notes.ops.push(op);
        }
    }
}

/// A whole resource, as a side of a copy and the like.
pub(super) fn side(this: This) -> Option<Access> {
    whole(this, Use::Plain)
}

/// `bytes` at `address`.
pub(super) fn bytes(address: u64, bytes: u64) -> Option<Access> {
    Some(pass_log::buffer(address, bytes, 0, 0, Use::Plain))
}

/// One side of a texture copy: a level of a texture, or rows in a buffer.
pub(super) fn copy_side(l: &crate::list::CopyLocation) -> Option<Access> {
    let mut a = side(l.resource)?;
    if let What::Texture { mips, .. } = a.what {
        // A subresource number shares the footprint's first dword.
        let level = l.footprint.offset as u32 % u32::from(mips.max(1));
        a.level = (mips > 1).then_some((level, 1));
        return Some(a);
    }
    let f = &l.footprint;
    let block = crate::resource::element(f.format).map_or(1, |(_, block)| block as u32);
    let rows = u64::from(f.height.div_ceil(block.max(1)).max(1)) * u64::from(f.depth.max(1));
    bytes(a.start + f.offset, u64::from(f.row_pitch) * rows)
}

/// What an unordered access view at `cpu` shows, for its clear.
pub(super) fn cleared(cpu: u64) -> Option<Access> {
    view(cpu, true).ok()?.into_iter().next().map(|a| Access { how: Use::Plain, ..a })
}

/// Hands over the notes of `lists`, submitted together.
pub(crate) fn submitted(queue: This, lists: &[This]) {
    let kind = if queue.is_null() { 0 } else { crate::queue::kind(queue as usize) };
    let (mut ops, mut missed) = (Vec::new(), 0);
    for segment in lists.iter().flat_map(|&l| super::segments(l)) {
        match &segment.passes {
            Some(noted) => ops.extend(noted.iter().cloned()),
            None => missed += 1,
        }
    }
    pass_log::submitted(pass_log::Submission { queue: queue as usize, kind, ops, missed });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{create_cbv, create_srv, create_uav};
    use crate::pipeline::Translated;
    use crate::resource::{buffer_bytes, test_buffer, test_texture, texture_memory};
    use hayt_shader::UsedResource;

    fn used(kind: ResourceType, root: RootType, slot: u8, slots: u32) -> UsedResource {
        // Descriptors of 32 bytes, offsets in dwords.
        UsedResource { kind, root, table_offset_dwords: slots * 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot }
    }

    fn shader(used: Vec<UsedResource>, heap: bool) -> Arc<Shader> {
        let host = hayt_shader::emit::HostShader {
            stage: hayt_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        };
        Shader::for_test("compute", Translated { host, used, format: false })
    }

    /// The title's own view records, resources and root arguments give the memory a dispatch reaches; what it
    /// picks from the heap itself is said to be unknown, with a guess from its constants.
    #[test]
    fn a_dispatchs_bindings_name_its_memory() {
        let (image, rays, extra) = (test_texture(64, 32, 10, 1), test_buffer(1 << 16), test_texture(16, 16, 41, 1));
        let values = test_buffer(1 << 16);
        let at = |b: This| buffer_bytes(b).map_or_else(|| texture_memory(b).unwrap().0 as u64, |b| b.0 as u64);
        let mut slots = vec![[0u32; 8]; 64];
        let start = slots.as_mut_ptr() as u64;
        let slot = |i: u64| start + i * 32;
        create_srv(std::ptr::null(), image, std::ptr::null(), slot(0));
        // Elements 4 to 11 of 16 bytes each.
        let elements = [0u32, 1, 4, 0, 8, 16, 0, 0, 0, 0];
        create_uav(std::ptr::null(), rays, std::ptr::null(), &elements, slot(1));
        create_srv(std::ptr::null(), extra, std::ptr::null(), slot(40));
        let cbv = [at(values) as u32, (at(values) >> 32) as u32, 256, 0];
        create_cbv(std::ptr::null(), &cbv, slot(2));
        // SAFETY: the start of a buffer of 64 KiB of ours.
        unsafe { (at(values) as *mut u32).add(3).write(40) };

        let mut r = Recording::default();
        assert!(r.passes.is_none(), "nothing is kept unless a log was asked for");
        let twin: &'static _ = Box::leak(Box::new(crate::descriptor::metal::MetalHeap::bare(64)));
        r.heap_spans[0] = Some((start, slot(64), 32, twin));
        r.roots[1] = vec![Root::Table(start), Root::View(at(rays) + 0x8000), Root::Table(8)];
        let tables = vec![
            used(ResourceType::Srv, RootType::Table, 0, 0),
            used(ResourceType::Uav, RootType::Table, 0, 1),
            used(ResourceType::Cbv, RootType::Table, 0, 2),
            used(ResourceType::Srv, RootType::Table, 0, 3),
            used(ResourceType::Srv, RootType::Descriptor, 1, 0),
        ];
        let known = r.log_reach(&shader(tables.clone(), false), true);
        assert_eq!((known.unknown, known.maybe.len()), (0, 0));
        assert_eq!(known.reads[0], whole(image, Use::Srv).unwrap());
        assert_eq!(known.reads[0].start, at(image));
        assert_eq!(known.reads[1], constants(at(values), 256));
        assert_eq!((known.reads[2].start, known.reads[2].what), (at(rays) + 0x8000, What::Address));
        assert_eq!(known.reads.len(), 3, "a slot never written names nothing");
        assert_eq!(known.writes, [pass_log::buffer(at(rays) + 64, 128, 0, 16, Use::Uav)]);

        let bindless = r.log_reach(&shader(tables.clone(), true), true);
        assert_eq!(bindless.unknown, HEAP);
        assert_eq!(bindless.maybe, [whole(extra, Use::Srv).unwrap()], "slot 40 is named by the constants");
        assert_eq!(bindless.reads, known.reads);

        let outside = r.log_reach(&shader(vec![used(ResourceType::Srv, RootType::Table, 2, 0)], false), true);
        assert_eq!(outside.unknown, LOST_VIEW);

        assert_eq!(groups_at(at(values)), Some([0, 0, 0]));
        assert_eq!(groups_at(0x10), None);
        assert_eq!(cleared(slot(1)).map(|a| a.start), Some(at(rays) + 64));
    }

    /// A list begun while a log is taken hands its notes to its segments, in order; one begun before has none.
    #[test]
    fn a_lists_notes_go_with_its_segments() {
        let buffer = test_buffer(1 << 16);
        let mut r = Recording::default();
        r.close_with(Vec::new());
        assert!(r.done[0].passes.is_none());
        r.passes = Some(Default::default());
        r.log_plain(Kind::Copy, &[side(buffer)], &[bytes(0x1000, 16)]);
        r.close_with(Vec::new());
        r.log_plain(Kind::Clear, &[], &[side(buffer), side(std::ptr::null())]);
        r.close_with(Vec::new());
        let kinds = |i: usize| r.done[i].passes.as_ref().unwrap().iter().map(|o| (o.kind.clone(), o.writes.len())).collect::<Vec<_>>();
        assert_eq!((kinds(1), kinds(2)), (vec![(Kind::Copy, 1)], vec![(Kind::Clear, 1)]));
    }
}
