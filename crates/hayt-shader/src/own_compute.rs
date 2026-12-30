//! Compute programs of our own, in Metal's language, for title programs whose translation does more work than
//! they need (adapted from earlier GPL-3.0-or-later projects, see NOTICE; their figures, on one M5, are not
//! measured here). The Metal backend compiles one in place of the translation's code and binds it exactly as it
//! would bind the translation: the same view heap, the same user data, the same static samplers. So a program is
//! taken only when its translation shows the interface the kernel was written against ([`replacement`]); anything
//! else, and a kernel Metal refuses, leaves the translation in place.
//!
//! The kernels are in `bridge/metal/own/`. The bytes made here are an `"HMSL"` envelope, laid out as the `"HAIR"` one (`emit::air::metallib`) with the
//! source in the library's place; the bridge compiles it (`bridge-pipelines.h`).

use crate::emit::{HostShader, VIEW_STRIDES};
use crate::emit::air::HAIR_MAGIC;
use crate::native::{ResourceType, RootType, UsedResource};

/// The envelope's magic.
pub const MSL_MAGIC: [u8; 4] = *b"HMSL";

const COMMON: &str = include_str!("../../../bridge/metal/own/common.metal");

/// What a static sampler of the translation has to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sampler {
    /// Linear within a level, clamped at the edges.
    LinearClamp,
    /// Linear within a level.
    Linear,
    /// The nearest texel.
    Point,
    /// The nearest texel, clamped at the edges.
    PointClamp,
    /// Clamped at the edges, whatever its filter (the kernel only gathers through it).
    Clamp,
}

/// The descriptors a kernel reaches through one table: the user-data dword that holds the table, and the byte
/// offsets in it of what it reads and of what it writes.
struct Table {
    user: u32,
    reads: &'static [u32],
    writes: &'static [u32],
}

struct Program {
    hash: &'static str,
    source: &'static str,
    /// The kernel's thread group.
    threads: [u32; 3],
    /// The translation's: exactly this, where the kernel relies on it (it takes pixels from the thread's place
    /// in the grid), else only as many threads in all.
    translated: Translation,
    tables: &'static [Table],
    samplers: &'static [Sampler],
    /// It reads typed buffers, so its translation asks the view-stride table (root SRV `t255`) each view's kind,
    /// except with `clean::TYPED_ONE`.
    typed: bool,
}

enum Translation {
    Group([u32; 3]),
    Threads(u32),
}

const PROGRAMS: [Program; 5] = [
    Program {
        hash: "488b12f581b37bfc",
        source: include_str!("../../../bridge/metal/own/hidden_pixels.metal"),
        threads: [8, 8, 1],
        translated: Translation::Group([8, 8, 1]),
        tables: &[Table { user: 5, reads: &[0, 32, 64, 96, 128, 160, 256], writes: &[192, 224] }],
        samplers: &[],
        typed: false,
    },
    Program {
        hash: "fd46520032208bed",
        source: include_str!("../../../bridge/metal/own/brightness_grid.metal"),
        threads: [8, 4, 1],
        translated: Translation::Threads(64),
        tables: &[
            Table { user: 4, reads: &[128], writes: &[] },
            Table { user: 5, reads: &[0, 32, 64, 128], writes: &[96] },
        ],
        samplers: &[Sampler::LinearClamp],
        typed: false,
    },
    Program {
        hash: "577248728544d74b",
        source: include_str!("../../../bridge/metal/own/light_and_haze.metal"),
        threads: [8, 8, 1],
        translated: Translation::Group([8, 8, 1]),
        tables: &[
            Table { user: 4, reads: &[32, 192, 256, 288, 512, 736, 1216, 2208, 2272, 2400, 2496, 3232], writes: &[] },
            Table { user: 5, reads: &[0, 32, 64, 96, 128, 160, 224], writes: &[192] },
        ],
        samplers: &[Sampler::Linear, Sampler::Point],
        typed: false,
    },
    Program {
        hash: "117143a278e9a631",
        source: include_str!("../../../bridge/metal/own/sky_occlusion.metal"),
        threads: [8, 8, 1],
        translated: Translation::Group([8, 8, 1]),
        tables: &[
            Table { user: 4, reads: &[1536, 1792, 2080, 3008, 3936], writes: &[] },
            Table { user: 5, reads: &[32, 64, 96, 128, 160, 256, 288], writes: &[192, 224] },
        ],
        samplers: &[Sampler::PointClamp, Sampler::Clamp],
        typed: true,
    },
    Program {
        hash: "8cb27ccf2d50c606",
        source: include_str!("../../../bridge/metal/own/probe_light.metal"),
        threads: [8, 8, 1],
        translated: Translation::Threads(64),
        tables: &[
            Table { user: 4, reads: &[736, 896, 1120, 1216, 2080, 2560], writes: &[] },
            Table {
                user: 5,
                reads: &[0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 512],
                writes: &[320, 352, 384, 416, 448],
            },
        ],
        samplers: &[Sampler::LinearClamp],
        typed: true,
    },
];

/// The user-data dwords of every program here: the table lists' layout has the samplers' table behind them.
const USER_DWORDS: u32 = 8;

/// Whether there is a kernel of our own for the program with this hash.
pub fn has(hash: &str) -> bool {
    PROGRAMS.iter().any(|p| p.hash == hash)
}

/// The programs there are kernels for.
pub fn hashes() -> impl Iterator<Item = &'static str> {
    PROGRAMS.iter().map(|p| p.hash)
}

/// The kernel for the program `hash`, as the envelope the bridge compiles, in place of its translation
/// (`host` and `used`, `hair` its Direct-AIR envelope). `None`: no kernel is written for it. An error says where
/// the translation's interface is not the one the kernel was written against. `plain_edges`: the title's screen
/// gradient is left out of the programs that make it (`HAYT_DARK_EDGES=0`), so the brightness grid leaves it
/// out too. `typed_one`: the translation was made with `clean::TYPED_ONE`.
pub fn replacement(
    hash: &str,
    host: &HostShader,
    used: &[UsedResource],
    hair: &[u8],
    plain_edges: bool,
    typed_one: bool,
) -> Option<Result<Vec<u8>, String>> {
    let p = PROGRAMS.iter().find(|p| p.hash == hash)?;
    Some(check(p, host, used, hair, typed_one).map(|()| built(p, plain_edges, typed_one)))
}

/// The envelope of the kernel for program `hash`, whatever its translation: for the GPU test
/// (`tools/tests/own-compute.sh`) and for [`replacement`], which checks the interface first.
pub fn payload(hash: &str, plain_edges: bool, typed_one: bool) -> Option<Vec<u8>> {
    PROGRAMS.iter().find(|p| p.hash == hash).map(|p| built(p, plain_edges, typed_one))
}

fn built(p: &Program, plain_edges: bool, typed_one: bool) -> Vec<u8> {
    let mut define = String::new();
    if plain_edges && p.hash == "fd46520032208bed" {
        define.push_str("#define NO_DARK_EDGES 1\n");
    }
    if typed_one {
        define.push_str("#define TYPED_ONE 1\n");
    }
    envelope(p.threads, &format!("{define}{COMMON}{}", p.source))
}

fn envelope(threads: [u32; 3], source: &str) -> Vec<u8> {
    const ENTRY: &str = "own_main";
    // Heaps 1 (resources) and 4 (the top-level buffer): the bridge binds those the reflection names.
    let json = format!("{{\"state\":{{\"tg_size\":[{},{},{}]}},\"heaps\":5}}", threads[0], threads[1], threads[2]);
    let mut out = Vec::with_capacity(16 + ENTRY.len() + json.len() + source.len());
    out.extend_from_slice(&MSL_MAGIC);
    for n in [ENTRY.len(), json.len(), source.len()] {
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
    out.extend_from_slice(ENTRY.as_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(source.as_bytes());
    out
}

/// The thread group a `"HAIR"` envelope's reflection names.
fn threads_of(hair: &[u8]) -> Option<[u32; 3]> {
    if hair.get(..4)? != HAIR_MAGIC {
        return None;
    }
    let word = |at: usize| hair.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize);
    let json = 16usize.checked_add(word(4)?)?;
    let text = std::str::from_utf8(hair.get(json..json.checked_add(word(8)?)?)?).ok()?;
    let list = text.split_once("\"tg_size\":[")?.1.split_once(']')?.0;
    let mut n = list.split(',').map(|v| v.trim().parse::<u32>());
    let out = [n.next()?.ok()?, n.next()?.ok()?, n.next()?.ok()?];
    n.next().is_none().then_some(out)
}

fn check(p: &Program, host: &HostShader, used: &[UsedResource], hair: &[u8], typed_one: bool) -> Result<(), String> {
    let srvs: &[u8] = if p.typed && !typed_one { &[VIEW_STRIDES] } else { &[] };
    if !host.root_cbvs.is_empty() || host.root_srvs != srvs || !host.root_uavs.is_empty() {
        return Err(format!("it binds root views other than {srvs:?}"));
    }
    let beyond = [
        ("title memory", host.memory || host.memory_writes),
        ("view addresses", host.view_addresses),
        ("the heap by index", host.heap || host.heap_writes),
        ("view marks", host.view_marks),
    ];
    if let Some((what, _)) = beyond.iter().find(|b| b.1) {
        return Err(format!("it takes {what}"));
    }
    if host.user_data_dwords() != USER_DWORDS {
        return Err(format!("{} user-data dwords, not {USER_DWORDS}", host.user_data_dwords()));
    }
    if let Some(u) = host.user_data.iter().find(|u| !matches!(u.root, RootType::Table | RootType::Constants)) {
        return Err(format!("user-data dword {} is a {:?}", u.index, u.root));
    }
    let threads = threads_of(hair).ok_or("no thread group in its reflection")?;
    let fits = match p.translated {
        Translation::Group(want) => threads == want,
        Translation::Threads(want) => threads.iter().product::<u32>() == want,
    };
    if !fits {
        return Err(format!("its thread group is {threads:?}"));
    }
    let mut written = Vec::new();
    for t in p.tables {
        let root = host
            .user_data
            .iter()
            .find(|u| u.index == t.user && u.root == RootType::Table && u.dword == 0)
            .map(|u| u.slot)
            .ok_or_else(|| format!("no table at user-data dword {}", t.user))?;
        let at = |u: &&UsedResource| u.root == RootType::Table && u.slot == root;
        let offsets: Vec<u32> = used.iter().filter(at).map(|u| u.table_offset_dwords * 4).collect();
        if let Some(off) = t.reads.iter().chain(t.writes).find(|off| !offsets.contains(off)) {
            return Err(format!("it names no descriptor at byte {off} of the table at dword {}", t.user));
        }
        let uavs = used.iter().filter(at).filter(|u| u.kind == ResourceType::Uav);
        for u in uavs.clone() {
            if !t.writes.contains(&(u.table_offset_dwords * 4)) {
                return Err(format!("it also writes byte {} of the table at dword {}", u.table_offset_dwords * 4, t.user));
            }
        }
        // The list makes its barriers for what the translation writes.
        if let Some(off) = t.writes.iter().find(|off| !uavs.clone().any(|u| u.table_offset_dwords * 4 == **off)) {
            return Err(format!("byte {off} of the table at dword {} is not one it writes", t.user));
        }
        written.push(root);
    }
    if let Some(u) = used.iter().find(|u| u.kind == ResourceType::Uav && !(u.root == RootType::Table && written.contains(&u.slot))) {
        return Err(format!("it writes through root parameter {}", u.slot));
    }
    if host.static_samplers.len() != p.samplers.len() {
        return Err(format!("{} immediate samplers, not {}", host.static_samplers.len(), p.samplers.len()));
    }
    for (n, (s, want)) in host.static_samplers.iter().zip(p.samplers).enumerate() {
        // `D3D12_FILTER`: bit 4 linear when shrunk, bit 2 when grown, bit 6 anisotropic.
        let linear = s.filter & 0x14 == 0x14 || s.filter & 0x40 != 0;
        let point = s.filter & 0x54 == 0;
        let fits = match want {
            // Address mode 3 is clamp.
            Sampler::LinearClamp => linear && s.address[..2] == [3, 3],
            Sampler::Linear => linear,
            Sampler::Point => point,
            Sampler::PointClamp => point && s.address[..2] == [3, 3],
            Sampler::Clamp => s.address[..2] == [3, 3],
        };
        // A comparison or a reduction filter is another thing altogether.
        if !fits || s.filter >> 7 != 0 {
            return Err(format!("immediate sampler {n} has filter {:#x} and addresses {:?}", s.filter, s.address));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::air::metallib::wrap_hair;
    use crate::emit::{StaticSampler, UserData};

    fn sampler(filter: u32) -> StaticSampler {
        StaticSampler {
            filter,
            address: [3; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod: 0.0,
            max_lod: 0.0,
        }
    }

    /// The interface a translation of program `p` would show: its tables at root parameters 7 and on.
    fn translation(p: &Program) -> (HostShader, Vec<UsedResource>, Vec<u8>) {
        let mut host = HostShader {
            stage: crate::native::HwStage::Cs,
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
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        };
        let mut used = Vec::new();
        for (n, t) in p.tables.iter().enumerate() {
            let slot = 7 + n as u8;
            host.user_data.push(UserData { index: t.user, slot, root: RootType::Table, dword: 0 });
            for (list, kind) in [(t.reads, ResourceType::Srv), (t.writes, ResourceType::Uav)] {
                used.extend(list.iter().map(|&off| UsedResource {
                    kind,
                    root: RootType::Table,
                    table_offset_dwords: off / 4,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot,
                }));
            }
        }
        // Dword 5 of the last: 8 dwords of user data.
        if !host.user_data.iter().any(|u| u.index == 5) {
            host.user_data.push(UserData { index: 5, slot: 0, root: RootType::Constants, dword: 0 });
        }
        host.static_samplers = p
            .samplers
            .iter()
            .map(|s| sampler(if matches!(s, Sampler::Point | Sampler::PointClamp) { 0 } else { 0x15 }))
            .collect();
        let group = match p.translated {
            Translation::Group(g) => g,
            Translation::Threads(n) => [n, 1, 1],
        };
        if p.typed {
            host.root_srvs = vec![VIEW_STRIDES];
        }
        (host, used, wrap_hair("main", group, b"MTLB"))
    }

    #[test]
    fn each_program_is_taken_with_its_interface() {
        for p in &PROGRAMS {
            let (host, used, hair) = translation(p);
            assert!(has(p.hash));
            let made = replacement(p.hash, &host, &used, &hair, false, false).unwrap().unwrap();
            assert_eq!(&made[..4], b"HMSL");
            let n = |at: usize| u32::from_le_bytes(made[at..at + 4].try_into().unwrap()) as usize;
            assert_eq!(16 + n(4) + n(8) + n(12), made.len());
            assert_eq!(&made[16..16 + n(4)], b"own_main");
            let json = std::str::from_utf8(&made[16 + n(4)..16 + n(4) + n(8)]).unwrap();
            let [x, y, z] = p.threads;
            assert!(json.contains(&format!("\"tg_size\":[{x},{y},{z}]")) && json.contains("\"heaps\":5"), "{json}");
        }
        let (host, used, hair) = translation(&PROGRAMS[0]);
        assert_eq!(replacement("0000000000000000", &host, &used, &hair, false, false), None);
    }

    /// The check against what Hayt's translator really says of a program: one that reads constant buffers and a
    /// texture and writes another through two tables at user-data dwords 4 and 5, with two immediate samplers.
    #[test]
    fn hayts_translation_of_such_a_program_passes() {
        let (host, used) = crate::emit::own_compute_tests::translated_tables();
        let hair = crate::emit::air::extract_hair_part(&host.dxil).expect("lowered to AIR");
        let p = Program {
            hash: "",
            source: "",
            threads: [32, 1, 1],
            translated: Translation::Group([32, 1, 1]),
            tables: &[
                Table { user: 4, reads: &[3232], writes: &[] },
                Table { user: 5, reads: &[32, 256], writes: &[192] },
            ],
            samplers: &[Sampler::LinearClamp, Sampler::PointClamp],
            typed: false,
        };
        check(&p, &host, &used, hair, false).unwrap();
    }

    #[test]
    fn the_screen_gradient_goes_out_of_the_grid_only() {
        let text = |p: &Program, plain| {
            let (host, used, hair) = translation(p);
            String::from_utf8_lossy(&replacement(p.hash, &host, &used, &hair, plain, false).unwrap().unwrap()).into_owned()
        };
        assert!(text(&PROGRAMS[1], true).contains("#define NO_DARK_EDGES 1\n"));
        assert!(!text(&PROGRAMS[1], false).contains("#define NO_DARK_EDGES"));
        assert!(!text(&PROGRAMS[0], true).contains("#define NO_DARK_EDGES"));
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn another_interface_leaves_the_translation() {
        let p = &PROGRAMS[2];
        let refused = |change: &dyn Fn(&mut HostShader, &mut Vec<UsedResource>, &mut Vec<u8>)| {
            let (mut host, mut used, mut hair) = translation(p);
            change(&mut host, &mut used, &mut hair);
            replacement(p.hash, &host, &used, &hair, false, false).unwrap().unwrap_err()
        };
        assert!(refused(&|h, _, _| h.root_srvs.push(255)).contains("root views"));
        // A typed program: the table's root view, or with `TYPED_ONE` none.
        let sky = &PROGRAMS[3];
        let (mut host, used, hair) = translation(sky);
        assert!(replacement(sky.hash, &host, &used, &hair, false, true).unwrap().is_err());
        host.root_srvs.clear();
        let made = replacement(sky.hash, &host, &used, &hair, false, true).unwrap().unwrap();
        assert!(String::from_utf8_lossy(&made).contains("#define TYPED_ONE 1\n"));
        assert!(replacement(sky.hash, &host, &used, &hair, false, false).unwrap().is_err());
        assert!(refused(&|h, _, _| h.view_marks = true).contains("view marks"));
        assert!(refused(&|h, _, _| h.memory = true).contains("title memory"));
        assert!(refused(&|h, _, _| h.user_data[0].index = 6).contains("no table at user-data dword 4"));
        assert!(refused(&|h, _, _| h.user_data.push(UserData { index: 9, slot: 0, root: RootType::Constants, dword: 0 }))
            .contains("12 user-data dwords"));
        assert!(refused(&|_, _, hair| *hair = wrap_hair("main", [64, 1, 1], b"MTLB")).contains("thread group"));
        // A descriptor it does not name, a write the kernel does not make, and one the translation does not.
        assert!(refused(&|_, used, _| used.retain(|u| u.table_offset_dwords != 2400 / 4)).contains("byte 2400"));
        assert!(refused(&|_, used, _| used.push(UsedResource { kind: ResourceType::Uav, ..used[0] })).contains("also writes"));
        assert!(refused(&|_, used, _| used.iter_mut().for_each(|u| u.kind = ResourceType::Srv)).contains("is not one it writes"));
        assert!(refused(&|h, _, _| h.static_samplers.swap(0, 1)).contains("sampler 0"));
        assert!(refused(&|h, _, _| h.static_samplers[1].filter = 0x80).contains("sampler 1"));
    }
}
