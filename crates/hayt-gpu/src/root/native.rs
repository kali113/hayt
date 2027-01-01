//! Root signature blobs on a host with no `d3d12.dll`: the title's description written as the DXBC
//! container with one `RTS0` part that the PC runtime writes, and read back as a version 1.0
//! description.
//!
//! The part is little-endian 32-bit words: a header (version 1, 2 or 3 for 1.0, 1.1 and 1.2;
//! parameter count and offset; static sampler count and offset; flags); the parameters, 3 words each
//! (type, visibility, payload offset); their payloads (a descriptor table's is a count, an offset and
//! the ranges); then the static samplers, 13 words each (14 in 1.2, with flags).

use std::ffi::c_void;

use hayt_shader::emit::root::with_root_signature;

use super::{Desc, without_console_flags};
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid};

/// `ID3DBlob`.
const BLOB_IIDS: [Iid; 1] = [guid(0x8ba5_fb08, 0x5195, 0x40e2, [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02])];
/// `ID3D12RootSignatureDeserializer`.
const DESERIALIZER_IIDS: [Iid; 1] =
    [guid(0x34ab_647b, 0x3cc8, 0x46ac, [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46])];

/// More entries than a root signature can hold (it is 64 words) or any title declares.
const MOST: u32 = 4096;

const TABLE: u32 = 0;
const CONSTANTS: u32 = 1;
const SAMPLER_RANGE: u32 = 3;

/// `D3D12_ROOT_PARAMETER` (every version's: the union is 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Parameter {
    kind: u32,
    value: Value,
    visibility: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ranges {
    count: u32,
    at: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Value {
    table: Ranges,
    words: [u32; 4],
}

/// `container` of the `RTS0` part `words`.
fn container(words: &[u32]) -> Option<Vec<u8>> {
    let mut empty = [0u8; 32];
    empty[..4].copy_from_slice(b"DXBC");
    empty[20..24].copy_from_slice(&1u32.to_le_bytes());
    empty[24..28].copy_from_slice(&32u32.to_le_bytes());
    let part: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    with_root_signature(&empty, &part).ok()
}

/// # Safety
/// `at` points at `count` values, unless `count` is 0.
unsafe fn array<'a, T>(at: *const T, count: u32) -> Option<&'a [T]> {
    match count {
        0 => Some(&[]),
        _ if at.is_null() || count > MOST => None,
        // SAFETY: the caller's.
        _ => Some(unsafe { std::slice::from_raw_parts(at, count as usize) }),
    }
}

/// The `RTS0` words of `desc` in root signature version `version` (1, 2, 3).
///
/// # Safety
/// `desc`'s arrays are as long as it says.
unsafe fn words(version: u32, desc: &Desc) -> Option<Vec<u32>> {
    let (range_words, descriptor_words, sampler_words) = match version {
        1 => (5, 2, 13),
        2 => (6, 3, 13),
        3 => (6, 3, 14),
        _ => return None,
    };
    // SAFETY: the caller's.
    let parameters = unsafe { array(desc.parameters.cast::<Parameter>(), desc.parameter_count) }?;
    let header = 6;
    let mut out = vec![version, desc.parameter_count, header * 4, desc.sampler_count, 0, desc.flags];
    let table_at = out.len();
    out.resize(table_at + 3 * parameters.len(), 0);
    for (i, p) in parameters.iter().enumerate() {
        let payload = (out.len() * 4) as u32;
        out[table_at + 3 * i..table_at + 3 * i + 3].copy_from_slice(&[p.kind, p.visibility, payload]);
        // SAFETY: the member the parameter's type names.
        let value = unsafe { p.value.words };
        match p.kind {
            TABLE => {
                // SAFETY: a descriptor table.
                let Ranges { count, at: ranges } = unsafe { p.value.table };
                let length = count.checked_mul(range_words).filter(|_| count <= MOST)?;
                // SAFETY: the caller's: `count` ranges of `range_words` words.
                let ranges = unsafe { array(ranges, length) }?;
                out.extend([count, payload + 8]);
                if ranges.chunks(range_words as usize).any(|r| r[0] > SAMPLER_RANGE) {
                    return None;
                }
                out.extend_from_slice(ranges);
            }
            CONSTANTS => out.extend_from_slice(&value[..3]),
            2..=4 => out.extend_from_slice(&value[..descriptor_words]),
            _ => return None,
        }
    }
    let length = desc.sampler_count.checked_mul(sampler_words).filter(|_| desc.sampler_count <= MOST)?;
    // SAFETY: the caller's: `sampler_count` samplers of `sampler_words` words.
    let samplers = unsafe { array(desc.samplers.cast::<u32>(), length) }?;
    if !samplers.is_empty() {
        out[4] = (out.len() * 4) as u32;
        out.extend_from_slice(samplers);
    }
    Some(out)
}

#[repr(C)]
struct Blob {
    object: Object,
    data: Vec<u8>,
}

extern "system" fn buffer_pointer(this: This) -> *const u8 {
    // SAFETY: a `Blob` starts with its `Object`.
    unsafe { &*this.cast::<Blob>() }.data.as_ptr()
}
extern "system" fn buffer_size(this: This) -> usize {
    // SAFETY: as above.
    unsafe { &*this.cast::<Blob>() }.data.len()
}
extern "system" fn query_blob(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &BLOB_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release_blob(this: This) -> u32 {
    object::release_boxed::<Blob>(this)
}

static BLOB_TABLE: Table<5> = Table([
    query_blob as *const (),
    object::add_ref as *const (),
    release_blob as *const (),
    buffer_pointer as *const (),
    buffer_size as *const (),
]);

/// Writes `desc`'s blob to `out`; `error` (no message) is cleared.
///
/// # Safety
/// `desc`'s arrays are as long as it says; `out` and `error` are null or writable.
pub(super) unsafe fn serialize(version: u32, desc: &Desc, out: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
    if !error.is_null() {
        // SAFETY: writable.
        unsafe { error.write(std::ptr::null_mut()) };
    }
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: writable.
    unsafe { out.write(std::ptr::null_mut()) };
    // SAFETY: the caller's.
    let Some(data) = (unsafe { words(version, &without_console_flags(*desc)) }).and_then(|w| container(&w)) else {
        tracing::warn!(version, "a root signature description that cannot be serialized");
        return E_INVALIDARG;
    };
    let blob = Box::new(Blob { object: Object::new(&BLOB_TABLE), data });
    object::hand_out(ROOT_SIGNATURE, blob, &BLOB_IIDS[0], &BLOB_IIDS, out.cast())
}

/// A version 1.0 description and what its pointers point at.
#[repr(C)]
struct Deserializer {
    object: Object,
    desc: Desc,
    parameters: Vec<Parameter>,
    ranges: Vec<Vec<u32>>,
    samplers: Vec<u32>,
}

/// The `RTS0` part of a container of `blob`'s length.
fn part(blob: &[u8]) -> Option<&[u8]> {
    let word = |at: usize| Some(u32::from_le_bytes(blob.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize);
    if blob.get(..4) != Some(b"DXBC") || word(24) != Some(blob.len()) {
        return None;
    }
    (0..word(28)?.min(MOST as usize)).find_map(|i| {
        let at = word(32 + 4 * i)?;
        let size = word(at.checked_add(4)?)?;
        let data = blob.get(at + 8..(at + 8).checked_add(size)?)?;
        (blob.get(at..at + 4) == Some(b"RTS0")).then_some(data)
    })
}

/// `blob` read back, later versions' extra flags dropped (a version 1.0 description has none).
fn read(blob: &[u8]) -> Option<Box<Deserializer>> {
    let data = part(blob)?;
    let words: Vec<u32> = data.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // `count` words at byte offset `at`.
    let slice = |at: u32, count: u32| words.get(at as usize / 4..(at as usize / 4).checked_add(count as usize)?);
    let &[version @ 1..=3, count, at, sampler_count, sampler_at, flags] = slice(0, 6)? else {
        return None;
    };
    if count > MOST || sampler_count > MOST {
        return None;
    }
    let mut parameters = Vec::new();
    let mut ranges = Vec::new();
    for i in 0..count {
        let &[kind, visibility, payload] = slice(at.checked_add(12 * i)?, 3)? else {
            return None;
        };
        let mut value = Value { words: [0; 4] };
        match kind {
            TABLE => {
                let &[n, ranges_at] = slice(payload, 2)? else {
                    return None;
                };
                if n > MOST {
                    return None;
                }
                let stride = if version == 1 { 5 } else { 6 };
                let mut list = Vec::new();
                for range in slice(ranges_at, n * stride)?.chunks(stride as usize) {
                    // Type, count, register, space, then the offset (last in both layouts).
                    list.extend_from_slice(&range[..4]);
                    list.push(range[stride as usize - 1]);
                }
                value.table = Ranges { count: n, at: list.as_ptr() };
                ranges.push(list);
            }
            CONSTANTS => value = Value { words: { let w = slice(payload, 3)?; [w[0], w[1], w[2], 0] } },
            2..=4 => value = Value { words: { let w = slice(payload, 2)?; [w[0], w[1], 0, 0] } },
            _ => return None,
        }
        parameters.push(Parameter { kind, value, visibility });
    }
    let stride = if version == 3 { 14 } else { 13 };
    let mut samplers = Vec::new();
    for sampler in slice(sampler_at, sampler_count * stride)?.chunks(stride as usize) {
        samplers.extend_from_slice(&sampler[..13]);
    }
    let desc = Desc {
        parameter_count: count,
        parameters: parameters.as_ptr().cast(),
        sampler_count,
        samplers: samplers.as_ptr().cast(),
        flags,
    };
    // The vectors' contents stay where they are when the vectors move into the box.
    Some(Box::new(Deserializer { object: Object::new(&DESERIALIZER_TABLE), desc, parameters, ranges, samplers }))
}

extern "system" fn description(this: This) -> *const Desc {
    // SAFETY: a `Deserializer` starts with its `Object`.
    unsafe { &raw const (*this.cast::<Deserializer>()).desc }
}
extern "system" fn query_deserializer(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &DESERIALIZER_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release_deserializer(this: This) -> u32 {
    object::release_boxed::<Deserializer>(this)
}

static DESERIALIZER_TABLE: Table<4> = Table([
    query_deserializer as *const (),
    object::add_ref as *const (),
    release_deserializer as *const (),
    description as *const (),
]);

/// # Safety
/// `blob` is `size` bytes; `iid` is an interface id and `out` is writable.
pub(super) unsafe fn deserialize(blob: *const u8, size: usize, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: the caller's bytes.
    let Some(read) = read(unsafe { std::slice::from_raw_parts(blob, size) }) else {
        return E_INVALIDARG;
    };
    object::hand_out(ROOT_SIGNATURE, read, iid, &DESERIALIZER_IIDS, out.cast())
}
