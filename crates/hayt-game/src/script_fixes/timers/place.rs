//! The stubs and the clock put into the supported build.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Cipher, IN_PLACE, OUR_CODES, TIMING, TITLE_CODES, Timing, field_stub, load_stub};
use crate::title_guards::Title;

/// The one call that runs all scripts for a frame, and what it calls.
const UPDATE_CALL: (usize, [u8; 5]) = (0x29E_D097, [0xE8, 0x74, 0xF0, 0x3F, 0x01]);
const UPDATE: usize = 0x3DE_C110;
/// The title's load of its frame time (seconds, `f32`), and where that is.
const STEP_LOAD: (usize, [u8; 6]) = (0x14_12F0, [0x8B, 0x2D, 0x7E, 0x24, 0x80, 0x0A]);
const STEP: usize = 0xA94_3774;
/// The interpreter's load of its table of codes, and the table.
const TABLE_LOAD: (usize, [u8; 7]) = (0x3DE_25D7, [0x4C, 0x8D, 0x25, 0x22, 0x13, 0x77, 0x02]);
const TABLE: usize = 0x655_3900;
/// The unscrambling of operands: the load of the factor, the exclusive or with
/// the key and the choice of each product's low byte. All name data by a
/// displacement from their end.
const FACTOR_LOAD: (usize, [u8; 5]) = (0x3DE_257D, [0xC4, 0xE2, 0x79, 0x79, 0x35]);
const KEY_XOR: (usize, [u8; 4]) = (0x3DE_264B, [0xC5, 0xF9, 0xEF, 0x05]);
const LOW_BYTES: (usize, [u8; 5]) = (0x3DE_265C, [0xC4, 0xE2, 0x79, 0x00, 0x05]);
/// The multiplication that makes a code of the two bytes.
const CODE_MULTIPLY: (usize, [u8; 6]) = (0x3DE_2671, [0x69, 0xC0, 0x15, 0x33, 0x00, 0x00]);
/// Where the interpreter goes on after three bytes, and after the word's load.
const NEXT_OF_3: (usize, [u8; 5]) = (0x3DE_263C, [0xC5, 0xFB, 0x10, 0x46, 0x03]);
const NEXT_OF_6: (usize, [u8; 5]) = (0x3DE_6FB7, [0x49, 0x83, 0x45, 0x00, 0x08]);
/// The handlers of the title's three codes, and of the three of ours.
const TITLE_HANDLERS: [(usize, &[u8]); 3] = [
    (
        0x3DE_5430,
        &[
            0x0F, 0xB6, 0x44, 0x24, 0x30, 0x49, 0x8B, 0x4D, 0x00, 0x48, 0x89, 0x01,
        ],
    ),
    (
        0x3DE_441A,
        &[0x8B, 0x44, 0x24, 0x30, 0x49, 0x8B, 0x4D, 0x00, 0x89, 0x01],
    ),
    (
        0x3DE_6D87,
        &[
            0x49, 0x8B, 0x45, 0x00, 0x0F, 0xB6, 0x54, 0x24, 0x30, 0x48, 0x8B, 0x48, 0xF8,
        ],
    ),
];
const OUR_HANDLERS: [(usize, &[u8]); 3] = [
    (0x3DE_365D, &[0x48, 0x8B, 0x45, 0x48, 0x49, 0x89, 0xF7]),
    (
        0x3DE_3EC1,
        &[0x0F, 0xB7, 0x44, 0x24, 0x30, 0x49, 0x8B, 0x4D, 0x00],
    ),
    (
        0x3DE_52E2,
        &[0x49, 0x8B, 0x45, 0x00, 0x0F, 0xB7, 0x48, 0xF8],
    ),
];

type Update = extern "system" fn(u64) -> u64;

static TITLE_UPDATE: AtomicUsize = AtomicUsize::new(0);
static TITLE_STEP: AtomicUsize = AtomicUsize::new(0);

/// In place of the call at [`UPDATE_CALL`].
extern "system" fn update(flag: u64) -> u64 {
    if let Some(timing) = TIMING.get() {
        // SAFETY: a `f32` of the title's image, compared by the instruction
        // that loads it; its timer wrote it before this frame's work began.
        timing.frame(unsafe { (TITLE_STEP.load(Ordering::Acquire) as *const f32).read_volatile() });
    }
    // SAFETY: the title's function, stored before the call was aimed here.
    let title =
        unsafe { std::mem::transmute::<usize, Update>(TITLE_UPDATE.load(Ordering::Acquire)) };
    title(flag)
}

/// # Safety
/// `title` is the mapped image.
unsafe fn bytes<'a>(title: Title, at: usize, len: usize) -> Result<&'a [u8], String> {
    let address = title.address(at, len)?;
    // SAFETY: inside the mapped image, by the check above.
    Ok(unsafe { std::slice::from_raw_parts(address as *const u8, len) })
}

/// Compares everything, then puts the stubs into the interpreter's table and
/// the clock before the scripts' update.
///
/// # Safety
/// `title` is the mapped image; no title thread runs yet.
pub(in crate::script_fixes) unsafe fn install(title: Title) -> Result<(), String> {
    let other = |at: usize| format!("title+{at:#x} is not the code this was written for");
    let same = |at: usize, expected: &[u8]| {
        // SAFETY: `title` is the mapped image, by contract.
        (unsafe { bytes(title, at, expected.len()) }? == expected)
            .then_some(())
            .ok_or_else(|| other(at))
    };
    for (at, expected) in [
        (UPDATE_CALL.0, &UPDATE_CALL.1[..]),
        (STEP_LOAD.0, &STEP_LOAD.1),
        (TABLE_LOAD.0, &TABLE_LOAD.1),
    ] {
        same(at, expected)?;
    }
    for (at, expected) in [
        (CODE_MULTIPLY.0, &CODE_MULTIPLY.1[..]),
        (NEXT_OF_3.0, &NEXT_OF_3.1),
        (NEXT_OF_6.0, &NEXT_OF_6.1),
    ] {
        same(at, expected)?;
    }
    for (at, expected) in TITLE_HANDLERS.into_iter().chain(OUR_HANDLERS) {
        same(at, expected)?;
    }
    // The data an instruction of `len` bytes names, at least `size` of it.
    let named = |(at, start): (usize, &[u8]), size: usize| {
        same(at, start)?;
        let len = start.len() + 4;
        // SAFETY: `title` is the mapped image, by contract.
        let end = unsafe { bytes(title, at, len) }?;
        let by = i32::from_le_bytes(end[start.len()..].try_into().expect("four bytes"));
        let data = (at + len)
            .checked_add_signed(by as isize)
            .ok_or_else(|| other(at))?;
        // SAFETY: `title` is the mapped image, by contract.
        unsafe { bytes(title, data, size) }
    };
    let factor = named((FACTOR_LOAD.0, &FACTOR_LOAD.1), 2)?[0];
    let key = named((KEY_XOR.0, &KEY_XOR.1), 8)?
        .try_into()
        .expect("eight bytes");
    if named((LOW_BYTES.0, &LOW_BYTES.1), 8)? != [0, 2, 4, 6, 8, 10, 12, 14] || factor % 2 == 0 {
        return Err(other(LOW_BYTES.0));
    }
    let mut places = [(0, 0, 0); 3];
    for (i, place) in places.iter_mut().enumerate() {
        for (code, handler) in [
            (TITLE_CODES[i], TITLE_HANDLERS[i].0),
            (OUR_CODES[i], OUR_HANDLERS[i].0),
        ] {
            let at = TABLE + usize::from(code) * 8;
            // SAFETY: by contract.
            if unsafe { bytes(title, at, 8) }? != ((title.base + handler) as u64).to_le_bytes() {
                return Err(format!(
                    "title+{at:#x} is not the table this was written for"
                ));
            }
        }
        *place = (
            TABLE + usize::from(OUR_CODES[i]) * 8,
            title.base + OUR_HANDLERS[i].0,
            i,
        );
    }

    let timing = TIMING.get_or_init(|| Timing::new(Cipher { key, factor }));
    let values = timing.values.as_ptr() as usize;
    let mut stubs = load_stub(values, title.base + NEXT_OF_3.0, true);
    let word = stubs.len();
    stubs.extend(load_stub(values, title.base + NEXT_OF_6.0, false));
    let field = stubs.len();
    stubs.extend(field_stub(
        timing.fields.as_ptr() as usize,
        title.base + NEXT_OF_3.0,
    ));
    let page = hayt_loader::place_stub(title.base + TABLE, &stubs).map_err(|e| e.to_string())?;

    TITLE_UPDATE.store(title.base + UPDATE, Ordering::Release);
    TITLE_STEP.store(title.base + STEP, Ordering::Release);
    // SAFETY: a direct call, compared; the hook takes and answers the same.
    // No script runs before the title starts.
    unsafe {
        hayt_loader::call_site(
            title.base + UPDATE_CALL.0,
            &UPDATE_CALL.1,
            update as *const () as usize,
        )
        .map_err(|e| e.to_string())?;
        for ((at, was, _), stub) in places.into_iter().zip([0, word, field]) {
            hayt_loader::patch(
                title.base + at,
                &(was as u64).to_le_bytes(),
                &((page + stub) as u64).to_le_bytes(),
            )
            .map_err(|e| e.to_string())?;
        }
    }
    IN_PLACE.store(true, Ordering::Release);
    Ok(())
}
