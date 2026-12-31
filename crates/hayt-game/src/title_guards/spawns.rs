//! Two orders the title leaves to chance in the ambient pool, whose places
//! hold what the spawner puts into the world:
//!
//! - A place is marked taken before its memory is there and before the thing
//!   in it is made. Whoever walks the pool in between reads through an
//!   address that is not written yet. The mark is made at the end now, by
//!   the call that stores the place's number in the finished thing.
//! - The job that clears the world does not wait for the job that spawns, so
//!   the two can run at once. It names the other now as one it waits for.

#[cfg(windows)]
use super::Title;
use super::asm::{Code, IF_ZERO, Label};
use super::{Print, Site, print};

/// The mark: `mov eax, [rcx+30h]; mov r8, [rcx+28h]; or [r8+r9*4], eax`,
/// with the pool in rcx and the place in r9.
const MARK: Site = Site { at: 0xE5_0F92, bytes: &[0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88] };
/// Its last instruction, the only one that writes, and a no-op as long.
const MARK_WRITE: usize = MARK.at + 7;
const NO_OP: [u8; 4] = [0x0F, 0x1F, 0x40, 0x00];
/// The call of [`STORE`] when the thing is made: rcx where its place's
/// number goes, rdx that number.
const FINISHED: Site = Site { at: 0xE5_1040, bytes: &[0xE8, 0xBB, 0x2E, 0x05, 0x04] };
/// `mov [rcx], rdx; ret`.
const STORE: Site = Site { at: 0x4EA_3F00, bytes: &[0x48, 0x89, 0x11, 0xC3] };
/// Where the title keeps the pool's address.
const POOL: usize = 0xA04_EC10;

/// The call of [`CURRENT_NODE`] when the clearing job was just added to the
/// graph, with the spawning job at [rsp+50h].
const CLEARER: Site = Site { at: 0x2E1_DD38, bytes: &[0xE8, 0xB3, 0xE4, 0x4C, 0xFE] };
const CURRENT_NODE: usize = 0x12E_C1F0;
const SPAWNER_AT: u32 = 0x50;
/// (rcx a job, edx 1): the job added last waits for that one.
const WAIT_FOR: usize = 0x190_2FD0;

/// What surrounds them, both functions of the graph, and where the spawning
/// job is put on the stack.
const AROUND: [Print; 6] = [
    print(0xE5_0F86, 30, 0xE26D_9574_57D5_D496),
    print(0xE5_1011, 62, 0x5401_5E05_79EC_8062),
    print(0x2E1_DB5F, 10, 0x27EC_07B2_57B7_2272),
    print(0x2E1_DCFB, 69, 0x278F_B772_C852_6DDF),
    print(WAIT_FOR, 16, 0x0809_4AD7_5723_9B26),
    print(CURRENT_NODE, 16, 0x28F7_4659_368B_B0B3),
];

/// In place of [`STORE`]: the same, then the mark, in one step others see
/// after all that was written before.
fn finished_stub(pool: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(STORE.bytes.split_last().expect("a return").1);
    code.load([0x48, 0xB8], pool).add(&[0x48, 0x8B, 0x00]); // mov rax, pool; mov rax, [rax]
    code.add(&[0x44, 0x8B, 0x40, 0x30]); // mov r8d, [rax+30h]
    code.add(&[0x48, 0x8B, 0x40, 0x28]); // mov rax, [rax+28h]
    code.add(&[0xF0, 0x44, 0x09, 0x04, 0x90, 0xC3]); // lock or [rax+rdx*4], r8d; ret
    code.done()
}

/// In place of [`CURRENT_NODE`]: [`WAIT_FOR`] of the spawning job, if there
/// is one, then the same.
fn clearer_stub(wait_for: usize, current_node: usize) -> Vec<u8> {
    let without = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
    code.add(&[0x48, 0x8B, 0x8C, 0x24]).add(&(SPAWNER_AT + 0x28 + 8).to_le_bytes()); // mov rcx, [rsp+..]
    code.add(&[0x48, 0x85, 0xC9]).when(IF_ZERO, without); // test rcx, rcx
    code.add(&[0xBA, 1, 0, 0, 0]).load([0x48, 0xB8], wait_for).add(&[0xFF, 0xD0]); // mov edx, 1; call
    code.here(without).add(&[0x48, 0x83, 0xC4, 0x28]).leave(current_node); // add rsp, 28h
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe {
        title.compare_prints(&AROUND)?;
        change_code(title)
    }
}

/// # Safety
/// As [`super::install`], with [`AROUND`] compared.
#[cfg(windows)]
unsafe fn change_code(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&MARK, &FINISHED, &STORE, &CLEARER]) }?;
    let stub = |at: usize, code: Vec<u8>| hayt_loader::place_stub(title.base + at, &code).map_err(|e| e.to_string());
    let finished = stub(FINISHED.at, finished_stub(title.address(POOL, 8)?))?;
    let clearer = stub(CLEARER.at, clearer_stub(title.base + WAIT_FOR, title.base + CURRENT_NODE))?;
    // SAFETY: compared above. Two calls to stubs that do what the functions
    // did and change only what a call may, and one write made a no-op.
    unsafe {
        title.together(|edits| {
            edits.call(FINISHED.at, finished)?;
            edits.patch(MARK_WRITE, &NO_OP)?;
            edits.call(CLEARER.at, clearer)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_are_of_the_functions_named() {
        for (site, to) in [(&FINISHED, STORE.at), (&CLEARER, CURRENT_NODE)] {
            let by = i32::from_le_bytes(site.bytes[1..].try_into().unwrap());
            assert_eq!((site.bytes[0], (site.at + 5).wrapping_add_signed(by as isize)), (0xE8, to));
        }
        assert_eq!(MARK_WRITE + NO_OP.len(), MARK.at + MARK.bytes.len());
    }

    #[cfg(windows)]
    #[test]
    fn a_place_is_marked_when_its_thing_is_made() {
        use crate::title_guards::testing::Image;
        let sites = [&MARK, &FINISHED, &STORE, &CLEARER];
        let image = Image::new(&sites);
        let mut marks = [1u32, 2, 4, 8];
        // The mask at 30h, the marks' address at 28h.
        let pool = [0, 0, 0, 0, 0, marks.as_mut_ptr() as u64, 0x100];
        image.write(POOL, &(pool.as_ptr() as u64).to_le_bytes());
        // mov r9, rdx; (the mark); mov rax, r8; ret
        image.write(MARK.at - 3, &[0x49, 0x89, 0xD1]);
        image.write(MARK.at + 11, &[0x4C, 0x89, 0xC0, 0xC3]);
        // sub rsp, 28h; (the call); add rsp, 28h; ret
        image.write(FINISHED.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
        image.write(FINISHED.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // sub rsp, 58h; mov [rsp+50h], rcx; (the call); add rsp, 58h; ret
        image.write(CLEARER.at - 9, &[0x48, 0x83, 0xEC, 0x58, 0x48, 0x89, 0x4C, 0x24, 0x50]);
        image.write(CLEARER.at + 5, &[0x48, 0x83, 0xC4, 0x58, 0xC3]);
        // The job waited for: add [rcx], edx; ret. The current one: mov eax, 77; ret.
        image.write(WAIT_FOR, &[0x01, 0x11, 0xC3]);
        image.write(CURRENT_NODE, &[0xB8, 77, 0, 0, 0, 0xC3]);
        image.refuses_other_code(&sites, change_code);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let run = |at: usize, first: usize, second: usize| unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(image.base + at)(first, second)
        };
        // SAFETY: the array above, written by the title's code.
        let marked = |i: usize| unsafe { (pool[5] as *const u32).add(i).read_volatile() };
        assert_eq!(run(MARK.at - 3, pool.as_ptr() as usize, 2), pool[5] as usize, "its registers as before");
        assert_eq!(marked(2), 4, "not yet");
        let mut number = 0u64;
        run(FINISHED.at - 4, &raw mut number as usize, 2);
        assert_eq!((number, marked(1), marked(2), marked(3)), (2, 2, 0x104, 8));
        let mut waits = 0u32;
        assert_eq!(run(CLEARER.at - 9, &raw mut waits as usize, 0), 77);
        assert_eq!(run(CLEARER.at - 9, 0, 0), 77);
        // SAFETY: as above.
        assert_eq!(unsafe { (&raw const waits).read_volatile() }, 1);
    }
}
