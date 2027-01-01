//! An animation's simulated parts are found through two tables of pointers
//! into its lists, made anew when a mark says so. The title reads the tables of
//! colliders without looking at the mark, moves the lists in places without
//! setting it, and does not set it for a thing whose colliders are all
//! borrowed: the tables then name freed memory. The mark is looked at and set
//! in each of these places now. Adapted from earlier GPL-3.0-or-later projects
//! (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::{Code, IF_NOT_ZERO, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// `mov ebx, [rcx+78h]; mov r14, [rcx+80h]; mov rsi, r8; mov rdi, rdx`: the
/// reading of the table of colliders.
const READ: Site = Site {
    at: 0x4F0_1507,
    bytes: &[0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7],
};
/// The title's making of both tables, by its first instructions.
const REMAKE: Site =
    Site { at: 0x509_0B80, bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53] };

/// The mark, in the byte at `+204h` of the parts' owner.
const MARK: u8 = 0x40;

/// The two places that move a list and return: `mov [rdi+8], ..; mov [rdi],
/// esi`, and the list's place in its owner.
const MOVED: [(Site, u32); 2] = [
    (Site { at: 0x1FC_9847, bytes: &[0x48, 0x89, 0x5F, 0x08, 0x89, 0x37] }, 0xC8),
    (Site { at: 0x1D3_DB0B, bytes: &[0x48, 0x89, 0x47, 0x08, 0x89, 0x37] }, 0x98),
];
/// The list of colliders, whose owner's parent has tables of them too.
const COLLIDERS: u32 = 0xC8;

/// Four places that move a list inside one function: `mov [r15+..], rax;
/// mov [r15+..], esi`, then `mov rax, [rdi+8]; mov r15, [rax+40h]`, which
/// loads r15 with what it holds.
const MOVED_INSIDE: [Site; 4] = [
    inside(
        0x2B9_9E8B,
        &[
            0x49, 0x89, 0x87, 0xB0, 0, 0, 0, 0x41, 0x89, 0xB7, 0xA8, 0, 0, 0, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78,
            0x40,
        ],
    ),
    inside(0x2B9_9F24, SECOND_LIST),
    inside(0x2B9_9FA7, SECOND_LIST),
    inside(0x2B9_A027, SECOND_LIST),
];
const SECOND_LIST: &[u8] = &[
    0x49, 0x89, 0x87, 0x90, 0, 0, 0, 0x41, 0x89, 0xB7, 0x88, 0, 0, 0, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40,
];
const fn inside(at: usize, bytes: &'static [u8]) -> Site {
    Site { at, bytes }
}
/// Behind the two stores: `or byte [r15+204h], 40h` over the needless load.
const STORES: usize = 14;
const SET_MARK: [u8; 8] = [0x41, 0x80, 0x8F, 0x04, 0x02, 0x00, 0x00, MARK];

/// Four helpers that add to a list: `cmp dword [..+0CCh], 0; .. je` past the
/// setting of the mark, and where that `je` is.
const ADDS: [(Site, usize); 4] = [
    (
        Site {
            at: 0x60_46D8,
            bytes: &[
                0x83, 0xB9, 0xCC, 0, 0, 0, 0, 0x48, 0x89, 0xCE, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0, 0, MARK,
            ],
        },
        10,
    ),
    (Site { at: 0x86_95BC, bytes: ADD_RSI }, 7),
    (Site { at: 0x42A_805A, bytes: ADD_RSI }, 7),
    (Site { at: 0x42A_8240, bytes: ADD_RSI }, 7),
];
const ADD_RSI: &[u8] = &[0x83, 0xBE, 0xCC, 0, 0, 0, 0, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0, 0, MARK];

/// In place of [`READ`]: with the mark set, the title's own making of the
/// tables first, called as the title calls it where it looks at the mark.
#[cfg(any(windows, test))]
fn read_stub(remake: usize, back: usize) -> Vec<u8> {
    let (marked, read, alone) = (Label(0), Label(1), Label(2));
    let mut code = Code::default();
    code.add(&[0xF6, 0x81, 0x04, 0x02, 0x00, 0x00, MARK]).when(IF_NOT_ZERO, marked); // test byte [rcx+204h], 40h
    code.here(read).add(READ.bytes).leave(back);
    code.here(marked).add(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51]); // push rcx, rdx, r8, r9
    code.add(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 30h
    // mov rax, [rcx+0E8h]: a child's colliders count too.
    code.add(&[0x48, 0x8B, 0x81, 0xE8, 0, 0, 0, 0x48, 0x85, 0xC0]).when(IF_ZERO, alone);
    code.add(&[0x48, 0x05, 0xC8, 0, 0, 0]); // add rax, 0C8h
    code.here(alone).add(&[0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp+28h], rax
    code.add(&[0x48, 0x8D, 0x81, 0xC8, 0, 0, 0, 0x48, 0x89, 0x44, 0x24, 0x20]); // lea rax, [rcx+0C8h]; mov [rsp+20h], rax
    code.add(&[0x48, 0x8D, 0x91, 0x88, 0, 0, 0]); // lea rdx, [rcx+88h]
    code.add(&[0x4C, 0x8D, 0x81, 0x98, 0, 0, 0]); // lea r8, [rcx+98h]
    code.add(&[0x4C, 0x8D, 0x89, 0xA8, 0, 0, 0]); // lea r9, [rcx+0A8h]
    code.add(&[0x48, 0x83, 0xC1, 0x68]); // add rcx, 68h
    code.load([0x48, 0xB8], remake).add(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x30]); // call; add rsp, 30h
    code.add(&[0x41, 0x59, 0x41, 0x58, 0x5A, 0x59]); // pop r9, r8, rdx, rcx
    code.add(&[0x80, 0xA1, 0x04, 0x02, 0x00, 0x00, !MARK]); // and byte [rcx+204h], 0BFh
    // Back to the read: xor eax, eax; test al, al; jz
    code.add(&[0x31, 0xC0, 0x84, 0xC0]).when(IF_ZERO, read);
    code.done()
}

/// In place of one of [`MOVED`], with the list at rdi: the two stores, then
/// the mark, on the parent too for the colliders.
#[cfg(any(windows, test))]
fn moved_stub(stores: &[u8], list: u32, back: usize) -> Vec<u8> {
    let done = Label(0);
    let mut code = Code::default();
    code.add(stores).add(&[0x80, 0x8F]).add(&(0x204 - list).to_le_bytes()).add(&[MARK]); // or byte [rdi+..], 40h
    if list == COLLIDERS {
        // push rax; mov rax, [rdi+28h]: the owner's +0F0h, its parent
        code.add(&[0x50, 0x48, 0x8B, 0x47, 0x28, 0x48, 0x85, 0xC0]).when(IF_ZERO, done);
        code.add(&[0x80, 0x88, 0x04, 0x02, 0x00, 0x00, MARK]); // or byte [rax+204h], 40h
        code.here(done).add(&[0x58]); // pop rax
    }
    code.leave(back);
    code.done()
}

fn sites() -> Vec<&'static Site> {
    const STATIC_MOVED: &[(Site, u32); 2] = &MOVED;
    const STATIC_INSIDE: &[Site; 4] = &MOVED_INSIDE;
    const STATIC_ADDS: &[(Site, usize); 4] = &ADDS;
    let mut sites: Vec<&'static Site> = vec![&READ, &REMAKE];
    sites.extend(STATIC_MOVED.iter().map(|m| &m.0));
    sites.extend(STATIC_INSIDE);
    sites.extend(STATIC_ADDS.iter().map(|a| &a.0));
    sites
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&sites()) }?;
    // SAFETY: whole instructions, compared above, which no branch enters but
    // at the first. The stack at the read is aligned for a call. Behind each
    // place the title sets the flags anew before it reads them.
    unsafe {
        title.together(|edits| {
            let read = read_stub(title.base + REMAKE.at, title.base + READ.at + READ.bytes.len());
            edits.jump(READ.at, READ.bytes.len(), &read)?;
            for (site, list) in &MOVED {
                let stub = moved_stub(site.bytes, *list, title.base + site.at + site.bytes.len());
                edits.jump(site.at, site.bytes.len(), &stub)?;
            }
            for site in &MOVED_INSIDE {
                edits.patch(site.at + STORES, &SET_MARK)?;
            }
            for (site, jump) in &ADDS {
                edits.patch(site.at + jump, &[0x90, 0x90])?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_changes_fit_where_they_go() {
        for site in &MOVED_INSIDE {
            assert_eq!(site.bytes.len(), STORES + SET_MARK.len());
        }
        for (site, jump) in &ADDS {
            assert_eq!(site.bytes[*jump..*jump + 2], [0x74, 0x07]);
        }
        assert!(read_stub(1, 2).len() <= 256);
        assert_eq!(sites().len(), 12);
    }

    #[cfg(windows)]
    use std::sync::Mutex;

    /// What the made-up making of the tables was asked with, as offsets from
    /// the owner, and the child's list.
    #[cfg(windows)]
    static ASKED: Mutex<Vec<[usize; 6]>> = Mutex::new(Vec::new());

    #[cfg(windows)]
    extern "system" fn remake(a: *mut u8, b: usize, c: usize, d: usize, e: usize, f: usize) {
        let owner = a as usize - 0x68;
        ASKED.lock().unwrap().push([a as usize - owner, b - owner, c - owner, d - owner, e - owner, f]);
        // SAFETY: the test's own owner, which has a table's count there.
        unsafe { a.add(0x10).cast::<u32>().write(9) };
    }

    #[cfg(windows)]
    #[test]
    fn the_mark_is_looked_at_and_set() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&sites());
        // push rbx, rsi, rdi, r14, r15
        let keep = [0x53, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57];
        // pop r15, r14, rdi, rsi, rbx; ret
        let back = [0x41, 0x5F, 0x41, 0x5E, 0x5F, 0x5E, 0x5B, 0xC3];
        // The read: sub rsp, 20h; answers ebx.
        let read_in = [&keep[..], &[0x48, 0x83, 0xEC, 0x20]].concat();
        image.write(READ.at - read_in.len(), &read_in);
        image.write(READ.at + READ.bytes.len(), &[&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20][..], &back].concat());
        // A list moved: mov rdi, rcx; mov rbx, rdx; mov rax, rdx; xor esi, esi
        let moved_in = [&keep[..], &[0x48, 0x89, 0xCF, 0x48, 0x89, 0xD3, 0x48, 0x89, 0xD0, 0x31, 0xF6]].concat();
        for (site, _) in &MOVED {
            image.write(site.at - moved_in.len(), &moved_in);
            image.write(site.at + site.bytes.len(), &back);
        }
        // A list moved inside: mov r15, rcx; mov rax, rdx; xor esi, esi; mov rdi, r8. Then mov rax, r15.
        let inside_in = [&keep[..], &[0x49, 0x89, 0xCF, 0x48, 0x89, 0xD0, 0x31, 0xF6, 0x4C, 0x89, 0xC7]].concat();
        for site in &MOVED_INSIDE {
            image.write(site.at - inside_in.len(), &inside_in);
            image.write(site.at + site.bytes.len(), &[&[0x4C, 0x89, 0xF8][..], &back].concat());
        }
        // An add: mov rsi, rcx (the first does it itself)
        let add_in = [&keep[..], &[0x48, 0x89, 0xCE]].concat();
        for (site, _) in &ADDS {
            image.write(site.at - add_in.len(), &add_in);
            image.write(site.at + site.bytes.len(), &back);
        }
        image.refuses_other_code(&sites(), place);
        // The made-up making of the tables: the title's pushes undone, then
        // jmp to ours.
        let mut made = vec![0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0x48, 0xB8];
        made.extend((remake as *const () as u64).to_le_bytes());
        made.extend([0xFF, 0xE0]);
        image.write(REMAKE.at + REMAKE.bytes.len(), &made);
        #[repr(C, align(16))]
        struct Owner([u8; 0x210]);
        let call = |at: usize, a: *mut u8, b: u64, c: u64| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*mut u8, u64, u64) -> u64>(image.base + at)(a, b, c)
            }
        };
        let mut owner = Owner([0; 0x210]);
        let mut parent = Owner([0; 0x210]);
        let at = owner.0.as_mut_ptr();
        let dirty = |o: &Owner| o.0[0x204] & MARK != 0;
        let read = READ.at - read_in.len();
        (owner.0[0x78], owner.0[0x204]) = (3, MARK | 1);
        assert_eq!(call(read, at, 0, 0) as u32, 3, "the old table, marked as out of date");
        // A list moved inside: the title leaves the mark as it was.
        let holds: [u64; 9] = [0, 0, 0, 0, 0, 0, 0, 0, at as u64];
        let chain: [u64; 2] = [0, holds.as_ptr() as u64];
        owner.0[0x204] = 0;
        let inside = MOVED_INSIDE[1].at - inside_in.len();
        assert_eq!(call(inside, at, 0x1234, chain.as_ptr() as u64), at as u64);
        assert!(!dirty(&owner));
        let add = ADDS[1].0.at - add_in.len();
        call(add, at, 0, 0);
        assert!(!dirty(&owner), "no colliders of its own: not marked");
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        for (site, _) in &ADDS {
            owner.0[0x204] = 1;
            call(site.at - add_in.len(), at, 0, 0);
            assert_eq!(owner.0[0x204], MARK | 1, "{:#x}", site.at);
        }
        for site in &MOVED_INSIDE {
            owner.0[0x204] = 0;
            assert_eq!(call(site.at - inside_in.len(), at, 0x1234, chain.as_ptr() as u64), at as u64);
            assert!(dirty(&owner), "{:#x}", site.at);
        }
        for (site, list) in &MOVED {
            let list = *list as usize;
            (owner.0[0x204], parent.0[0x204]) = (0, 0);
            let above = parent.0.as_mut_ptr() as u64;
            owner.0[0xF0..0xF8].copy_from_slice(&above.to_le_bytes());
            // SAFETY: inside the owner.
            call(site.at - moved_in.len(), unsafe { at.add(list) }, 0x5678, 0);
            assert_eq!(owner.0[list + 8..list + 16], 0x5678u64.to_le_bytes(), "as the title stores");
            assert!(dirty(&owner));
            assert_eq!(dirty(&parent), list == COLLIDERS as usize);
        }
        // The read makes the tables anew when marked, with the title's
        // arguments, and reads the new one.
        owner.0[0xE8..0xF8].fill(0);
        (owner.0[0x78], owner.0[0x204]) = (3, MARK | 1);
        assert_eq!((call(read, at, 0, 0) as u32, owner.0[0x204]), (9, 1));
        assert_eq!(call(read, at, 0, 0) as u32, 9);
        assert_eq!(*ASKED.lock().unwrap(), [[0x68, 0x88, 0x98, 0xA8, 0xC8, 0]]);
        let child = Owner([0; 0x210]);
        owner.0[0xE8..0xF0].copy_from_slice(&(child.0.as_ptr() as u64).to_le_bytes());
        // SAFETY: inside the owner.
        unsafe { at.add(0x204).write(MARK) };
        call(read, at, 0, 0);
        assert_eq!(ASKED.lock().unwrap()[1][5], child.0.as_ptr() as usize + 0xC8);
    }
}
