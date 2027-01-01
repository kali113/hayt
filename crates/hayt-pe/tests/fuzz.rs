//! Damaged and made-up PE images and import libraries must be answered, not
//! crash, hang or ask for huge allocations.

#[path = "../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;
#[path = "../../hayt-formats/tests/fuzz_common/pe.rs"]
mod pe;

use common::{Capped, Rng, run};
use hayt_pe::{ImageInfo, implib::ImportLibrary, layout};

#[global_allocator]
static ALLOC: Capped = Capped;

fn check(data: &[u8]) {
    if let Ok(info) = ImageInfo::parse(data) {
        for rva in [0, 0x1000, 0x1fff, u32::MAX] {
            info.rva_to_file_offset(rva);
        }
        info.import_count();
        if let Some(cv) = &info.codeview {
            cv.symbol_key();
        }
    }
    layout::section_headers_offset(data);
    layout::data_directory_offset(data, usize::MAX);
}

fn member(name: &str, body: &[u8], out: &mut Vec<u8>) {
    let header = format!(
        "{name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
        0,
        0,
        0,
        0,
        body.len()
    );
    out.extend(header.bytes());
    out.extend(body);
    if body.len() % 2 == 1 {
        out.push(b'\n');
    }
}

fn library() -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    member("/", &[0; 4], &mut out);
    member("//", b"long_member_name.dll\0", &mut out);
    for (i, names) in [&b"Func\0a.dll\0"[..], b"Data\0b.dll\0"].iter().enumerate() {
        let mut body = vec![0, 0, 0xff, 0xff, 0, 0, 0x64, 0x86, 0, 0, 0, 0];
        body.extend((names.len() as u32).to_le_bytes());
        body.extend([1, 0, (i as u8) << 2, 0]);
        body.extend(*names);
        member("a.dll/", &body, &mut out);
        member("/0", &body, &mut out);
    }
    out
}

#[test]
fn the_made_up_files_parse() {
    let info = ImageInfo::parse(&pe::image()).unwrap();
    assert_eq!(info.imports.len(), 1);
    assert_eq!(info.delay_imports.len(), 1);
    assert_eq!(info.exports.len(), 2);
    assert_eq!(info.tls.unwrap().callback_rvas.len(), 1);
    assert_eq!(ImportLibrary::parse(&library()).unwrap().imports.len(), 2);
}

#[test]
fn damaged_images_are_answered() {
    let seed = pe::image();
    run("pe image", 20_000, |_, rng: &mut Rng| {
        let mut data = seed.clone();
        rng.mutate(&mut data);
        check(&data);
        if rng.one_in(50) {
            let n = rng.below(2048);
            check(&rng.bytes(n));
        }
    });
}

#[test]
fn damaged_import_libraries_are_answered() {
    let seed = library();
    run("pe implib", 20_000, |_, rng| {
        let mut data = seed.clone();
        rng.mutate(&mut data);
        let _ = ImportLibrary::parse(&data);
    });
}
