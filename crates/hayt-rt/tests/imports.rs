//! Binding a lifted image the way the loader binds a native one: `NativeImage::map` places and relocates it,
//! the tests' binder fills its IAT, and what nobody serves (a name, an ordinal) is stubbed to return 0
//! rather than refused.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::host::{self, Host, Unserved};
use hayt_native_loader::{NativeImage, call_win64};

#[test]
fn a_native_image_binds_with_stubs_for_the_unserved() {
    let (pe, dylib) = common::build("bindprobe", "bindprobe.c", &["kernel32", "notserved"], &[]);
    hayt_rt::open(&dylib).expect("open");
    let image = NativeImage::map(&pe, None).expect("map");
    // SAFETY: the image stays mapped for the process.
    unsafe { hayt_rt::attach_image(image.base() as *mut u8, image.len()).unwrap() };
    let report = host::bind_imports(&image, &Host::default(), Unserved::ReturnZero);
    assert_eq!(report.host, 1, "{report:?}");
    let mut missing: Vec<_> = report.missing.iter().map(|m| (m.0.as_str(), m.1.as_str())).collect();
    missing.sort();
    assert_eq!(missing.len(), 2, "{missing:?}");
    assert!(missing.iter().any(|m| m.1 == "NotServedByName"), "{missing:?}");
    assert!(missing.iter().any(|m| m.1.contains('9')), "ordinal 9: {missing:?}");

    host::install();
    // SAFETY: exports of the lifted image taking no arguments.
    let call = |name: &str| unsafe { call_win64(image.export(name).unwrap(), &[]) };
    // The served import reaches the host: the platform's thread id, the same one the host reports.
    let tid = call("probe_served") as u32;
    assert_eq!(tid, hayt_platform::thread::current_id());
    // The unserved ones returned 0 (the constants added after are all that is left), and the second call
    // does not fail.
    for _ in 0..2 {
        assert_eq!(call("probe_unserved"), 7 | 11 << 32);
    }
}
