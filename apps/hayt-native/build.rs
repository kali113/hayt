fn main() {
    // The target, not this machine: a Mac also checks the workspace for Windows.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new()
            .file("src/avf_media.m")
            .file("src/window.m")
            .flag("-fobjc-arc")
            .compile("avf_media");
        // The Metal bridge looks up `macdrv_functions` (window.m) in the program.
        println!("cargo:rustc-link-arg-bins=-Wl,-export_dynamic");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=QuartzCore");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=GameController");
        println!("cargo:rerun-if-changed=src/window.m");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rerun-if-changed=src/avf_media.m");
    }
}
