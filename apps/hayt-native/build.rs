fn main() {
    #[cfg(target_os = "macos")]
    {
        cc::Build::new()
            .file("src/avf_media.m")
            .flag("-fobjc-arc")
            .compile("avf_media");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rerun-if-changed=src/avf_media.m");
    }
}
