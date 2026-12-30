//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

// Items only the Windows build's call sites reach read as dead in a host
// check; the host lets dead_code pass, and the shipping (Windows) target
// keeps the full lint.
#![cfg_attr(not(windows), allow(dead_code))]

pub mod display_mode;
pub mod display_target;
pub mod firstperson;
mod host;
pub mod modules;
pub mod movies;
pub mod population;
mod read_ahead;
mod registry;
pub mod runtime;
mod pro_look;
pub mod settings;
pub mod speeddrop;
mod title_fields;

pub use hayt_core::hle_export;
pub use host::{HostPolicy, set_crt_fallback_dir};
pub use registry::{HleExport, HleModule, registry};

/// Registers `hayt-hle` callbacks consumed by `hayt-audio` and `hayt-input`.
pub fn register_subsystem_hooks() {
    hayt_audio::register_hooks(hayt_audio::AudioHooks {
        mark_audio_thread: modules::sleep_direct::mark_audio_thread,
        sleep_direct_on: modules::sleep_direct::on,
        sleep_direct_sleep: {
            #[cfg(windows)]
            {
                modules::sleep_direct::sleep
            }
            #[cfg(not(windows))]
            {
                |ms| std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)))
            }
        },
        report_allocator_refusal: {
            #[cfg(windows)]
            {
                modules::xmem::report_allocator_refusal
            }
            #[cfg(not(windows))]
            {
                |_| {}
            }
        },
        host_function: {
            #[cfg(windows)]
            {
                host::function
            }
            #[cfg(not(windows))]
            {
                |_, _| None
            }
        },
    });
    hayt_input::register_settings_hooks(hayt_input::SettingsHooks {
        input: settings::input,
        raw_keys: settings::raw_keys,
        toggle_first_person: settings::toggle_first_person,
        toggle_display_mode: settings::toggle_display_mode,
        step: settings::step,
    });
}

/// Aborts the process immediately when a trampoline or callback loses its
/// return frame, draining buffered log output first so the failure site is
/// preserved instead of unwinding into a corrupted stack.
pub fn abort_lost_return(site: &'static str) -> ! {
    tracing::error!(site, "fatal: lost return frame; aborting process");
    hayt_core::logging::shutdown();
    std::process::abort()
}
// mac (`HAYT_METAL_RT`): the hooks of the title's ray-tracing structure builder, for the front end.
#[cfg(windows)]
pub use hayt_gpu::bvh;
pub use hayt_core::console;
// The mip handles (`HAYT_MIPS_ON_CARD`), for the front end's replacements.
pub use hayt_gpu::mips;

use hayt_loader::{ImportResolver, Provenance, Resolution};
use hayt_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn gameinput_ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("Sleep")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn shared_api_sets_pass_through_to_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep")),
            Some(Provenance::Host)
        );
        // Console-only DLLs never pass through.
        assert_eq!(
            r.classify("xmem.dll", &name("XMemSetAllocationHooks")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn overrides_win_over_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify(
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &name("GetModuleHandleW")
            ),
            Some(Provenance::Hle)
        );
    }

    // The RPC runtime's GUID calls are ours, so the DLL itself stays
    // outside the host policy (its own `ws2_32` imports would be a network
    // path `modules::net` never sees).
    #[test]
    fn the_rpc_runtime_is_implemented_here() {
        let r = HleResolver::new(HostPolicy::none());
        for call in [
            "UuidCreate",
            "UuidCreateSequential",
            "UuidFromStringA",
            "UuidFromStringW",
            "UuidToStringA",
            "UuidToStringW",
            "RpcStringFreeA",
            "RpcStringFreeW",
        ] {
            assert_eq!(
                r.classify("rpcrt4.dll", &name(call)),
                Some(Provenance::Hle),
                "{call}"
            );
        }
        // A call we do not implement is not passed to the host either.
        assert_eq!(r.classify("rpcrt4.dll", &name("RpcServerRegisterIf")), None);
    }
}
