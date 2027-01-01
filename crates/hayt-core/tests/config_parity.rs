//! Every built-in profile on every simulated Mac, checked as the run sees it: the launcher resolves once and exports
//! the result, and the runtime inside the title resolves again from those variables alone.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hayt_core::run_config::{
    ChipTier, HostCaps, REGISTRY, ResolveInput, ResolvedConfig, list_profiles, load_profile, resolve,
};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Families 7 to 11, every memory size sold, macOS 15 to 27, every chip size, with and without a fan and the two
/// optional runtimes.
fn hosts() -> Vec<HostCaps> {
    let mut hosts = Vec::new();
    for gpu_family in 7..=11 {
        for ram_gb in [16, 18, 24, 32, 36, 48, 64, 128] {
            for macos_major in [15, 26, 27] {
                // Only a base chip comes without a fan; Ultra takes the rules of Max.
                for (chip_tier, fanless) in
                    [(ChipTier::Base, false), (ChipTier::Base, true), (ChipTier::Pro, false), (ChipTier::Max, false)]
                {
                    for installed in [false, true] {
                        hosts.push(HostCaps {
                            gpu_family,
                            ram_gb,
                            macos_major,
                            chip_tier,
                            fanless,
                            fsr4_installed: installed,
                            redstone_installed: installed,
                            ..HostCaps::default()
                        });
                    }
                }
            }
        }
    }
    hosts
}

fn each(mut check: impl FnMut(&str, &HostCaps, &ResolvedConfig)) {
    let root = repo();
    let profiles = list_profiles(&root);
    assert!(profiles.len() >= 10, "{profiles:?}");
    for name in profiles {
        let profile = load_profile(&root, &name).expect("built-in profile");
        for host in hosts() {
            let resolved = resolve(&ResolveInput {
                host: host.clone(),
                profile_name: Some(name.clone()),
                profile_file: Some(profile.clone()),
                ..Default::default()
            });
            check(&name, &host, &resolved);
        }
    }
}

/// Lines of `what` seen, with how many combinations and one of them.
fn report(seen: BTreeMap<String, (usize, String)>) {
    assert!(
        seen.is_empty(),
        "{}",
        seen.iter().map(|(what, (n, first))| format!("{what}  [{n}x, e.g. {first}]")).collect::<Vec<_>>().join("\n")
    );
}

fn add(seen: &mut BTreeMap<String, (usize, String)>, what: String, name: &str, host: &HostCaps) {
    let e = seen.entry(what).or_insert_with(|| (0, format!("{name} on {}", host.to_spec())));
    e.0 += 1;
}

/// The runtime in the title resolves the exported variables again: it must arrive at the same values.
#[test]
fn resolving_the_exported_variables_again_changes_nothing() {
    let mut seen = BTreeMap::new();
    each(|name, host, first| {
        let exported = first.env_map();
        let again = resolve(&ResolveInput {
            host: host.clone(),
            explicit_env: exported.clone(),
            allow_unknown: exported.keys().cloned().collect(),
            ..Default::default()
        })
        .env_map();
        let keys: BTreeSet<&String> = exported.keys().chain(again.keys()).collect();
        for key in keys {
            if exported.get(key) != again.get(key) {
                let what = format!("{key}: {:?} exported, {:?} inside", exported.get(key), again.get(key));
                add(&mut seen, what, name, host);
            }
        }
    });
    report(seen);
}

/// A built-in profile asks for nothing a Mac has to refuse: no warning, no conflict, and no unregistered name. What
/// macOS before 27 lacks or crashes on is said, and expected.
#[test]
fn built_in_profiles_warn_on_no_mac() {
    let mut seen = BTreeMap::new();
    let known: BTreeSet<&str> = REGISTRY.iter().map(|s| s.key).collect();
    each(|name, host, resolved| {
        for d in resolved.diagnostics.iter().filter(|d| !(host.macos_major < 27 && d.message.contains("on macOS"))) {
            add(&mut seen, format!("{:?} {}: {}", d.severity, d.key, d.message), name, host);
        }
        for key in resolved.entries.keys().filter(|k| !known.contains(k.as_str())) {
            add(&mut seen, format!("unregistered {key}"), name, host);
        }
    });
    report(seen);
}

/// The Metal bridge takes a `BridgeConfig` made from the resolved values. A setting missing from them and the same
/// setting at its registered default must give the same bridge.
#[test]
fn the_bridge_config_falls_back_to_the_registered_defaults() {
    use hayt_metal_proto::config::BridgeConfig;
    let mut differ = Vec::new();
    // The bridge runs pacing "auto" (what unset gives) and "on" alike.
    let base = ("HAYT_FG_PACING".to_owned(), "1".to_owned());
    let unset = BridgeConfig::from_env_map(&BTreeMap::from([base.clone()]));
    for spec in REGISTRY.iter().filter(|s| !s.default_value.is_empty()) {
        let one = BTreeMap::from([base.clone(), (spec.key.to_owned(), spec.default_value.to_owned())]);
        let set = BridgeConfig::from_env_map(&one);
        if set != unset {
            let (set, unset) = (format!("{set:#?}"), format!("{unset:#?}"));
            let fields = set.lines().zip(unset.lines()).filter(|(a, b)| a != b);
            let fields: Vec<String> = fields.map(|(a, b)| format!("{} not {}", a.trim(), b.trim())).collect();
            differ.push(format!("{}={}: {}", spec.key, spec.default_value, fields.join(" ")));
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The bridge, its tests and its messages call residency partitioning `HAYT_METAL_RESIDENCY_PARTITION`; the registry
/// has `HAYT_METAL_RESIDENCY_PART`. Either name has to reach the bridge.
#[test]
fn residency_partitioning_answers_to_the_name_the_bridge_uses() {
    use hayt_metal_proto::config::BridgeConfig;
    for name in ["HAYT_METAL_RESIDENCY_PARTITION", "HAYT_METAL_RESIDENCY_PART"] {
        for value in ["0", "1"] {
            let resolved = resolve(&ResolveInput {
                explicit_env: BTreeMap::from([(name.to_owned(), value.to_owned())]),
                ..Default::default()
            });
            assert!(!resolved.has_conflicts(), "{name}: {:?}", resolved.diagnostics);
            let bridge = BridgeConfig::from_env_map(&resolved.env_map());
            assert_eq!(bridge.residency_part, value.parse().expect("0 or 1"), "{name}={value}");
        }
    }
}
