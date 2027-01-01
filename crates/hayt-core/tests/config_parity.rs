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

/// Every file of the program that could read a setting: sources and scripts, without the registry itself, the
/// launcher's list of names it accepts, and tests of their own.
fn sources() -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).expect("source folder") {
            let path = entry.expect("entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if path.is_dir() {
                if !["target", "tests"].contains(&name) {
                    walk(&path, out);
                }
            } else if ["rs", "h", "m", "mm", "c", "cpp", "swift", "sh", "py", "patch"]
                .contains(&path.extension().and_then(|e| e.to_str()).unwrap_or_default())
                && !["run_config.rs", "CommunityModel.swift", "config_parity.rs"].contains(&name)
            {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                let code = text.lines().filter(|l| {
                    let l = l.trim_start();
                    !(l.starts_with("//") || l.starts_with('#') || l.starts_with("* "))
                });
                out.push(code.collect::<Vec<_>>().join("\n"));
            }
        }
    }
    let mut out = Vec::new();
    for dir in ["crates", "apps", "bridge", "tools"] {
        walk(&repo().join(dir), &mut out);
    }
    out
}

/// A setting nothing reads changes nothing: the user who sets it, and the rule that sets it for safety, are misled.
#[test]
fn every_registered_setting_has_a_reader() {
    // No reader yet: the branch ab/mfx-exposure brings it (`mfx_exposure` in the bridge).
    const COMING: &[&str] = &["HAYT_METALFX_EXPOSURE"];
    // Read by the resolver itself.
    const RESOLVER: &[&str] = &["HAYT_ALLOW_UNKNOWN", "HAYT_COMPUTE_PACK"];
    let sources = sources();
    let read = |key: &str| {
        let forms = [format!("\"{key}\""), format!("${key}"), format!("${{{key}")];
        sources.iter().any(|text| forms.iter().any(|f| text.contains(f.as_str())))
    };
    let unread: Vec<&str> = REGISTRY.iter().map(|s| s.key).filter(|k| !COMING.contains(k) && !RESOLVER.contains(k) && !read(k)).collect();
    assert!(unread.is_empty(), "nothing reads {unread:?}");
    let came: Vec<&&str> = COMING.iter().filter(|k| read(k)).collect();
    assert!(came.is_empty(), "read now, take out of COMING: {came:?}");
}

/// The names written between quotes in the part of `file` from `from` to the next `]`.
fn names_listed(file: &str, from: &str) -> BTreeSet<String> {
    let text = std::fs::read_to_string(repo().join(file)).expect(file);
    let list = &text[text.find(from).expect(from) + from.len()..];
    let list = &list[..list.find("\n    ]").expect("end of the list")];
    list.split('"').skip(1).step_by(2).map(str::to_owned).collect()
}

/// A shared configuration may name what the launcher accepts: the run has to know each name, or it calls it unknown.
#[test]
fn the_launchers_community_names_are_registered() {
    let accepted = names_listed("apps/launcher/CommunityModel.swift", "fallbackKnownKeys: Set<String> = [");
    assert!(accepted.len() > 50, "{accepted:?}");
    // Switches of an earlier test, which the launcher takes from a shared configuration to remove them.
    let retired = names_listed("apps/launcher/Launch.swift", "meshPullCompanions = [");
    let known: BTreeSet<&str> = REGISTRY.iter().map(|s| s.key).collect();
    let unknown: Vec<&String> = accepted.iter().filter(|k| !known.contains(k.as_str()) && !retired.contains(*k)).collect();
    assert!(unknown.is_empty(), "not registered: {unknown:?}");
}

/// `tools/macos/rays-compute.sh`, before the resolver took its place: with rays as compute, the helpers that do not
/// trace are replaced where the folder the user gives has them, unless `HAYT_COMPUTE_PACK=0`.
#[test]
fn compute_rays_take_the_helpers_of_the_given_shader_folder() {
    let folder = tempfile::tempdir().expect("folder");
    for hash in ["34fb51b8a0312e82", "b1317a69b11072be"] {
        std::fs::write(folder.path().join(format!("{hash}.compute.hlsl")), "").expect("helper");
    }
    let dir = folder.path().to_str().expect("utf-8 path");
    let replaced = |more: &[(&str, &str)]| {
        let env = [("HAYT_RAYS", "compute"), ("HAYT_SHADERS_DIR", dir)].into_iter().chain(more.iter().copied());
        let explicit_env = env.map(|(k, v)| (k.to_string(), v.to_string())).collect();
        resolve(&ResolveInput { explicit_env, ..Default::default() }).get("HAYT_SHADER_REPLACE").to_owned()
    };
    assert_eq!(replaced(&[]), "34fb51b8a0312e82,b1317a69b11072be");
    assert_eq!(replaced(&[("HAYT_COMPUTE_PACK", "1")]), "34fb51b8a0312e82,b1317a69b11072be");
    assert_eq!(replaced(&[("HAYT_COMPUTE_PACK", "0")]), "");
    assert_eq!(replaced(&[("HAYT_SHADER_REPLACE", "0123456789abcdef")]), "0123456789abcdef");
    assert_eq!(replaced(&[("HAYT_RAYS", "1")]), "");
}
