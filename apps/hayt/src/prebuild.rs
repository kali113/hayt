//! The pipeline pre-build, the warm-up's second half: every pipeline of the
//! title's shader pack made ahead of a run into the host pipeline library
//! the run reads (`<cache>/pipelines`), so that a first run, and a first
//! visit to any place, compiles nothing the pack lists.
//!
//! Each pack record becomes the creation stream the engine would hand the
//! device for that pipeline (`hayt_game::pipelines`), which goes through
//! the run's own code (`hayt_gpu::pipeline::Prebuild`): a pipeline is
//! only ever used if its host description is the run's, byte for byte.
//! Records whose states cannot be named, or whose shaders are refused, are
//! counted by cause and skipped. The library is saved as it grows: an
//! interrupted pre-build keeps its work, and the next one finds those
//! pipelines there.
//!
//! On Metal a mesh record of six colour targets is made a second time with the
//! first of them alone ([`Prebuild::first_target_only`]): earlier projects
//! saw the title make some of those in play, and no record lists them. How much
//! that saves in play, and costs in time and disk here, is not measured on any
//! Apple family.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use hayt_game::pipelines::{self, Named, Unnamed};
use hayt_game::{sgd5, shaderpack};
use hayt_gpu::pipeline::{self, Prebuild};
use hayt_shader::{Container, FourCC, HwStage, native_programs};

use crate::shader::{MAX_FILE, Source, databases_and_sources};
use crate::translate::lock;

/// Where a native program's container is: file, source, and its stage.
type Found = (usize, usize, HwStage);
type ProgramId = [u8; 24];

#[derive(Default)]
struct ProgramIndex {
    first: HashMap<ProgramId, Found>,
    stages: HashMap<(ProgramId, HwStage), Found>,
    engine: HashMap<(ProgramId, u64, HwStage), Found>,
    prefer_engine: bool,
}

fn remember_first<K: std::hash::Hash + Eq>(map: &mut HashMap<K, Found>, key: K, found: Found) {
    let previous = map.entry(key).or_insert(found);
    *previous = (*previous).min(found);
}

impl ProgramIndex {
    fn insert(&mut self, id: ProgramId, found: Found, engine_hashes: &[u64]) {
        if !self.prefer_engine {
            remember_first(&mut self.first, id, found);
            return;
        }
        let stage = found.2;
        remember_first(&mut self.stages, (id, stage), found);
        for &hash in engine_hashes {
            remember_first(&mut self.engine, (id, hash, stage), found);
        }
    }

    fn merge(&mut self, other: Self) {
        for (k, v) in other.first {
            remember_first(&mut self.first, k, v);
        }
        for (k, v) in other.stages {
            remember_first(&mut self.stages, k, v);
        }
        for (k, v) in other.engine {
            remember_first(&mut self.engine, k, v);
        }
    }

    fn get(&self, id: ProgramId, hash: Option<u64>, stages: &[HwStage]) -> Option<Found> {
        if !self.prefer_engine {
            return self.first.get(&id).copied();
        }
        hash.and_then(|hash| stages.iter().filter_map(|&stage| self.engine.get(&(id, hash, stage))).min())
            .or_else(|| stages.iter().filter_map(|&stage| self.stages.get(&(id, stage))).min())
            .copied()
    }
}

const FIRST_GRAPHICS_STAGES: &[HwStage] = &[HwStage::Vs, HwStage::Ms];

/// One pipeline to make: a graphics or compute record of the pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Job {
    Graphics(usize),
    Compute(usize),
    /// A graphics record drawing into its first target alone ([`Prebuild::first_target_only`]).
    FirstTarget(usize),
    /// A pipeline an earlier run drew with and wrote down ([`pipeline::used_recipes`]).
    Used(usize),
}

/// `HAYT_PREBUILD_COMPUTE_ONLY=1`: opt-in mode that restricts prebuild to
/// compute pipelines only (skipping graphics pipelines).
fn compute_only_on() -> bool {
    std::env::var("HAYT_PREBUILD_COMPUTE_ONLY")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn select_jobs(compute_len: usize, graphics_len: usize, compute_only: bool) -> Vec<Job> {
    let mut jobs: Vec<Job> = (0..compute_len).map(Job::Compute).collect();
    if !compute_only {
        jobs.extend((0..graphics_len).map(Job::Graphics));
    }
    jobs
}

/// Estimated compile weight for LPT (Longest Processing Time first) ordering:
/// sum of native stage program byte lengths, with a graphics tie-breaker.
fn job_lpt_weight(
    job: Job,
    compute: &[shaderpack::Compute<'_>],
    graphics: &[shaderpack::Graphics<'_>],
) -> (usize, bool) {
    match job {
        Job::Compute(i) => (compute[i].stage.program.len(), false),
        Job::Graphics(i) | Job::FirstTarget(i) => (
            graphics[i]
                .stages
                .iter()
                .flatten()
                .map(|s| s.program.len())
                .sum(),
            true,
        ),
        // The title was seen to need it: before everything else.
        Job::Used(_) => (usize::MAX, true),
    }
}

/// Orders `todo` so early-used pipelines (the lowest `later`) always run first,
/// and within each priority bucket heaviest pipelines run first (LPT) to
/// minimize worker tail latency.
fn sort_todo_lpt<P: Ord + Copy>(todo: &mut [(P, Job)], weight: impl Fn(Job) -> (usize, bool)) {
    todo.sort_by_key(|&(later, job)| (later, std::cmp::Reverse(weight(job)), job));
}

/// Pipelines in each priority bucket after the used ones'.
const BUCKET: usize = 1000;

/// The priority buckets of a whole pre-build, which a run may interrupt at any time: 0 for the pipelines an earlier
/// run drew with (`later` false), then the others by how near their record is to one of those, and last those no
/// record stands for. Neighbours in the pack are made for the same things: with one session's list to go by, the
/// nearest 6,000 of 26,000 records held two thirds of the graphics pipelines another session used besides.
fn buckets(todo: Vec<(bool, Job)>, used: &[Job]) -> Vec<(usize, Job)> {
    let place = |job: Job| match job {
        Job::Compute(i) => Some((0, i)),
        Job::Graphics(i) => Some((1, i)),
        Job::FirstTarget(_) | Job::Used(_) => None,
    };
    let mut near = [Vec::new(), Vec::new()];
    for (kind, i) in used.iter().filter_map(|&job| place(job)) {
        near[kind].push(i);
    }
    near.iter_mut().for_each(|list| list.sort_unstable());
    let distance = |job: Job| {
        let Some((kind, i)) = place(job) else { return usize::MAX };
        let at = near[kind].partition_point(|&u| u < i);
        let around = near[kind][at.saturating_sub(1)..].iter().take(2);
        around.map(|u| u.abs_diff(i)).min().unwrap_or(usize::MAX - 1)
    };
    let (mut later, first): (Vec<_>, Vec<_>) = todo.into_iter().partition(|&(later, _)| later);
    later.sort_by_cached_key(|&(_, job)| (distance(job), job));
    let later = later.into_iter().enumerate().map(|(n, (_, job))| (1 + n / BUCKET, job));
    first.into_iter().map(|(_, job)| (0, job)).chain(later).collect()
}

/// Every key an earlier run drew with that a pre-build could still make. Those nothing says how to make (no record of
/// the pack has them, and the run was of a Hayt that did not write them down) are remembered under `stamp`, the files'
/// and settings' mark, so that the files are not read again for them at every start.
const NOT_FOUND_FILE: &str = "used-not-found.txt";

pub fn missing_used(cache: &Path, stamp: &str) -> HashSet<String> {
    let gone = std::fs::read_to_string(cache.join("pipelines").join(NOT_FOUND_FILE)).unwrap_or_default();
    let mut lines = gone.lines();
    let gone: HashSet<&str> = if lines.next() == Some(stamp) { lines.collect() } else { HashSet::new() };
    pipeline::used_keys()
        .into_iter()
        .filter(|key| !gone.contains(key.as_str()))
        .filter(|key| ![false, true].into_iter().any(|compute| pipeline::prebuilt_for_kind(key, compute)))
        .collect()
}

/// Makes what earlier runs drew with and this cache has not ready, and nothing else. Usually nothing is to do, and
/// the title's files are not looked at. `stamp` names the files and settings.
pub fn run_used(paths: &[PathBuf], threads: usize, stamp: &str) -> Result<()> {
    let cfg = hayt_core::Config::load()?;
    pipeline::enable_prebuild_mode();
    hayt_gpu::use_metal_cache(cfg.cache_subdir("metal")?);
    pipeline::use_pipeline_cache(cfg.cache_subdir("pipelines")?);
    pipeline::prepare_metal_prebuild();
    if let Some(shared) = std::env::var_os("HAYT_SHARED_CACHE").filter(|d| !d.is_empty()) {
        pipeline::share_used(Path::new(&shared));
    }
    let known = pipeline::used_keys().len();
    if known == 0 {
        println!("Used pipelines: no earlier session of any version of Hayt is known, so none can be made ahead by use");
        return Ok(());
    }
    let missing = missing_used(&cfg.cache_dir, stamp);
    if missing.is_empty() {
        println!("Used pipelines: all of {known} that can be made ahead are ready");
        pipeline::save_pipeline_cache();
        return Ok(());
    }
    println!("Used pipelines: {} of {known} are not ready yet", missing.len());
    let recipes: Vec<_> = pipeline::used_recipes().into_iter().filter(|r| missing.contains(&r.key)).collect();
    let kept = |r: &pipeline::recipe::Recipe| Prebuild::from_recipe(r, |_| None);
    if recipes.len() == missing.len() && recipes.iter().all(|r| kept(r).is_some()) {
        let todo: Vec<Job> = (0..recipes.len()).map(Job::Used).collect();
        let skipped = Skipped::default();
        make_all(&todo, threads, Path::new("used pipelines"), Instant::now(), &skipped, &|job| match job {
            Job::Used(i) => kept(&recipes[i]).ok_or_else(|| "its shaders are gone".to_owned()),
            _ => Err("no such record".to_owned()),
        });
        return finish_metal(todo.len(), 0, todo.len(), &skipped);
    }
    run(paths, threads, true, stamp)?;
    let gone = missing_used(&cfg.cache_dir, stamp);
    let mut text = format!("{stamp}\n");
    gone.iter().for_each(|key| text.extend([key, "\n"]));
    std::fs::write(cfg.cache_subdir("pipelines")?.join(NOT_FOUND_FILE), text)?;
    Ok(())
}

/// Why pipelines were not made, and how many for each reason.
type Skipped = Mutex<BTreeMap<String, usize>>;

/// Makes `todo` in its order on `threads` threads, and puts what is made on disk as it goes: a pre-build is cut short
/// whenever the title starts. Counts what was not made in `skipped`.
fn make_all(
    todo: &[Job],
    threads: usize,
    what: &Path,
    started: Instant,
    skipped: &Skipped,
    prepare: &(dyn Fn(Job) -> Result<Prebuild, String> + Sync),
) {
    const CHECKPOINT: std::time::Duration = std::time::Duration::from_secs(60);
    let next = AtomicUsize::new(0);
    let resolved = AtomicUsize::new(0);
    let over = (Mutex::new(false), std::sync::Condvar::new());
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(todo.len()))
            .map(|_| {
                s.spawn(|| {
                    while let Some(&job) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        match prepare(job).and_then(|p| p.make()) {
                            Ok(()) => _ = resolved.fetch_add(1, Ordering::Relaxed),
                            Err(why) => *lock(skipped).entry(why).or_default() += 1,
                        }
                    }
                })
            })
            .collect();
        s.spawn(|| {
            let mut held = lock(&over.0);
            loop {
                held = over.1.wait_timeout(held, CHECKPOINT).unwrap_or_else(|e| e.into_inner()).0;
                if *held {
                    return;
                }
                pipeline::checkpoint_metal_prebuild();
            }
        });
        crate::translate::report(what, todo.len(), "pipelines to make", &next, started, &workers, || {
            format!("; {} Metal states resolved", resolved.load(Ordering::Relaxed))
        });
        *lock(&over.0) = true;
        over.1.notify_all();
    });
}

/// Writes out a Metal pre-build of `todo` pipelines beside `listed` made before, of `total`, and says what came of it.
fn finish_metal(todo: usize, listed: usize, total: usize, skipped: &Skipped) -> Result<()> {
    let [hits, added, failed, saved] = pipeline::finish_metal_prebuild()
        .ok_or_else(|| anyhow::anyhow!("Metal prebuild did not create a device"))?;
    let shards_loaded = pipeline::metal_archive_shards_loaded();
    let skipped = lock(skipped);
    let done = todo.saturating_sub(skipped.values().sum()) + listed;
    let skipped_n = total.saturating_sub(done);
    let before = if listed > 0 { format!(" ({listed} already cached)") } else { String::new() };
    println!(
        "Metal pipelines: {done} of {total} resolved{before}, {skipped_n} skipped, {hits} archive hits, {added} added, {failed} write failures, saved={saved}"
    );
    if let Some(summary) = pipeline::metal_archive_summary() {
        println!("metal_archive    {summary}");
    }
    for (why, n) in skipped.iter() {
        println!("  {n:>7}  skipped: {why}");
    }
    anyhow::ensure!(
        metal_archive_usable(saved, hits, added, failed, listed, shards_loaded),
        "no usable Metal archive persisted"
    );
    // Only persist prebuilt-metal-pipelines.txt after the Metal binary archive
    // flush succeeded and passed usability checks.
    pipeline::save_pipeline_cache();
    Ok(())
}

/// The title's files that hold shaders, as the last pass over all of them found, under that pass's `stamp`. The title's
/// folder is some 200 GB, of which they are a few.
const SHADER_FILES: &str = "shader-files.txt";

/// Keeps `files` for the pre-builds of the same files and settings.
pub fn keep_shader_files(cache: &Path, stamp: &str, files: &[PathBuf]) {
    let names: Option<Vec<&str>> = files.iter().map(|f| f.to_str().filter(|f| !f.contains('\n'))).collect();
    if let Some(names) = names.filter(|n| !n.is_empty() && !stamp.is_empty()) {
        let _ = std::fs::write(cache.join("pipelines").join(SHADER_FILES), format!("{stamp}\n{}", names.join("\n")));
    }
}

fn kept_shader_files(cache: &Path, stamp: &str) -> Option<Vec<PathBuf>> {
    let text = std::fs::read_to_string(cache.join("pipelines").join(SHADER_FILES)).ok()?;
    let mut lines = text.lines();
    if stamp.is_empty() || lines.next() != Some(stamp) {
        return None;
    }
    let files: Vec<PathBuf> = lines.map(PathBuf::from).collect();
    (!files.is_empty() && files.iter().all(|f| f.is_file())).then_some(files)
}

/// Makes the pack's pipelines and those earlier runs wrote down, the used ones first; with `recent` the used ones
/// alone. `stamp` names the files and settings.
pub fn run(paths: &[PathBuf], threads: usize, recent: bool, stamp: &str) -> Result<()> {
    if let Some(files) = kept_shader_files(&hayt_core::Config::load()?.cache_dir, stamp)
        && run_in(&files, threads, recent)?
    {
        return Ok(());
    }
    if !run_in(paths, threads, recent)? {
        println!("pipelines    no shader pack among the files: nothing to pre-build");
    }
    Ok(())
}

/// [`run`] over `paths`; false if no shader pack is among them.
fn run_in(paths: &[PathBuf], threads: usize, recent: bool) -> Result<bool> {
    let started = Instant::now();
    let metal = std::env::var("HAYT_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
    let cfg = hayt_core::Config::load()?;
    if metal {
        pipeline::enable_prebuild_mode();
        hayt_gpu::use_metal_cache(cfg.cache_subdir("metal")?);
    }
    pipeline::use_pipeline_cache(cfg.cache_subdir("pipelines")?);
    eprintln!(
        "{}",
        if recent {
            "Indexing recent shader pack pipelines..."
        } else {
            "Indexing shader pack pipelines..."
        }
    );
    let paths: Vec<PathBuf> = paths
        .iter()
        .cloned()
        .map(hayt_core::normalize_host_path)
        .collect();
    // The files that hold shaders (or the pack itself): pre-filter and read
    // in parallel (up to 4 I/O workers), then sort by path for deterministic
    // ordering across runs.
    let candidates: Vec<PathBuf> = paths
        .iter()
        .flat_map(|root| crate::discovery::files(root))
        .filter(|e| e.metadata().is_ok_and(|m| m.len() <= MAX_FILE))
        .map(|e| e.into_path())
        .collect();
    let io_workers = threads.clamp(1, 4).min(candidates.len().max(1));
    let next_candidate = AtomicUsize::new(0);
    let loaded_files: Mutex<Vec<(PathBuf, Vec<u8>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..io_workers {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next_candidate.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = candidates.get(i) else { break };
                    if crate::discovery::has_shader_or_pack(path).unwrap_or(false)
                        && let Ok(data) = std::fs::read(path)
                    {
                        local.push((path.clone(), data));
                    }
                }
                if !local.is_empty() {
                    lock(&loaded_files).extend(local);
                }
            });
        }
    });
    let mut files = loaded_files.into_inner().unwrap_or_else(|e| e.into_inner());
    files.sort_by(|a, b| a.0.cmp(&b.0));

    // It ships beside the shader databases.
    let found = (files.iter())
        .filter(|(_, d)| d.starts_with(shaderpack::MAGIC) || sgd5::is_sgd5(d))
        .find_map(|(p, d)| Some((p, shaderpack::find(d)?)));
    let Some((pack_path, pack)) = found else {
        return Ok(false);
    };
    let pack = shaderpack::Pack::parse(&pack).map_err(anyhow::Error::msg)?;
    let graphics: Vec<shaderpack::Graphics> = pack.graphics().collect();
    let compute: Vec<shaderpack::Compute> = pack.compute().collect();

    // Parse each file's SGD5 databases and raw DXBC sources once (in parallel
    // when multiple files are present), preserving `files` index order.
    let prefer_engine = metal;
    let use_pack_compute = metal;
    let parse_workers = threads.max(1).min(files.len().max(1));
    let next_file = AtomicUsize::new(0);
    type ParsedFile<'a> = (Vec<sgd5::Database<'a>>, Vec<Source<'a>>);
    let parsed_slots: Vec<Mutex<Option<ParsedFile<'_>>>> =
        (0..files.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..parse_workers {
            s.spawn(|| {
                loop {
                    let i = next_file.fetch_add(1, Ordering::Relaxed);
                    let Some((_, data)) = files.get(i) else { break };
                    let pair = databases_and_sources(data);
                    *lock(&parsed_slots[i]) = Some(pair);
                }
            });
        }
    });
    let mut sources: Vec<Vec<Source<'_>>> = Vec::with_capacity(files.len());
    let mut databases = Vec::new();
    let mut engine_hashes = Vec::with_capacity(files.len());
    for slot in parsed_slots {
        let (file_databases, file_sources) = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or_default();
        let mut hashes = HashMap::<usize, Vec<u64>>::new();
        if prefer_engine {
            for shader in file_databases.iter().flat_map(|db| db.shaders.iter().flatten()) {
                hashes.entry(shader.record.offset).or_default().push(shader.hash);
            }
        }
        databases.extend(file_databases);
        engine_hashes.push(hashes);
        sources.push(file_sources);
    }

    // Every container by the hash instructions its native program starts
    // with, which the pack's programs start with too. Each worker fills a
    // thread-local index with zero lock contention and merges once at exit.
    let programs = Mutex::new(ProgramIndex { prefer_engine, ..ProgramIndex::default() });
    // Where the containers are that the used pipelines name by their full hash.
    let recipes = if metal { pipeline::used_recipes() } else { Vec::new() };
    let wanted: HashSet<[u8; 32]> = recipes.iter().flat_map(|r| r.programs.iter().map(|(_, hash)| *hash)).collect();
    let by_hash: Mutex<HashMap<[u8; 32], (usize, usize)>> = Mutex::new(HashMap::new());
    for (f, list) in sources.iter().enumerate() {
        let next = AtomicUsize::new(0);
        let hashes = &engine_hashes[f];
        std::thread::scope(|s| {
            for _ in 0..threads.min(list.len()) {
                s.spawn(|| {
                    let mut local = ProgramIndex { prefer_engine, ..ProgramIndex::default() };
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(source) = list.get(i) else { break };
                        let Some(bytes) = source.bytes() else {
                            continue;
                        };
                        let engine_hashes: &[u64] = match source {
                            Source::Packed(record) => hashes.get(&record.offset).map_or(&[], Vec::as_slice),
                            Source::Raw { .. } => &[],
                        };
                        if !wanted.is_empty()
                            && let Some(own) = own_size(&bytes)
                            && let hash = *blake3::hash(own).as_bytes()
                            && wanted.contains(&hash)
                        {
                            lock(&by_hash).insert(hash, (f, i));
                        }
                        for (id, stage) in program_ids(&bytes) {
                            local.insert(id, (f, i, stage), engine_hashes);
                        }
                    }
                    lock(&programs).merge(local);
                });
            }
        });
    }
    let programs = programs.into_inner().unwrap_or_else(|e| e.into_inner());
    let by_hash = by_hash.into_inner().unwrap_or_else(|e| e.into_inner());
    let named = Named::find(&pack, &databases);
    eprintln!(
        "{}: shader pack, {} graphics and {} compute pipelines; states named: {} depth-stencil, {} rasteriser, {} blend",
        pack_path.display(),
        graphics.len(),
        compute.len(),
        named.depth.len(),
        named.raster.len(),
        named.blend.len(),
    );

    let container = |code: &[u8], hash, stages: &[HwStage]| -> Option<(Vec<u8>, HwStage)> {
        let (f, i, stage) = programs.get(shaderpack::program_id(code)?, hash, stages)?;
        Some((own_size(&sources[f][i].bytes()?)?.to_vec(), stage))
    };
    let container_of_hash = |hash: &[u8; 32]| {
        let &(f, i) = by_hash.get(hash)?;
        Some(own_size(&sources[f][i].bytes()?)?.to_vec())
    };
    // A job's pipeline, or why it has none.
    let prepare = |job: Job| -> Result<Prebuild, String> {
        let g = match job {
            Job::Graphics(i) | Job::FirstTarget(i) => &graphics[i],
            Job::Used(i) => {
                return Prebuild::from_recipe(&recipes[i], container_of_hash)
                    .ok_or_else(|| "a used pipeline's shaders are gone".to_owned());
            }
            Job::Compute(i) => {
                let record = &compute[i];
                if let Some((cs, _)) = container(record.stage.program, Some(record.shader_hash), &[HwStage::Cs]) {
                    return Ok(Prebuild::compute(&cs));
                }
                if !use_pack_compute {
                    return Err("shader not found".into());
                }
                return pack_compute(record);
            }
        };
        let [ps, vs, gs, ..] = g.stages;
        if g.stages[3..].iter().any(Option::is_some) {
            let stages = shaderpack::STAGES[3..]
                .iter()
                .zip(&g.stages[3..])
                .filter_map(|(&name, stage)| stage.is_some().then_some(name))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!("unsupported packed graphics stages: {stages}"));
        }
        let program = vs.or(gs).ok_or("vertex or mesh program is absent")?;
        let (first, stage) = container(program.program, Some(g.shader_hash), FIRST_GRAPHICS_STAGES)
            .ok_or("vertex or mesh shader container not found")?;
        let pixel = match ps {
            Some(ps) => Some(container(ps.program, None, &[HwStage::Ps]).ok_or("pixel shader container not found")?.0),
            None => None,
        };
        let mesh = match stage {
            HwStage::Ms => true,
            HwStage::Vs => false,
            _ => return Err("first stage not a vertex or mesh shader".into()),
        };
        let stream = pipelines::stream(g, &named, &first, mesh, pixel.as_deref()).map_err(unnamed_state)?;
        // SAFETY: the stream points at `first`, `pixel` and its own input
        // elements, all alive here.
        let made = unsafe { Prebuild::graphics(stream.bytes()) };
        match job {
            Job::FirstTarget(_) => made
                .first_target_only()
                .map(|(only, _)| only)
                .ok_or_else(|| "no pipeline of the first target".to_owned()),
            _ => Ok(made),
        }
    };

    // A job's shaders as a run names them (diagnostics).
    let shaders_of = |job: Job| {
        let label = |stage_name, code, hash, stages: &[HwStage]| match container(code, hash, stages) {
            Some((c, _)) => format!("{stage_name} {}", &blake3::hash(&c).to_hex()[..16]),
            None => format!("{stage_name} ?"),
        };
        let names = match job {
            Job::Used(i) => vec![recipes[i].key.clone()],
            Job::Compute(i) => vec![label("compute", compute[i].stage.program, Some(compute[i].shader_hash), &[HwStage::Cs])],
            Job::Graphics(i) | Job::FirstTarget(i) => {
                let g = &graphics[i];
                let [ps, vs, gs, ..] = g.stages;
                let first = vs
                    .map(|s| ("vertex", s.program))
                    .or(gs.map(|s| ("mesh", s.program)));
                first
                    .into_iter()
                    .map(|(name, code)| label(name, code, Some(g.shader_hash), FIRST_GRAPHICS_STAGES))
                    .chain(ps.map(|s| label("pixel", s.program, None, &[HwStage::Ps])))
                    .collect()
            }
        };
        format!("[{}]", names.join(", "))
    };
    let compute_only = compute_only_on();
    if compute_only {
        eprintln!(
            "HAYT_PREBUILD_COMPUTE_ONLY=1: pre-building compute pipelines only ({} compute, {} graphics skipped)",
            compute.len(),
            graphics.len()
        );
    }
    let jobs = select_jobs(compute.len(), graphics.len(), compute_only);
    // Diagnostics, `HAYT_PREBUILD_KEYS=<file>`: make nothing, write each record's line as a run that used it would
    // (`<file>` with the ending `.recipes`), list each
    // record's key (what a run lists pipelines by) with its shaders and
    // state as a run's `HAYT_PIPELINE_LOG` has them, or why it is
    // skipped; and the records each source named states for.
    let keys_only = std::env::var_os("HAYT_PREBUILD_KEYS");
    if keys_only.is_some() {
        let mut by: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for g in &graphics {
            for (kind, h) in [
                ("depth-stencil", g.depth_stencil_hash),
                ("rasteriser", g.rasterizer_hash),
                ("blend", g.blend_hash),
            ] {
                *by.entry((kind, named.source.get(&h).copied().unwrap_or("not named")))
                    .or_default() += 1;
            }
        }
        for ((kind, source), n) in by {
            println!("  {kind:<14} {source:<12} {n:>6} records");
        }
    }
    let skipped = Skipped::default();
    let skip = |why: String| *lock(&skipped).entry(why).or_default() += 1;
    // First every record's key, which needs no translation: what a
    // pre-build put in the library is skipped, what an earlier run drew
    // with is made first.
    if metal && keys_only.is_none() {
        pipeline::prepare_metal_prebuild();
    }
    let lines: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let recipe_lines: Mutex<Vec<String>> = Mutex::new(Vec::new());
    // The pack's keys among those of recipes, and its records earlier runs drew with.
    let in_recipes: HashSet<&str> = recipes.iter().map(|r| r.key.as_str()).collect();
    let in_pack = Mutex::new(HashSet::new());
    let used = Mutex::new(Vec::new());
    let todo: Mutex<Vec<(bool, Job)>> = Mutex::new(Vec::new());
    let selected = Mutex::new(HashSet::new());
    let listed = AtomicUsize::new(0);
    // Pipelines of a first target alone, which no record of the pack stands for: many records give the same one.
    let first_targets = Mutex::new(HashSet::new());
    each(&jobs, threads, |job| match prepare(job) {
        Ok(p) if keys_only.is_some() => {
            lock(&recipe_lines).push(p.recipe());
            lock(&lines).push(format!("{}\t{job:?}\t{}", p.key(), p.describe()));
            if metal
                && let Job::Graphics(i) = job
                && let Some((p, keys)) = p.first_target_only()
            {
                let mut lines = lock(&lines);
                lines.extend(keys.iter().map(|key| format!("{key}\t{:?}\t{}", Job::FirstTarget(i), p.describe())));
            }
        }
        Ok(p) => {
            let key = p.key();
            // Metal alone: only there are both cull modes one pipeline.
            if metal
                && let Job::Graphics(i) = job
                && let Some((_, keys)) = p.first_target_only()
            {
                let early = keys.iter().any(|key| pipeline::wanted_early(key));
                if (early || !recent) && lock(&first_targets).insert(keys[1].clone()) {
                    if pipeline::prebuilt_for_kind(&keys[1], false) {
                        listed.fetch_add(1, Ordering::Relaxed);
                    } else {
                        lock(&todo).push((!early, Job::FirstTarget(i)));
                    }
                }
            }
            let early = pipeline::wanted_early(&key);
            if early {
                lock(&used).push(job);
            }
            if in_recipes.contains(key.as_str()) {
                lock(&in_pack).insert(key.clone());
            }
            if recent && !early {
                return;
            }
            if recent && !lock(&selected).insert(key.clone()) {
                return;
            }
            let is_compute = matches!(job, Job::Compute(_));
            if pipeline::prebuilt_for_kind(&key, is_compute) {
                listed.fetch_add(1, Ordering::Relaxed);
                return;
            }
            lock(&todo).push((!early, job));
        }
        Err(why) => {
            if keys_only.is_some() {
                lock(&lines).push(format!("-\t{job:?}\t{}\t{why}", shaders_of(job)));
            }
            skip(why);
        }
    });
    let mut listed = listed.into_inner();
    let used = used.into_inner().unwrap_or_else(|e| e.into_inner());
    // What the title drew with and the pack has no record of.
    let in_pack = in_pack.into_inner().unwrap_or_else(|e| e.into_inner());
    if keys_only.is_none() && !compute_only {
        for (i, recipe) in recipes.iter().enumerate().filter(|(_, r)| !in_pack.contains(&r.key)) {
            if pipeline::prebuilt_for_kind(&recipe.key, recipe.is_compute()) {
                listed += 1;
            } else {
                lock(&todo).push((false, Job::Used(i)));
            }
        }
    }
    let unlisted = recipes.len() - in_pack.len();
    let first_targets = first_targets.into_inner().map_or(0, |keys| keys.len());
    if let Some(file) = keys_only {
        std::fs::write(Path::new(&file).with_extension("recipes"), lock(&recipe_lines).join("\n"))?;
        std::fs::write(file, lock(&lines).join("\n"))?;
        return Ok(true);
    }
    let todo = todo.into_inner().unwrap_or_else(|e| e.into_inner());
    if recent {
        let unmatched: usize = lock(&skipped).values().sum();
        println!(
            "Recent pipelines: {} unique matches from {} pack records ({unmatched} unkeyed, {listed} already cached)",
            todo.len() + listed,
            jobs.len()
        );
        // Report build failures only for the selected subset below.
        lock(&skipped).clear();
        if todo.is_empty() {
            if listed > 0 {
                println!("Metal pipelines: all {listed} recent pipelines already cached");
            } else {
                println!("No matching history. Play once with this cache before preparing recent pipelines.");
            }
            return Ok(true);
        }
    } else if metal && todo.is_empty() && listed > 0 {
        println!("Metal pipelines: all {listed} pipelines already cached");
        return Ok(true);
    }
    let mut todo = buckets(todo, &used);
    sort_todo_lpt(&mut todo, |job| job_lpt_weight(job, &compute, &graphics));
    let todo: Vec<Job> = todo.into_iter().map(|(_, job)| job).collect();
    if metal {
        make_all(&todo, threads, pack_path, started, &skipped, &prepare);
        let total = if recent { todo.len() + listed } else { jobs.len() + first_targets + unlisted };
        return finish_metal(todo.len(), listed, total, &skipped).map(|()| true);
    }

    let next = AtomicUsize::new(0);
    let (made0, loaded0) = pipeline::pipeline_counts();
    let counts = || {
        let (made, loaded) = pipeline::pipeline_counts();
        (made - made0, loaded - loaded0)
    };
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(todo.len()))
            .map(|_| {
                s.spawn(|| {
                    while let Some(&job) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Err(why) = prepare(job).and_then(|p| p.make()) {
                            skip(why);
                        }
                    }
                })
            })
            .collect();
        let (n, what) = (todo.len(), "pipelines to make");
        crate::translate::report(pack_path, n, what, &next, started, &workers, || {
            let (made, loaded) = counts();
            format!("; {made} made, {loaded} found in the library")
        });
    });
    pipeline::save_pipeline_cache();
    let (made, loaded) = counts();
    println!(
        "pipelines    {} in the pack, {:.1} s: {made} made, {} already in the library",
        jobs.len(),
        started.elapsed().as_secs_f64(),
        listed + loaded as usize,
    );
    for (why, n) in lock(&skipped).iter() {
        println!("  {n:>7}  skipped: {why}");
    }
    Ok(true)
}

fn unnamed_state(error: Unnamed) -> String {
    match error {
        Unnamed::DepthStencil => "depth-stencil state not named",
        Unnamed::Rasterizer => "rasteriser state not named",
        Unnamed::Blend => "blend state not named",
        Unnamed::Metadata => "metadata not read",
    }.to_owned()
}

/// Runs `f` on every job, on `threads` threads.
fn each(jobs: &[Job], threads: usize, f: impl Fn(Job) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(jobs.len()) {
            s.spawn(|| {
                while let Some(&job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    f(job);
                }
            });
        }
    });
}

/// Reconstructs a compute shader only when the pack contains the program and
/// the complete FSPX bindings for it. A wave halt requires debugger support.
fn pack_compute(record: &shaderpack::Compute<'_>) -> Result<Prebuild, String> {
    let code = record.stage.program;
    let id = shaderpack::program_id(code).ok_or("shader not found")?;
    let cs = record.fspx_container().ok_or("shader not found")?;
    if program_ids(&cs).as_slice() != [(id, HwStage::Cs)] {
        return Err("pack compute metadata does not describe the program".into());
    }
    let instructions = hayt_shader::gfx10::decode(code).map_err(|_| "pack compute program does not decode")?;
    if instructions.iter().any(|inst| inst.name() == Some("s_sethalt")) {
        return Err("pack compute program uses a wave halt".into());
    }
    Ok(Prebuild::compute(&cs))
}

/// A container's own bytes, as the title passes it, of a source that may run on after it.
fn own_size(bytes: &[u8]) -> Option<&[u8]> {
    let size = u32::from_le_bytes(bytes.get(0x18..0x1c)?.try_into().ok()?) as usize;
    bytes.get(..size)
}

/// The hash instructions each native program of a container starts with.
fn program_ids(bytes: &[u8]) -> Vec<(ProgramId, HwStage)> {
    let Ok(c) = Container::parse(bytes) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Vec::new();
    };
    native_programs(part.data)
        .map(|programs| {
            (programs.iter())
                .filter_map(|p| Some((shaderpack::program_id(&p.code)?, p.stage)))
                .collect()
        })
        .unwrap_or_default()
}

/// Whether the Metal pipeline archive is usable after a prebuild pass.
///
/// Succeeds when this pass persisted or hit an archive (`saved == 1` with at
/// least one resolved or pre-listed pipeline), or when pre-cached pipelines
/// already exist in loaded archive shards (`listed > 0 && shards_loaded > 0`)
/// with zero archive write failures even if the few remaining uncached jobs
/// produced no new shard writes.
fn metal_archive_usable(
    saved: u64,
    hits: u64,
    added: u64,
    failed: u64,
    listed: usize,
    shards_loaded: u64,
) -> bool {
    (saved == 1 && (hits + added > 0 || listed > 0))
        || (listed > 0 && shards_loaded > 0 && failed == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_hash_selects_a_stage_compatible_container_independent_of_scan_order() {
        let program = [42; 24];
        let earlier = (0, 2, HwStage::Vs);
        let matching = (0, 3, HwStage::Vs);
        let pixel = (0, 1, HwStage::Ps);
        for order in [[(matching, 9), (pixel, 9), (earlier, 8)], [(earlier, 8), (pixel, 9), (matching, 9)]] {
            let mut index = ProgramIndex { prefer_engine: true, ..ProgramIndex::default() };
            for (found, hash) in order {
                index.insert(program, found, &[hash]);
            }
            assert_eq!(index.get(program, Some(9), FIRST_GRAPHICS_STAGES), Some(matching));
            assert_eq!(index.get(program, Some(99), FIRST_GRAPHICS_STAGES), Some(earlier));
            assert_eq!(index.get(program, None, &[HwStage::Ps]), Some(pixel));
            assert_eq!(index.get(program, Some(9), &[HwStage::Cs]), None);
        }
    }

    #[test]
    fn metal_archive_usability_accepts_loaded_warm_cache_without_new_writes() {
        // Cold first build and incremental archive reuse.
        assert!(metal_archive_usable(1, 0, 10, 0, 0, 0));
        assert!(metal_archive_usable(1, 5, 0, 0, 0, 2));
        // Warm cache already loaded with zero write failures, only failing XPC leftovers remained.
        assert!(metal_archive_usable(0, 0, 0, 0, 28126, 175));
        // Real write failures still fail.
        assert!(!metal_archive_usable(0, 0, 0, 1, 28126, 175));
        // Missing/unloaded archive shards still fail even if a stale prebuilt list exists.
        assert!(!metal_archive_usable(0, 0, 0, 0, 28126, 0));
        // Cold run with nothing resolved or cached still fails.
        assert!(!metal_archive_usable(0, 0, 0, 0, 0, 0));
        // Loaded shards alone without any resolved or listed pipelines still fails.
        assert!(!metal_archive_usable(0, 0, 0, 0, 0, 175));
    }

    #[test]
    fn program_index_merge_is_deterministic_across_order() {
        let id = [7u8; 24];
        let a = (0, 1, HwStage::Vs);
        let b = (0, 5, HwStage::Vs);
        let c = (1, 0, HwStage::Ps);

        let build = |prefer_engine: bool, swap_order: bool| {
            let mut left = ProgramIndex { prefer_engine, ..ProgramIndex::default() };
            let mut right = ProgramIndex { prefer_engine, ..ProgramIndex::default() };
            left.insert(id, b, &[11]);
            left.insert(id, c, &[22]);
            right.insert(id, a, &[11]);
            if swap_order {
                right.merge(left);
                right
            } else {
                left.merge(right);
                left
            }
        };

        for prefer_engine in [false, true] {
            let ab = build(prefer_engine, false);
            let ba = build(prefer_engine, true);
            assert_eq!(
                ab.get(id, Some(11), FIRST_GRAPHICS_STAGES),
                ba.get(id, Some(11), FIRST_GRAPHICS_STAGES)
            );
            assert_eq!(ab.get(id, Some(11), FIRST_GRAPHICS_STAGES), Some(a));
            if prefer_engine {
                assert_eq!(ab.get(id, Some(22), &[HwStage::Ps]), Some(c));
                assert_eq!(ba.get(id, Some(22), &[HwStage::Ps]), Some(c));
            }
        }
    }

    #[test]
    fn select_jobs_compute_only_omits_graphics() {
        let all = select_jobs(2, 3, false);
        assert_eq!(
            all,
            vec![
                Job::Compute(0),
                Job::Compute(1),
                Job::Graphics(0),
                Job::Graphics(1),
                Job::Graphics(2),
            ]
        );
        let compute_only = select_jobs(2, 3, true);
        assert_eq!(compute_only, vec![Job::Compute(0), Job::Compute(1)]);
    }

    #[test]
    fn the_shader_files_found_are_kept_for_the_same_files_and_settings() {
        let dir = std::env::temp_dir().join(format!("hayt-shader-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("pipelines")).expect("a folder");
        let file = dir.join("archive");
        std::fs::write(&file, b"x").expect("a file");
        keep_shader_files(&dir, "stamp", std::slice::from_ref(&file));
        assert_eq!(kept_shader_files(&dir, "stamp"), Some(vec![file.clone()]));
        assert_eq!(kept_shader_files(&dir, "another"), None);
        assert_eq!(kept_shader_files(&dir, ""), None);
        std::fs::remove_file(&file).expect("removed");
        assert_eq!(kept_shader_files(&dir, "stamp"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cut short, a pre-build has made what the title was seen to need, then what stands beside it in the pack.
    #[test]
    fn what_was_used_comes_first_then_its_neighbours_in_the_pack() {
        let used = [Job::Graphics(5000), Job::Compute(10)];
        let mut todo = vec![(false, Job::Used(0)), (false, Job::Graphics(5000)), (true, Job::FirstTarget(5001))];
        todo.extend((0..8000).filter(|i| *i != 5000).map(|i| (true, Job::Graphics(i))));
        let got = buckets(todo, &used);
        assert_eq!(got.len(), 8002);
        let bucket = |job| got.iter().find(|(_, j)| *j == job).map(|(b, _)| *b);
        assert_eq!(bucket(Job::Used(0)), Some(0));
        assert_eq!(bucket(Job::Graphics(5000)), Some(0));
        for near in [4501, 4999, 5001, 5499] {
            assert_eq!(bucket(Job::Graphics(near)), Some(1), "{near}");
        }
        assert!(bucket(Job::Graphics(0)) > bucket(Job::Graphics(7000)));
        assert_eq!(bucket(Job::FirstTarget(5001)), got.iter().map(|(b, _)| *b).max());
        // Nothing used yet: still every pipeline once.
        let all = buckets((0..3000).map(|i| (true, Job::Compute(i))).collect(), &[]);
        assert_eq!(all.len(), 3000);
        assert!(all.iter().all(|(b, _)| (1..=3).contains(b)));
    }

    #[test]
    fn lpt_ordering_runs_heaviest_jobs_first_within_each_priority_bucket() {
        let mut todo = vec![
            (true, Job::Compute(0)),   // weight 100
            (true, Job::Graphics(0)),  // weight 500
            (false, Job::Compute(1)),  // weight 200
            (false, Job::Graphics(1)), // weight 200 (graphics tie-breaker wins)
            (false, Job::Compute(2)),  // weight 800
            (true, Job::Compute(3)),   // weight 500 (loses tie-breaker to Graphics(0))
        ];
        sort_todo_lpt(&mut todo, |job| match job {
            Job::Compute(0) => (100, false),
            Job::Graphics(0) => (500, true),
            Job::Compute(1) => (200, false),
            Job::Graphics(1) => (200, true),
            Job::Compute(2) => (800, false),
            Job::Compute(3) => (500, false),
            _ => (0, false),
        });
        let ordered: Vec<Job> = todo.into_iter().map(|(_, j)| j).collect();
        assert_eq!(
            ordered,
            vec![
                Job::Compute(2),
                Job::Graphics(1),
                Job::Compute(1),
                Job::Graphics(0),
                Job::Compute(3),
                Job::Compute(0),
            ]
        );
    }
}
