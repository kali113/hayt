//! Opt-in recording at the compiler boundary, before cache insertion.
use super::{Mutex, OnceLock, Request, ResultRef};
use hayt_metal_bridge::{bridge as metal, pipeline_trace};
use hayt_shader::emit::trace;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct Capture {
    epoch: Instant,
    sequence: AtomicU64,
    file: Mutex<Option<File>>,
    pipelines: Mutex<Option<File>>,
    pipeline_sequence: AtomicU64,
}

impl Capture {
    fn open() -> Option<Self> {
        let path = std::env::var_os("HAYT_SHADER_CAPTURE").filter(|v| !v.is_empty())?;
        if !crate::metal::on() {
            return None;
        }
        match Self::create(Path::new(&path)) {
            Ok(capture) => {
                tracing::info!(?path, "shader capture started");
                Some(capture)
            }
            Err(error) => {
                tracing::warn!(?path, %error, "cannot start shader capture");
                None
            }
        }
    }

    fn create(path: &Path) -> io::Result<Self> {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".pso");
        let psos = create_stream(Path::new(&sidecar), pipeline_trace::HEADER, metal::ABI)?;
        let shaders = match create_stream(path, trace::HEADER, trace::VERSION) {
            Ok(shaders) => shaders,
            Err(error) => {
                drop(psos);
                remove_incomplete(Path::new(&sidecar));
                return Err(error);
            }
        };
        Ok(Self {
            epoch: Instant::now(),
            sequence: AtomicU64::new(0),
            file: Mutex::new(Some(shaders)),
            pipelines: Mutex::new(Some(psos)),
            pipeline_sequence: AtomicU64::new(0),
        })
    }

    fn start(&self, kind: Option<u64>) -> Recording<'_> {
        static WORKERS: AtomicU64 = AtomicU64::new(0);
        thread_local! {
            static WORKER: u64 = WORKERS.fetch_add(1, Ordering::Relaxed);
        }
        let counter = if kind.is_some() {
            &self.pipeline_sequence
        } else {
            &self.sequence
        };
        Recording {
            capture: self,
            worker: WORKER.with(|worker| *worker),
            sequence: counter.fetch_add(1, Ordering::Relaxed),
            start: Instant::now(),
            kind: kind.unwrap_or_default(),
        }
    }
}

fn create_stream(path: &Path, header: &[u8], version: u64) -> io::Result<File> {
    let mut file = File::create_new(path)?;
    if let Err(error) = file
        .write_all(header)
        .and_then(|()| file.write_all(&version.to_le_bytes()))
    {
        drop(file);
        remove_incomplete(path);
        return Err(error);
    }
    Ok(file)
}

fn remove_incomplete(path: &Path) {
    if let Err(error) = std::fs::remove_file(path) {
        tracing::warn!(?path, %error, "cannot remove incomplete capture file");
    }
}

pub(crate) struct Recording<'a> {
    capture: &'a Capture,
    sequence: u64,
    worker: u64,
    start: Instant,
    kind: u64,
}

pub(crate) fn shader<T, E: std::fmt::Display>(
    req: Request<'_>,
    compile: impl FnOnce() -> Result<T, E>,
    view: impl for<'a> FnOnce(&'a T) -> ResultRef<'a>,
) -> Result<T, E> {
    let recording = start(None);
    let result = compile();
    if let Some(recording) = recording {
        let elapsed_ns = recording.start.elapsed().as_nanos() as u64;
        let reason;
        let output = match &result {
            Ok(value) => view(value),
            Err(error) => {
                reason = error.to_string();
                ResultRef::Refused(&reason)
            }
        };
        recording.finish(req, output, elapsed_ns);
    }
    result
}

pub(crate) fn pipeline(kind: u64) -> Option<Recording<'static>> {
    start(Some(kind))
}

fn start(kind: Option<u64>) -> Option<Recording<'static>> {
    static CAPTURE: OnceLock<Option<Capture>> = OnceLock::new();
    let capture = CAPTURE.get_or_init(Capture::open).as_ref()?;
    Some(capture.start(kind))
}

impl Recording<'_> {
    fn finish(self, req: Request<'_>, output: ResultRef<'_>, elapsed_ns: u64) {
        let attempt = trace::Attempt {
            sequence: self.sequence,
            worker: self.worker,
            start_ns: self.start.duration_since(self.capture.epoch).as_nanos() as u64,
            elapsed_ns,
            native: false,
            digest: *blake3::hash(&output.payload()).as_bytes(),
        };
        // Neither the compiler nor the payload hash runs under the file lock.
        let bytes = attempt.encode(req);
        write(&self.capture.file, bytes, "shader");
    }

    fn attempt(&self) -> pipeline_trace::Attempt {
        pipeline_trace::Attempt {
            elapsed_ns: self.start.elapsed().as_nanos() as u64,
            sequence: self.sequence,
            worker: self.worker,
            start_ns: self.start.duration_since(self.capture.epoch).as_nanos() as u64,
            kind: self.kind,
            ..Default::default()
        }
    }

    pub(crate) fn compute(self, a: &metal::PipelineArgs, program: &[u8]) {
        let record = pipeline_trace::Attempt {
            ok: a.ok,
            threads: a.threads,
            convert_us: a.convert_us,
            build_us: a.build_us,
            ..self.attempt()
        };
        self.save(record.encode(None, [program, &[], &[]]));
    }

    pub(crate) fn graphics(self, a: &metal::GraphicsArgs, programs: [&[u8]; 3]) {
        let record = pipeline_trace::Attempt {
            ok: a.ok,
            threads: a.threads,
            convert_us: a.convert_us,
            build_us: a.build_us,
            ..self.attempt()
        };
        self.save(record.encode(Some(a), programs));
    }

    fn save(self, mut bytes: Option<Vec<u8>>) {
        if let Some(data) = &mut bytes {
            let digest = blake3::hash(data);
            data.extend(digest.as_bytes());
        }
        write(&self.capture.pipelines, bytes, "pipeline");
    }
}

fn write(file: &Mutex<Option<File>>, bytes: Option<Vec<u8>>, stream: &str) {
    let mut slot = file.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = slot.as_mut() else { return };
    let written = bytes
        .ok_or_else(|| std::io::Error::other("oversized trace record"))
        .and_then(|buf| f.write_all(&buf));
    if let Err(error) = written {
        tracing::warn!(%error, stream, "shader capture incomplete");
        *slot = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayt_shader::emit::trace::{Context, Kind};
    use std::fs;

    #[test]
    fn existing_capture_files_are_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shader");
        let sidecar = path.with_extension("pso");
        fs::write(&path, b"existing shader trace").unwrap();
        assert!(Capture::create(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"existing shader trace");
        assert!(!sidecar.exists());

        let other = dir.path().join("other");
        fs::write(other.with_extension("pso"), b"existing sidecar").unwrap();
        assert!(Capture::create(&other).is_err());
        assert_eq!(
            fs::read(other.with_extension("pso")).unwrap(),
            b"existing sidecar"
        );
        assert!(!other.exists());
    }

    #[test]
    fn concurrent_streams_share_workers_and_keep_separate_sequences() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shader");
        let capture = Capture::create(&path).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let capture = &capture;
                scope.spawn(move || {
                    let shader = capture.start(None);
                    let pipeline = capture.start(Some(metal::ONLY_CACHED));
                    assert_eq!(shader.worker, pipeline.worker);
                    pipeline.compute(
                        &metal::PipelineArgs {
                            kind: 0,
                            dxil: 0,
                            len: 0,
                            ok: 2,
                            handle: 0,
                            threads: [0; 3],
                            convert_us: 0,
                            build_us: 0,
                            err: [0; 256],
                        },
                        b"program",
                    );
                    let request = Request {
                        first: b"invalid shader",
                        options: Default::default(),
                        kind: Kind::Single(Context::default()),
                    };
                    shader.finish(request, ResultRef::Refused("test"), 0);
                });
            }
        });
        drop(capture);
        let shaders = fs::read(&path).unwrap();
        let pipelines = fs::read(path.with_extension("pso")).unwrap();
        let shaders = trace::parse(&shaders).unwrap();
        let pipelines = pipeline_trace::parse(&pipelines, |b| *blake3::hash(b).as_bytes()).unwrap();
        assert_eq!(shaders.len(), 8);
        assert_eq!(pipelines.len(), 8);
        for pipeline in pipelines {
            let shader = shaders
                .iter()
                .find(|s| s.attempt.worker == pipeline.attempt.worker)
                .unwrap();
            assert!(shader.attempt.start_ns <= pipeline.attempt.start_ns);
            assert_eq!(pipeline.attempt.kind, metal::ONLY_CACHED);
            assert_eq!(pipeline.attempt.ok, 2);
        }
    }
}
