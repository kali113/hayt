//! What a title pipeline is made of, kept on disk by its key, so that it can be made again without the title.
//!
//! The early list names the pipelines earlier runs drew with by key alone. The shader pack's records give most of
//! them back, but not all: in two sessions measured on one Apple 10 Mac, 384 of 2,360 and 951 of 3,470 used
//! pipelines were in no record (the title makes them with other targets or states than the pack lists). A run
//! therefore also writes each pipeline's parts when it first uses it: one line of text with its key, its programs
//! by stage and full BLAKE3, and its graphics state as numbers.
//!
//! A line is only believed if the pipeline it gives has the key it stands under, so neither a damaged line nor one
//! of another version can give a wrong pipeline: it gives none.

use std::collections::HashMap;
use std::sync::Arc;

use super::Shader;
use super::host::GraphicsState;

/// The stages a line may name, as [`Shader::stage`] has them.
const STAGES: [&str; 5] = ["compute", "vertex", "mesh", "geometry", "pixel"];

/// The line for the pipeline `key`.
pub(super) fn write(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let programs: Vec<String> = shaders
        .iter()
        .map(|s| format!("{}:{}", s.stage, blake3::Hash::from(s.full_hash).to_hex()))
        .collect();
    let state = graphics.map_or_else(|| "-".to_owned(), GraphicsState::to_line);
    format!("{key} {} {state}", programs.join(","))
}

/// A line read back: the programs it needs, and the state.
pub struct Recipe {
    pub key: String,
    /// Each program's stage and full BLAKE3.
    pub programs: Vec<(&'static str, [u8; 32])>,
    state: String,
}

impl Recipe {
    pub fn is_compute(&self) -> bool {
        self.state == "-"
    }

    fn read(line: &str) -> Option<Recipe> {
        let mut parts = line.splitn(3, ' ');
        let (key, programs, state) = (parts.next()?, parts.next()?, parts.next()?);
        if key.len() != 32 {
            return None;
        }
        let programs = programs
            .split(',')
            .map(|p| {
                let (stage, hash) = p.split_once(':')?;
                let stage = STAGES.into_iter().find(|s| *s == stage)?;
                Some((stage, *blake3::Hash::from_hex(hash).ok()?.as_bytes()))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Recipe { key: key.to_owned(), programs, state: state.to_owned() })
    }

    /// Its shaders and state, with each program's container from `container`; `None` if one is not to be had or what
    /// comes out is not the pipeline `key` names.
    #[allow(clippy::type_complexity)]
    pub(super) fn parts(
        &self,
        container: impl Fn(&[u8; 32]) -> Option<Vec<u8>>,
    ) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
        let graphics = match self.is_compute() {
            true => None,
            false => Some(Box::new(GraphicsState::from_line(&self.state)?)),
        };
        let shaders = self
            .programs
            .iter()
            .map(|(stage, hash)| {
                let bytes = container(hash)?;
                (blake3::hash(&bytes).as_bytes() == hash).then(|| Arc::new(Shader::new(stage, &bytes)))
            })
            .collect::<Option<Vec<_>>>()?;
        (super::pipeline_key(&shaders, graphics.as_deref()) == self.key).then_some((shaders, graphics))
    }
}

/// The lines of a file by key; lines that do not read are left out.
pub(super) fn read_all(text: &str) -> HashMap<String, Recipe> {
    text.lines().filter_map(Recipe::read).map(|r| (r.key.clone(), r)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shaders() -> Vec<Arc<Shader>> {
        vec![Arc::new(Shader::new("vertex", b"first program")), Arc::new(Shader::new("pixel", b"second program"))]
    }

    fn container(hash: &[u8; 32]) -> Option<Vec<u8>> {
        [&b"first program"[..], b"second program"].into_iter().find(|b| blake3::hash(b).as_bytes() == hash).map(<[u8]>::to_vec)
    }

    #[test]
    fn a_line_gives_back_the_same_pipeline() {
        let state = GraphicsState::for_test_all_different();
        let key = super::super::pipeline_key(&shaders(), Some(&state));
        let line = write(&key, &shaders(), Some(&state));
        assert!(!line.contains('\n'));
        let all = read_all(&format!("garbage\n{line}\n"));
        let (made, back) = all[&key].parts(container).expect("the pipeline");
        assert_eq!(made.len(), 2);
        assert_eq!(back.expect("a state").describe(), state.describe());
    }

    #[test]
    fn a_compute_line_has_no_state() {
        let cs = vec![Arc::new(Shader::new("compute", b"first program"))];
        let key = super::super::pipeline_key(&cs, None);
        let all = read_all(&write(&key, &cs, None));
        assert!(all[&key].is_compute());
        assert!(all[&key].parts(container).expect("the pipeline").1.is_none());
    }

    #[test]
    fn a_changed_or_cut_line_gives_nothing() {
        let state = GraphicsState::for_test_all_different();
        let key = super::super::pipeline_key(&shaders(), Some(&state));
        let line = write(&key, &shaders(), Some(&state));
        let numbers = line.rfind(' ').expect("the state") + 1;
        for at in numbers..line.len() {
            let mut changed = line.clone().into_bytes();
            changed[at] = if changed[at] == b'1' { b'2' } else { b'1' };
            let changed = String::from_utf8(changed).expect("text");
            let same = read_all(&changed).get(&key).and_then(|r| r.parts(container)).is_some();
            assert!(!same, "byte {at} changed and the line was still believed");
            let cut = read_all(&line[..at]).get(&key).and_then(|r| r.parts(container)).is_some();
            assert!(!cut, "cut at {at} and the line was still believed");
        }
        // A program that is not to be had.
        assert!(read_all(&line)[&key].parts(|_| None).is_none());
    }
}
