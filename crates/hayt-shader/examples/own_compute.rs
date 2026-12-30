//! Writes the envelope of a compute program of our own to standard output, for `tools/tests/own-compute.sh`:
//! `own_compute <program hash> [plain-edges]`.

use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let plain = args.get(2).is_some_and(|a| a == "plain-edges");
    let Some(bytes) = args.get(1).and_then(|hash| hayt_shader::own_compute::payload(hash, plain)) else {
        let known: Vec<&str> = hayt_shader::own_compute::hashes().collect();
        eprintln!("usage: own_compute <{}> [plain-edges]", known.join("|"));
        std::process::exit(2);
    };
    std::io::stdout().write_all(&bytes).expect("write");
}
