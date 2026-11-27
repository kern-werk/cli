//! `kw model-strip model.onnx`: write a copy of the model without its weights, with onnx-stripper.
//!
//! Every learned tensor becomes a reference to a weights.bin that is never written; names, types and
//! shapes stay, so the copy is a valid ONNX model of a few kB that tools reading only the graph
//! (like `kw estimator`, or the platform's website) see as the full one.

use std::path::{Path, PathBuf};

use bpaf::Bpaf;

use crate::report;

// `kw model-strip`'s arguments; its description is on the command, in main.rs
#[derive(Debug, Clone, Bpaf)]
pub struct Args {
    /// Where to write the stripped model [default: MODEL.stripped.onnx, next to it]
    #[bpaf(short, long, argument("PATH"))]
    pub output: Option<PathBuf>,
    /// The .onnx model
    #[bpaf(positional("MODEL"))]
    pub model: PathBuf,
}

pub fn main(a: Args) -> Result<(), String> {
    let bytes = std::fs::read(&a.model).map_err(|e| format!("{}: {e}", a.model.display()))?;
    let out = a.output.clone().unwrap_or_else(|| beside(&a.model));
    if same_file(&a.model, &out) {
        return Err(format!(
            "{}: will not overwrite the model itself, pick another --output",
            out.display()
        ));
    }

    // names kept, as for `kw estimator`; doc strings and metadata go
    let opts = onnx_stripper::Options {
        rename: false,
        ..Default::default()
    };
    let stripped = onnx_stripper::anonymize(&bytes, &opts).map_err(|e| format!("{}: {e}", a.model.display()))?;
    std::fs::write(&out, &stripped.model).map_err(|e| format!("{}: {e}", out.display()))?;

    for w in &stripped.report.warnings {
        eprintln!("kw: warning: {w}");
    }
    let n = stripped.report.stripped_tensors();
    println!(
        "{} · {} → {} · {} · {n} weight tensor{} stripped",
        a.model.display(),
        report::size(bytes.len() as f64),
        out.display(),
        report::size(stripped.model.len() as f64),
        if n == 1 { "" } else { "s" }
    );
    Ok(())
}

/// model.onnx → model.stripped.onnx, in the same folder.
fn beside(model: &Path) -> PathBuf {
    let stem = model
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    model.with_file_name(format!("{stem}.stripped.onnx"))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}
