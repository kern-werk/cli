//! kw: Kernwerk's command-line tool. One subcommand per thing a customer can do with us;
//! `kw estimator`, `kw model-strip`. Arguments: bpaf (derive), help from the doc comments.

mod estimator;
mod model_strip;
mod report;

use std::process::ExitCode;

use bpaf::Bpaf;

/// Kernwerk's command-line tool
#[derive(Debug, Clone, Bpaf)]
#[bpaf(options, version)]
enum Cmd {
    /// Which edge hardware can run a model, and how much of it on the accelerator
    #[bpaf(command)]
    Estimator(#[bpaf(external(estimator::args))] estimator::Args),
    /// Write a copy of a model without its weights: the graph only, a few kB
    #[bpaf(command)]
    ModelStrip(#[bpaf(external(model_strip::args))] model_strip::Args),
}

fn main() -> ExitCode {
    let result = match cmd().run() {
        Cmd::Estimator(a) => estimator::main(a),
        Cmd::ModelStrip(a) => model_strip::main(a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kw: {e}");
            ExitCode::FAILURE
        }
    }
}
