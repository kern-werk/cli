//! The terminal report of `kw estimator`: the model in a few lines, then the edge hardware, then the
//! predicted layer placement on each lab device. Read from the API's answer (model-overview's
//! app/view.py); a field that is missing shows as "—" rather than failing.

use std::fmt::Write;
use std::io::IsTerminal;

use serde_json::Value;

/// ANSI styling, on when stdout is a terminal and NO_COLOR is not set.
#[derive(Clone, Copy)]
pub struct Style(bool);

impl Style {
    pub fn detect() -> Self {
        Style(std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
    }
    #[cfg(test)]
    pub fn plain() -> Self {
        Style(false)
    }
    fn paint(self, code: &str, s: &str) -> String {
        if self.0 {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    fn bold(self, s: &str) -> String {
        self.paint("1", s)
    }
    fn dim(self, s: &str) -> String {
        self.paint("2", s)
    }
    fn green(self, s: &str) -> String {
        self.paint("32", s)
    }
    fn red(self, s: &str) -> String {
        self.paint("31", s)
    }
}

/// Bytes as the website shows them: 96 kB, 28.3 MB, 1.07 GB.
pub fn size(b: f64) -> String {
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.*} MB", if b >= 1e8 { 0 } else { 1 }, b / 1e6)
    } else {
        format!("{:.0} kB", b / 1e3)
    }
}

/// Counts as the website shows them: 1.2 k, 24 k, 7.03 M, 108.9 M, 3.49 G.
pub fn big(n: f64) -> String {
    let (v, unit, digits) = if n >= 1e9 {
        (n / 1e9, "G", if n >= 1e10 { 1 } else { 2 })
    } else if n >= 1e6 {
        (n / 1e6, "M", if n >= 1e7 { 1 } else { 2 })
    } else if n >= 1e3 {
        (n / 1e3, "k", if n >= 1e4 { 0 } else { 1 })
    } else {
        return format!("{n:.0}");
    };
    format!("{v:.digits$} {unit}")
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

fn f(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

fn shape(v: &Value) -> String {
    let dims: Vec<String> = v
        .as_array()
        .map(|a| {
            a.iter()
                .map(|d| d.as_i64().map(|d| d.to_string()).unwrap_or_else(|| "?".into()))
                .collect()
        })
        .unwrap_or_default();
    format!("[{}]", dims.join(", "))
}

fn takes(kind: &str) -> &str {
    match kind {
        "vision" => "Image",
        "audio" => "Audio",
        "text" => "Text",
        "vision-language" => "Image + text",
        "" | "unknown" => "Not clear from the file",
        k => k,
    }
}

fn returns(kind: &str) -> String {
    match kind {
        "next token" => "Next token",
        "encoder features" => "Encoder features",
        "enhanced signal" => "Enhanced audio",
        "generated audio" => "Generated audio",
        "detection" => "Detection",
        "segmentation" => "Segmentation",
        "classification" => "Classification",
        "per-frame scores" => "Scores per frame",
        "score" => "A single score",
        "embedding" => "An embedding",
        "dense prediction" => "A feature map",
        "" | "unknown" => "Not clear from the file",
        k => return k.to_string(),
    }
    .to_string()
}

/// Share of the placed layers predicted on the accelerator (fused ones go with their neighbour), as on
/// the website's step 4.
fn on_accel(b: &Value) -> Option<f64> {
    let (npu, cpu) = (f(b, "npu")?, f(b, "cpu")?);
    (npu + cpu > 0.0).then(|| npu / (npu + cpu))
}

/// Colours a table cell (already padded) from its text.
type Paint = Option<fn(Style, &str) -> String>;

/// Left-aligned columns; `right` marks the numeric ones.
fn table(out: &mut String, st: Style, head: &[&str], right: &[bool], rows: &[Vec<String>], color: &[Paint]) {
    let w: Vec<usize> = (0..head.len())
        .map(|i| {
            rows.iter()
                .map(|r| r[i].chars().count())
                .chain([head[i].chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |cells: &[String], paint: &dyn Fn(usize, String) -> String| {
        let mut l = String::from("  ");
        for (i, c) in cells.iter().enumerate() {
            let pad = " ".repeat(w[i] - c.chars().count());
            let cell = if right[i] {
                format!("{pad}{c}")
            } else {
                format!("{c}{pad}")
            };
            l += &paint(i, cell);
            if i + 1 < cells.len() {
                l += "   ";
            }
        }
        l.trim_end().to_string() + "\n"
    };
    let head: Vec<String> = head.iter().map(|h| h.to_string()).collect();
    out.push_str(&line(&head, &|_, c| st.dim(&c)));
    for r in rows {
        out.push_str(&line(r, &|i, c| match color.get(i).copied().flatten() {
            Some(p) => p(st, &c),
            None => c,
        }));
    }
}

pub fn render(j: &Value, host: &str, st: Style) -> String {
    let mut o = String::new();
    let file = &j["file"];
    let null = Value::Null;
    let m = j.get("model").unwrap_or(&null);

    // ---- header
    let _ = writeln!(
        o,
        "{}",
        st.bold(&format!(
            "{} · {}",
            s(file, "name"),
            size(f(file, "bytes").unwrap_or(0.0))
        ))
    );
    if let Some(sent) = f(file, "sent_bytes") {
        let _ = writeln!(
            o,
            "{}",
            st.dim(&format!(
                "weights stripped on this machine · {} of graph sent to {host}",
                size(sent)
            ))
        );
    }

    // ---- the model
    let _ = writeln!(o, "\n{}", st.bold("Model"));
    let mut kv = |k: &str, v: String| {
        let _ = writeln!(o, "  {}{v}", st.dim(&format!("{k:<14}"))); // pad first: escape codes have no width
    };
    let md = j.get("modality").unwrap_or(&null);
    let task = j.get("task").unwrap_or(&null);
    let detail = |d: &str| {
        if d.is_empty() {
            String::new()
        } else {
            format!(" · {d}")
        }
    };
    kv("Takes", format!("{}{}", takes(s(md, "kind")), detail(s(md, "detail"))));
    let stateful = task.pointer("/streaming/stateful").and_then(Value::as_bool) == Some(true);
    kv(
        "Returns",
        format!(
            "{}{}{}",
            returns(s(task, "kind")),
            detail(s(task, "detail")),
            if stateful { " · keeps state between calls" } else { "" }
        ),
    );
    let io = |k: &str| -> String {
        let list = j.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
        let mut parts: Vec<String> = list
            .iter()
            .take(4)
            .map(|x| format!("{} {} {}", s(x, "name"), shape(&x["shape"]), s(x, "dtype")))
            .collect();
        if list.len() > 4 {
            parts.push(format!("+{} more", list.len() - 4));
        }
        parts.join(" · ")
    };
    kv("Inputs", io("inputs"));
    kv("Outputs", io("outputs"));
    let macs = match (
        f(m, "macs"),
        s(m, "macs_unit"),
        m.get("macs_complete").and_then(Value::as_bool),
    ) {
        (None, ..) => "MACs not computable from this graph".to_string(),
        (Some(x), "token", _) => format!("{} MACs per token", big(x)),
        (Some(x), _, Some(false)) => format!("≥ {} MACs per call", big(x)),
        (Some(x), ..) => format!("{} MACs per call", big(x)),
    };
    kv(
        "Compute",
        format!("{} parameters · {macs}", f(m, "params").map(big).unwrap_or("—".into())),
    );
    kv(
        "Layers",
        format!(
            "{} layers · {} operator types · {} with weights",
            f(m, "layers").map(|x| x.to_string()).unwrap_or("—".into()),
            f(m, "op_types").unwrap_or(0.0),
            f(m, "weight_layers").unwrap_or(0.0)
        ),
    );
    let sz = j.get("sizes").unwrap_or(&null);
    let weights: Vec<String> = ["fp32", "fp16", "int8", "int4"]
        .iter()
        .filter_map(|p| f(sz, p).map(|b| format!("{} {}", p.to_uppercase(), size(b))))
        .collect();
    kv(
        "Weights",
        weights.join(" · ")
            + if m.get("already_quantized").and_then(Value::as_bool) == Some(true) {
                " · already holds quantization operators"
            } else {
                ""
            },
    );
    let blocks: Vec<&str> = j
        .pointer("/blocks/main")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|b| s(b, "name")).filter(|n| !n.is_empty()).collect())
        .unwrap_or_default();
    if !blocks.is_empty() {
        kv("Architecture", blocks.join(" → "));
    }
    let _ = kv;

    // ---- edge hardware
    let bd = j.get("boards").unwrap_or(&null);
    let _ = writeln!(o, "\n{}", st.bold("Edge hardware"));
    let _ = writeln!(
        o,
        "  {} of the {} edge devices in our catalogue can hold its weights · {} testable in our lab",
        st.bold(&f(bd, "fits").unwrap_or(0.0).to_string()),
        f(bd, "count").unwrap_or(0.0),
        f(bd, "in_lab").unwrap_or(0.0)
    );

    // ---- lab hardware: fit, and predicted placement
    let pl = j.get("placement").unwrap_or(&null);
    let _ = writeln!(o, "\n{}", st.bold("Lab hardware · predicted layer placement"));
    if let Some(e) = pl.get("error").and_then(Value::as_str) {
        let _ = writeln!(o, "  {} {e}", st.red("placement could not be predicted:"));
    }
    let fit_of = |catalogue: &str| -> Option<&Value> {
        bd.get("rows")?
            .as_array()?
            .iter()
            .find(|r| s(r, "product") == catalogue)
    };
    let mut boards: Vec<&Value> = pl
        .get("boards")
        .and_then(Value::as_array)
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    boards.sort_by(|a, b| {
        let key = |x: &Value| {
            (
                -(on_accel(x).unwrap_or(-1.0)),
                x.pointer("/spec/price_from_usd")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::MAX),
            )
        };
        key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let rows: Vec<Vec<String>> = boards
        .iter()
        .map(|b| {
            let fit = match fit_of(s(b, "catalogue")) {
                Some(r) if r.get("fits").and_then(Value::as_bool) == Some(true) => {
                    let p = s(r, "precision").to_uppercase();
                    match s(r, "level") {
                        "asis" => p,
                        "convert" => format!("{p}, converted"),
                        "quantize" => format!("{p}, quantized"),
                        _ => p,
                    }
                }
                Some(_) => "does not fit".into(),
                None => "—".into(),
            };
            let n = |k: &str| f(b, k).map(|x| x.to_string()).unwrap_or("—".into());
            vec![
                format!("{} {}", s(b, "vendor"), s(b, "name")).trim().to_string(),
                s(b, "accelerator").to_string(),
                fit,
                on_accel(b).map(|x| format!("{:.0}%", 100.0 * x)).unwrap_or("—".into()),
                format!("{} · {} · {}", n("npu"), n("cpu"), n("fused")),
                b.pointer("/heldout/acc_trees")
                    .and_then(Value::as_f64)
                    .map(|x| format!("{:.0}%", 100.0 * x))
                    .unwrap_or("—".into()),
                b.pointer("/spec/price_from_usd")
                    .and_then(Value::as_f64)
                    .map(|x| format!("${x:.0}"))
                    .unwrap_or("—".into()),
                b.pointer("/spec/power_w")
                    .and_then(Value::as_f64)
                    .map(|x| format!("{x} W"))
                    .unwrap_or("—".into()),
            ]
        })
        .collect();
    if !rows.is_empty() {
        fn pct(st: Style, c: &str) -> String {
            match c.trim().trim_end_matches('%').parse::<f64>() {
                Ok(x) if x >= 99.5 => st.green(c),
                Ok(x) if x < 50.0 => st.red(c),
                _ => c.to_string(),
            }
        }
        fn fits(st: Style, c: &str) -> String {
            if c.trim() == "does not fit" {
                st.red(c)
            } else {
                c.to_string()
            }
        }
        table(
            &mut o,
            st,
            &[
                "Hardware",
                "Runs on",
                "Fits as",
                "On accel.",
                "Accel · CPU · fused",
                "Accuracy",
                "Price",
                "Power",
            ],
            &[false, false, false, true, true, true, true, true],
            &rows,
            &[None, None, Some(fits), Some(pct), None, None, None, None],
        );
    }

    // ---- what falls back to the CPU, and where the prediction is weak
    let mut notes: Vec<String> = Vec::new();
    for b in &boards {
        let ops: Vec<String> = b
            .get("cpu_ops")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .take(4)
                    .filter_map(|x| Some(format!("{} ×{}", x.get(0)?.as_str()?, x.get(1)?.as_i64()?)))
                    .collect()
            })
            .unwrap_or_default();
        if !ops.is_empty() {
            notes.push(format!("{}: {} on the CPU", s(b, "name"), ops.join(", ")));
        }
        let unseen: Vec<&str> = b
            .get("unseen_ops")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if !unseen.is_empty() {
            notes.push(format!(
                "{}: never measured {}, so its prediction there is a guess",
                s(b, "name"),
                unseen.join(", ")
            ));
        }
    }
    if boards
        .iter()
        .any(|b| b.get("in_training").and_then(Value::as_bool) == Some(true))
    {
        notes.push(
            "this model is one of those we measured: the predictors saw its real placement while training".into(),
        );
    }
    if !notes.is_empty() {
        let _ = writeln!(o);
        for n in notes {
            let _ = writeln!(o, "  {} {n}", st.dim("·"));
        }
    }

    let _ = writeln!(
        o,
        "\n{}",
        st.dim("Predicted from the graph, not measured. Accuracy: how often the predictor was right on models it never saw.\n--json for the full answer.")
    );
    o
}
