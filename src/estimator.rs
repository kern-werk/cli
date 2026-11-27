//! `kw estimator model.onnx`: strip the weights here, send the graph to the platform's API, and print
//! what it says about the model and the edge hardware (or, with `--json`, the API's answer itself).
//!
//! The weights never leave this machine: onnx-stripper replaces every learned tensor by a reference
//! to a weights.bin that is never written, keeping names, types and shapes. The API reads only
//! those, so its answer is the same as for the full model, from an upload of a few kB.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bpaf::Bpaf;
use serde_json::Value;

use crate::report;

pub const DEFAULT_API: &str = "https://platform.kernwerk.org";

// `kw estimator`'s arguments; its description is on the command, in main.rs
#[derive(Debug, Clone, Bpaf)]
pub struct Args {
    /// Print the API's full answer as JSON instead of the report
    pub json: bool,
    /// The platform's API
    #[bpaf(long, env("KW_API"), argument("URL"), fallback(DEFAULT_API.to_string()), display_fallback)]
    pub api: String,
    /// The .onnx model. Its weights are stripped here and never sent
    #[bpaf(positional("MODEL"))]
    pub model: PathBuf,
}

pub fn main(a: Args) -> Result<(), String> {
    let text = run(a, report::Style::detect())?;
    std::io::stdout()
        .lock()
        .write_all(text.as_bytes())
        .map_err(|e| e.to_string())
}

/// Strip, send, and return what to print: the report, or the JSON.
fn run(mut a: Args, style: report::Style) -> Result<String, String> {
    a.api = a.api.trim_end_matches('/').to_string();
    let name = a
        .model
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !name.to_lowercase().ends_with(".onnx") {
        return Err(format!(
            "{}: expected an .onnx file (export a PyTorch model with torch.onnx.export)",
            a.model.display()
        ));
    }
    let bytes = std::fs::read(&a.model).map_err(|e| format!("{}: {e}", a.model.display()))?;

    let status = Status::new();
    status.say(&format!(
        "stripping the weights on this machine · {}",
        report::size(bytes.len() as f64)
    ));
    // names kept: the architecture and the layer names come from them; doc strings and metadata go
    let opts = onnx_stripper::Options {
        rename: false,
        ..Default::default()
    };
    let stripped = onnx_stripper::anonymize(&bytes, &opts).map_err(|e| format!("{name}: {e}"))?;
    drop(bytes);

    status.say(&format!(
        "sending the graph only to {} · {}",
        host(&a.api),
        report::size(stripped.model.len() as f64)
    ));
    let answer = post(&a.api, &name, &stripped.model);
    status.clear();
    let mut j = answer?;
    let original = std::fs::metadata(&a.model).map(|m| m.len()).unwrap_or(0);
    as_on_disk(&mut j, original);

    Ok(if a.json {
        serde_json::to_string_pretty(&j).map_err(|e| e.to_string())? + "\n"
    } else {
        report::render(&j, &host(&a.api), style)
    })
}

/// The API saw the stripped copy: report the file as the user has it.
fn as_on_disk(j: &mut Value, original: u64) {
    if let Some(f) = j.get_mut("file").and_then(Value::as_object_mut) {
        if let Some(sent) = f.remove("bytes") {
            f.insert("sent_bytes".into(), sent);
        }
        if let Some(sha) = f.remove("sha256") {
            f.insert("sent_sha256".into(), sha); // of the stripped copy, not of the user's file
        }
        f.insert("bytes".into(), original.into());
    }
    if let Some(s) = j.get_mut("sizes").and_then(Value::as_object_mut) {
        s.insert("file_bytes".into(), original.into());
    }
}

fn host(api: &str) -> String {
    api.split("://").nth(1).unwrap_or(api).trim_end_matches('/').to_string()
}

/// POST the model as the multipart field "file", as the website does.
fn post(api: &str, name: &str, model: &[u8]) -> Result<Value, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let boundary = format!("kw-boundary-{nanos:x}-{:x}", std::process::id());
    let body = multipart(&boundary, name, model);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        // the machine may be asleep (it starts on the first request) and a large graph takes a while
        .timeout_global(Some(Duration::from_secs(300)))
        .http_status_as_error(false)
        .user_agent(format!("kw/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .into();
    let url = format!("{api}/api/overview");
    let mut resp = agent
        .post(&url)
        .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| format!("cannot reach {url}: {e}"))?;
    let code = resp.status().as_u16();
    let text = resp
        .body_mut()
        .with_config()
        .limit(64 << 20)
        .read_to_string()
        .map_err(|e| format!("{url}: reading the answer: {e}"))?;
    let j: Option<Value> = serde_json::from_str(&text).ok();
    if code != 200 {
        let detail = j
            .as_ref()
            .and_then(|j| j.get("detail"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| text.chars().take(300).collect());
        return Err(format!("the platform answered {code}: {detail}"));
    }
    j.ok_or_else(|| format!("{url} did not answer JSON"))
}

fn multipart(boundary: &str, name: &str, data: &[u8]) -> Vec<u8> {
    let name: String = name
        .chars()
        .map(|c| if c == '"' || c.is_control() { '_' } else { c })
        .collect();
    let mut b = Vec::with_capacity(data.len() + 256);
    b.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n\
             Content-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    b.extend_from_slice(data);
    b.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    b
}

/// One line of progress on stderr, rewritten in place; nothing when stderr is not a terminal.
struct Status(bool);

impl Status {
    fn new() -> Self {
        Status(std::io::stderr().is_terminal())
    }
    fn say(&self, msg: &str) {
        if self.0 {
            eprint!("\r\x1b[2K{msg}…");
        }
    }
    fn clear(&self) {
        if self.0 {
            eprint!("\r\x1b[2K");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_stripper::proto;
    use std::io::Read;
    use std::net::TcpListener;

    fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    /// A one-request stand-in for the platform's API: answers `answer`, hands back the request.
    fn api_once(answer: &'static str) -> (String, std::thread::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let (mut req, mut buf) = (Vec::new(), [0u8; 1 << 16]);
            loop {
                let n = conn.read(&mut buf).unwrap();
                req.extend_from_slice(&buf[..n]);
                let done = find(&req, b"\r\n\r\n").is_some_and(|end| {
                    let head = String::from_utf8_lossy(&req[..end]).to_lowercase();
                    let len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .map(|v| v.trim().parse().unwrap());
                    req.len() >= end + 4 + len.unwrap_or(0)
                });
                if done || n == 0 {
                    break;
                }
            }
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                answer.len()
            );
            conn.write_all(reply.as_bytes()).unwrap();
            req
        });
        (url, server)
    }

    #[test]
    fn a_model_is_sent_and_reported() {
        // a tiny model: one 64 × 64 weight
        let weight = 0.5f32.to_le_bytes().repeat(64 * 64);
        let tensor = proto::TensorProto {
            name: "w".into(),
            dims: vec![64, 64],
            data_type: 1,
            raw_data: weight,
            ..Default::default()
        };
        let node = proto::NodeProto {
            op_type: "Identity".into(),
            input: vec!["w".into()],
            output: vec!["y".into()],
            ..Default::default()
        };
        let graph = proto::GraphProto {
            name: "g".into(),
            node: vec![node],
            initializer: vec![tensor],
            output: vec![proto::ValueInfoProto {
                name: "y".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let opset = proto::OperatorSetIdProto {
            version: 17,
            ..Default::default()
        };
        let model = proto::ModelProto {
            ir_version: 8,
            opset_import: vec![opset],
            graph: Some(graph).into(),
            ..Default::default()
        };
        let dir = std::env::temp_dir().join(format!("kw-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.onnx");
        std::fs::write(&path, onnx_stripper::serialize_model(&model).unwrap()).unwrap();

        let (api, server) =
            api_once(r#"{"file": {"name": "tiny.onnx", "bytes": 120, "sha256": "ab"}, "model": {"params": 4096}}"#);
        let out = run(
            Args {
                json: false,
                api: api.clone(),
                model: path,
            },
            report::Style::plain(),
        )
        .unwrap();
        let sent = server.join().unwrap();
        std::fs::remove_dir_all(dir).ok();

        assert!(find(&sent, b"POST /api/overview ").is_some() && find(&sent, b"filename=\"tiny.onnx\"").is_some());
        assert!(out.starts_with("tiny.onnx · 16 kB\n"), "{out}");
        assert!(
            out.contains(&format!("of graph sent to {}", host(&api))) && out.contains("4.1 k parameters"),
            "{out}"
        );
    }
}
