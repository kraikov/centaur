mod support;

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::{Value, json};
use uuid::Uuid;

use support::write_executable;

const THREAD_KEY: &str = "slack:C123:123.456";
const SESSION_ID: &str = "ses_centaur-slack-C123-123.456";

/// Stand-in for `opencode`: logs its password, argv, and the environment the
/// harness sets, then stays up like a server. The HTTP side is [`FakeOpenCode`],
/// which listens on the port each logged `serve` was given.
fn fake_opencode_bin(dir: &Path) -> PathBuf {
    let script = format!(
        concat!(
            "#!/bin/sh\n",
            "printf '%s|%s|%s%s%s\\n' \"$OPENCODE_PASSWORD\" \"$*\" \"$OPENCODE_DISABLE_AUTOUPDATE\" ",
            "\"$OPENCODE_DISABLE_MODELS_FETCH\" \"$OPENCODE_DISABLE_CLAUDE_CODE\" >> '{dir}/argv'\n",
            "exec sleep 120\n",
        ),
        dir = dir.display(),
    );
    let path = dir.join("opencode");
    write_executable(&path, script);
    path
}

#[derive(Default)]
struct FakeState {
    /// Sessions by id, with their selected model. They outlive each `serve`,
    /// as OpenCode's on-disk sessions do.
    sessions: HashMap<String, Value>,
    /// Sessions whose execution is still running.
    running: HashSet<String>,
    subscribers: Vec<TcpStream>,
    /// Every authorized request: method, path, and body.
    requests: Vec<(String, String, Value)>,
    unauthorized: usize,
    events: u64,
}

/// An in-process OpenCode V2 API: sessions, prompts scripted by their text,
/// interrupts, and the `/api/event` stream.
#[derive(Clone)]
struct FakeOpenCode {
    dir: PathBuf,
    state: Arc<Mutex<FakeState>>,
}

impl FakeOpenCode {
    fn start(dir: &Path) -> Self {
        let fake = Self {
            dir: dir.to_path_buf(),
            state: Arc::default(),
        };
        let watcher = fake.clone();
        std::thread::spawn(move || {
            let mut served = 0;
            loop {
                let launches = watcher.launches();
                for (password, args, _) in launches.iter().skip(served) {
                    let port = args.rsplit(' ').next().unwrap();
                    let listener = TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
                    let fake = watcher.clone();
                    let password = password.clone();
                    std::thread::spawn(move || {
                        for stream in listener.incoming().flatten() {
                            let fake = fake.clone();
                            let password = password.clone();
                            std::thread::spawn(move || fake.serve(stream, &password));
                        }
                    });
                }
                served = launches.len();
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        fake
    }

    /// Each `opencode` launch so far: password, argv, and environment flags.
    fn launches(&self) -> Vec<(String, String, String)> {
        std::fs::read_to_string(self.dir.join("argv"))
            .unwrap_or_default()
            .lines()
            .map(|line| {
                let mut fields = line.split('|').map(str::to_string);
                (
                    fields.next().unwrap(),
                    fields.next().unwrap(),
                    fields.next().unwrap(),
                )
            })
            .collect()
    }

    fn requests(&self, method: &str, path: &str) -> Vec<Value> {
        self.state
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter(|(m, p, _)| m == method && p == path)
            .map(|(_, _, body)| body.clone())
            .collect()
    }

    fn serve(&self, stream: TcpStream, password: &str) {
        let expected = format!(
            "Basic {}",
            BASE64_STANDARD.encode(format!("opencode:{password}"))
        );
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut stream = stream;
        loop {
            let mut request_line = String::new();
            if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                return;
            }
            let mut parts = request_line.split_whitespace();
            let method = parts.next().unwrap_or_default().to_string();
            let path = parts.next().unwrap_or_default().to_string();
            let mut authorized = false;
            let mut length = 0;
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).unwrap_or(0) == 0 {
                    return;
                }
                let header = header.trim_end();
                if header.is_empty() {
                    break;
                }
                let (name, value) = header.split_once(':').unwrap();
                match name.to_ascii_lowercase().as_str() {
                    "authorization" => authorized = value.trim() == expected,
                    "content-length" => length = value.trim().parse().unwrap(),
                    _ => {}
                }
            }
            let mut body = vec![0; length];
            if reader.read_exact(&mut body).is_err() {
                return;
            }
            let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);

            if !authorized {
                self.state.lock().unwrap().unauthorized += 1;
                respond(
                    &mut stream,
                    401,
                    &json!({"_tag": "UnauthorizedError", "message": "Authentication required"}),
                );
                continue;
            }
            self.state
                .lock()
                .unwrap()
                .requests
                .push((method.clone(), path.clone(), body.clone()));
            if (method.as_str(), path.as_str()) == ("GET", "/api/event") {
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                      data: {\"id\":\"evt_0\",\"type\":\"server.connected\",\"data\":{\"stream\":\"s\"}}\n\n\
                      : heartbeat\n\n",
                );
                self.state.lock().unwrap().subscribers.push(stream);
                return;
            }
            self.route(&mut stream, &method, &path, &body);
        }
    }

    fn route(&self, stream: &mut TcpStream, method: &str, path: &str, body: &Value) {
        let segments: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        match (method, segments.as_slice()) {
            ("GET", ["api", "info"]) => respond(
                stream,
                200,
                &json!({"version": "2.4.5", "pid": 1, "urls": [], "paths": {"tmp": "/tmp"}}),
            ),
            ("GET", ["api", "model", "default"]) => respond(
                stream,
                200,
                &json!({"location": {}, "data": {"providerID": "local", "id": "default-model"}}),
            ),
            ("POST", ["api", "session"]) => {
                let id = body["id"].as_str().unwrap().to_string();
                assert!(id.starts_with("ses"), "{id}");
                let model = {
                    let mut state = self.state.lock().unwrap();
                    // An existing session is returned as it is.
                    state
                        .sessions
                        .entry(id.clone())
                        .or_insert_with(|| body["model"].clone())
                        .clone()
                };
                let mut data = json!({"id": id, "projectID": "prj_1"});
                if !model.is_null() {
                    data["model"] = model;
                }
                respond(stream, 200, &json!({"data": data}));
            }
            ("POST", ["api", "session", id, "model"]) => {
                self.state
                    .lock()
                    .unwrap()
                    .sessions
                    .insert(id.to_string(), body["model"].clone());
                let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\n\r\n");
            }
            ("POST", ["api", "session", id, "prompt"]) => {
                assert!(
                    self.state.lock().unwrap().sessions.contains_key(*id),
                    "{id}"
                );
                respond(
                    stream,
                    200,
                    &json!({"data": {"id": "msg_user", "sessionID": id, "type": "user"}}),
                );
                self.run_prompt(id, body["text"].as_str().unwrap());
            }
            ("POST", ["api", "session", id, "interrupt"]) => {
                let interrupted = self.state.lock().unwrap().running.remove(*id);
                respond(stream, 200, &json!({"interrupted": interrupted}));
                if interrupted {
                    self.emit(
                        id,
                        "session.execution.interrupted",
                        json!({"reason": "user"}),
                    );
                }
            }
            _ => respond(
                stream,
                404,
                &json!({"_tag": "NotFound", "message": "no such route"}),
            ),
        }
    }

    /// The events OpenCode 2.4.5 publishes for a prompt, scripted by its text.
    fn run_prompt(&self, id: &str, text: &str) {
        let tokens =
            json!({"input": 10, "output": 5, "reasoning": 1, "cache": {"read": 0, "write": 0}});
        let model = json!({"providerID": "local", "id": "qwen4:35b-a3b-nvfp4"});
        // Another session's events, as a subagent's would be, are not this turn's.
        self.emit(
            "ses_other",
            "session.text.ended",
            json!({"assistantMessageID": "msg_x", "ordinal": 0, "text": "not ours"}),
        );
        self.emit(id, "session.execution.started", json!({}));
        if text.contains("slow") {
            self.state.lock().unwrap().running.insert(id.to_string());
            return;
        }
        let step = Uuid::new_v4().simple().to_string();
        let message = format!("msg_{step}");
        let part = |extra: Value| {
            let mut data = json!({"assistantMessageID": message, "ordinal": 0});
            data.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            data
        };
        self.emit(
            id,
            "session.step.started",
            part(json!({"agent": "build", "model": model, "started": 0})),
        );
        if text.contains("fail") {
            let error = json!({"type": "provider", "message": "model exploded", "status": 500});
            self.emit(id, "session.text.started", part(json!({})));
            self.emit(id, "session.text.delta", part(json!({"delta": "par"})));
            self.emit(id, "session.text.ended", part(json!({"text": "partial"})));
            self.emit(id, "session.step.failed", part(json!({"error": error})));
            self.emit(id, "session.execution.failed", json!({"error": error}));
            return;
        }
        if text.contains("permission") {
            self.state.lock().unwrap().running.insert(id.to_string());
            let call = json!({"id": "call_fetch", "name": "webfetch"});
            self.emit(id, "session.tool.input.started", part(call));
            self.emit(
                id,
                "permission.asked",
                json!({"id": "per_1", "action": "webfetch", "resources": ["https://example.com"]}),
            );
            return;
        }
        if text.contains("tool") {
            let call = format!("call_{step}");
            self.emit(id, "session.text.started", part(json!({})));
            self.emit(id, "session.text.delta", part(json!({"delta": "Checking"})));
            self.emit(
                id,
                "session.text.ended",
                part(json!({"text": "Checking now."})),
            );
            self.emit(
                id,
                "session.tool.input.started",
                part(json!({"id": call, "name": "shell"})),
            );
            self.emit(
                id,
                "session.tool.input.delta",
                part(json!({"id": call, "delta": "{\"command\""})),
            );
            self.emit(
                id,
                "session.tool.called",
                part(json!({"id": call, "input": {"command": "echo hi"}, "executed": true})),
            );
            self.emit(
                id,
                "session.tool.success",
                part(json!({
                    "id": call,
                    "content": [{"type": "text", "text": "hi\n"}],
                    "metadata": {"status": "completed", "truncated": false, "exit": 0},
                })),
            );
            self.emit(
                id,
                "session.step.ended",
                part(json!({"finish": "tool-calls", "cost": 0, "tokens": tokens})),
            );
            let message = format!("msg_{step}_2");
            let part = |extra: Value| {
                let mut data = json!({"assistantMessageID": message, "ordinal": 0});
                data.as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                data
            };
            self.emit(
                id,
                "session.step.started",
                part(json!({"agent": "build", "model": model, "started": 0})),
            );
            self.emit(id, "session.text.ended", part(json!({"text": "DONE"})));
            self.emit(
                id,
                "session.step.ended",
                part(json!({"finish": "stop", "cost": 0, "tokens": tokens})),
            );
        } else {
            self.emit(id, "session.reasoning.started", part(json!({})));
            self.emit(id, "session.reasoning.delta", part(json!({"delta": "Hmm"})));
            self.emit(id, "session.reasoning.delta", part(json!({"delta": "..."})));
            self.emit(
                id,
                "session.reasoning.ended",
                part(json!({"text": "Hmm..."})),
            );
            self.emit(id, "session.text.started", part(json!({"ordinal": 1})));
            self.emit(
                id,
                "session.text.delta",
                part(json!({"ordinal": 1, "delta": "Hello"})),
            );
            self.emit(
                id,
                "session.text.ended",
                part(json!({"ordinal": 1, "text": "Hello there"})),
            );
            self.emit(
                id,
                "session.step.ended",
                part(json!({"finish": "stop", "cost": 0, "tokens": tokens})),
            );
            self.emit(
                id,
                "session.usage.updated",
                json!({"cost": 0, "tokens": tokens}),
            );
        }
        self.emit(id, "session.execution.succeeded", json!({}));
    }

    fn emit(&self, session_id: &str, kind: &str, data: Value) {
        let mut data = data;
        data["sessionID"] = json!(session_id);
        let mut state = self.state.lock().unwrap();
        state.events += 1;
        let event = json!({
            "id": format!("evt_{}", state.events),
            "created": 0,
            "type": kind,
            "data": data,
        });
        let frame = format!("data: {event}\n\n");
        state
            .subscribers
            .retain_mut(|stream| stream.write_all(frame.as_bytes()).is_ok());
    }
}

fn respond(stream: &mut TcpStream, status: u16, body: &Value) {
    let body = body.to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
}

struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<Value>,
}

impl Server {
    fn start(bin: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_harness-server"))
            .arg("opencode")
            .env("CENTAUR_OPENCODE_BIN", bin)
            .env_remove("CENTAUR_OPENCODE_MODEL")
            .env_remove("OPENCODE_PASSWORD")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let (tx, rx) = mpsc::channel();
        let stdout = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx
                    .send(serde_json::from_str::<Value>(&line).unwrap())
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            stdin: child.stdin.take(),
            child,
            stdout: rx,
        }
    }

    fn send(&mut self, line: Value) {
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    fn user(&mut self, text: &str, extra: Value) {
        let mut line = json!({
            "type": "user",
            "thread_key": THREAD_KEY,
            "message": {"role": "user", "content": [{"type": "text", "text": text}]},
        });
        line.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        self.send(line);
    }

    /// Notifications up to and including the next one with `method`.
    fn read_until(&mut self, method: &str) -> Vec<Value> {
        let mut notifications = Vec::new();
        loop {
            let value = self
                .stdout
                .recv_timeout(Duration::from_secs(20))
                .unwrap_or_else(|_| panic!("no {method}: {notifications:#?}"));
            let done = value["method"] == method;
            notifications.push(value);
            if done {
                return notifications;
            }
        }
    }

    fn turn(&mut self, text: &str, extra: Value) -> Vec<Value> {
        self.user(text, extra);
        self.read_until("turn/completed")
    }

    /// Closes stdin, which stops the bridge and its server, and waits.
    fn stop(mut self) {
        self.stdin = None;
        self.child.wait().unwrap();
    }
}

fn items<'a>(turn: &'a [Value], method: &str) -> Vec<&'a Value> {
    turn.iter()
        .filter(|value| value["method"] == method)
        .map(|value| &value["params"]["item"])
        .collect()
}

fn status(turn: &[Value]) -> &Value {
    &turn.last().unwrap()["params"]["turn"]["status"]
}

fn error(turn: &[Value]) -> &str {
    turn.last().unwrap()["params"]["turn"]["error"]["message"]
        .as_str()
        .unwrap_or_default()
}

/// Completed agent messages as `(text, phase)`.
fn messages(turn: &[Value]) -> Vec<(Value, Value)> {
    items(turn, "item/completed")
        .into_iter()
        .filter(|item| item["type"] == "agentMessage")
        .map(|item| (item["text"].clone(), item["phase"].clone()))
        .collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("opencode-http-{name}-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn opencode_turns_render_text_tools_failures_interrupts_and_permission_requests() {
    let dir = temp_dir("turns");
    let fake = FakeOpenCode::start(&dir);
    let mut server = Server::start(&fake_opencode_bin(&dir));

    let text = server.turn("say hello", json!({"reasoning": "high"}));
    let tool = server.turn("use a tool", json!({}));
    let failed = server.turn("fail please", json!({}));
    server.user("slow", json!({}));
    server.read_until("turn/started");
    server.send(json!({"type": "interrupt", "thread_key": THREAD_KEY}));
    let interrupted = server.read_until("turn/completed");
    let after_interrupt = server.turn("say hello again", json!({}));
    let permission = server.turn("needs permission", json!({}));
    let after_permission = server.turn("say hello once more", json!({}));
    let bad_model = server.turn("say hello", json!({"model": "two words"}));
    server.stop();

    // A text turn: reasoning, then the answer, phased by the step's `stop`.
    for turn in [&text, &after_interrupt, &after_permission] {
        assert_eq!(status(turn), "completed", "{turn:#?}");
        assert_eq!(
            messages(turn),
            [(json!("Hello there"), json!("final_answer"))],
            "{turn:#?}"
        );
        // Text is not streamed unphased: the item starts with its phase.
        let started: Vec<&Value> = items(turn, "item/started")
            .into_iter()
            .filter(|item| item["type"] == "agentMessage")
            .map(|item| &item["phase"])
            .collect();
        assert_eq!(started, [&json!("final_answer")]);
        assert!(
            items(turn, "item/completed")
                .iter()
                .any(|item| item["type"] == "reasoning" && item["content"] == json!(["Hmm..."])),
            "{turn:#?}"
        );
    }
    let reasoning_deltas: Vec<&Value> = text
        .iter()
        .filter(|value| value["method"] == "item/reasoning/textDelta")
        .map(|value| &value["params"]["delta"])
        .collect();
    assert_eq!(
        reasoning_deltas,
        [&json!("Hmm"), &json!("...")],
        "{text:#?}"
    );

    // A tool turn: commentary, the shell call as a command, then the answer.
    assert_eq!(status(&tool), "completed", "{tool:#?}");
    assert_eq!(
        messages(&tool),
        [
            (json!("Checking now."), json!("commentary")),
            (json!("DONE"), json!("final_answer")),
        ],
        "{tool:#?}"
    );
    let completed = items(&tool, "item/completed");
    let command = completed
        .iter()
        .position(|item| {
            item["type"] == "commandExecution"
                && item["command"] == "echo hi"
                && item["aggregatedOutput"] == "hi\n"
                && item["exitCode"] == 0
                && item["status"] == "completed"
        })
        .unwrap_or_else(|| panic!("{tool:#?}"));
    let commentary = completed
        .iter()
        .position(|item| item["text"] == "Checking now.")
        .unwrap();
    assert!(commentary < command, "{tool:#?}");

    // A failed execution fails the turn with OpenCode's error, and the failed
    // step's partial text is not rendered.
    assert_eq!(status(&failed), "failed", "{failed:#?}");
    assert_eq!(error(&failed), "model exploded");
    assert!(messages(&failed).is_empty(), "{failed:#?}");

    assert_eq!(status(&interrupted), "interrupted", "{interrupted:#?}");

    // A permission request fails the turn instead of hanging it, and is
    // answered with an interrupt, never an approval.
    assert_eq!(status(&permission), "failed", "{permission:#?}");
    assert!(
        error(&permission).contains("permission to `webfetch` (https://example.com)"),
        "{permission:#?}"
    );

    // An invalid model fails its turn with wording Slack recognizes.
    assert_eq!(status(&bad_model), "failed", "{bad_model:#?}");
    assert!(
        error(&bad_model).starts_with("unsupported model `two words` for OpenCode"),
        "{bad_model:#?}"
    );

    // One server for the whole conversation: neither the interrupt nor the
    // failures restarted it. It is bound to loopback and password protected.
    let launches = fake.launches();
    assert_eq!(launches.len(), 1, "{launches:?}");
    let (password, args, flags) = &launches[0];
    assert_eq!(password.len(), 64);
    assert!(
        args.starts_with("serve --hostname 127.0.0.1 --port "),
        "{args}"
    );
    assert_eq!(flags, "111");
    assert_eq!(fake.state.lock().unwrap().unauthorized, 0);

    let sessions = fake.requests("POST", "/api/session");
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(
        sessions,
        [json!({"id": SESSION_ID, "location": {"directory": cwd}})]
    );
    let prompt_path = format!("/api/session/{SESSION_ID}/prompt");
    let prompts: Vec<Value> = fake.requests("POST", &prompt_path);
    assert_eq!(prompts.len(), 7, "{prompts:#?}");
    assert_eq!(
        prompts[0],
        json!({"text": "say hello", "delivery": "queue"})
    );
    // The user's interrupt and the permission request each stopped the execution.
    assert_eq!(
        fake.requests("POST", &format!("/api/session/{SESSION_ID}/interrupt"))
            .len(),
        2
    );
    // `reasoning: high` selects the `high` variant of the default model for
    // its turn, and the next turn clears it.
    assert_eq!(
        fake.requests("POST", &format!("/api/session/{SESSION_ID}/model")),
        [
            json!({"model": {"providerID": "local", "id": "default-model", "variant": "high"}}),
            json!({"model": {"providerID": "local", "id": "default-model"}}),
        ]
    );
    assert!(
        fake.state
            .lock()
            .unwrap()
            .requests
            .iter()
            .all(|(_, path, _)| !path.contains("/permission")),
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn opencode_resumes_the_session_in_a_new_process_and_on_a_model_change() {
    let dir = temp_dir("resume");
    let fake = FakeOpenCode::start(&dir);
    let bin = fake_opencode_bin(&dir);

    let mut server = Server::start(&bin);
    let first = server.turn("say hello", json!({}));
    // A bare model name is a model of the `local` provider.
    let switched = server.turn("say hello", json!({"model": "qwen4:35b-a3b-nvfp4"}));
    server.stop();

    // A new harness-server for the same thread, as after a sandbox restart.
    let mut server = Server::start(&bin);
    let resumed = server.turn("say hello", json!({}));
    server.stop();

    for turn in [&first, &switched, &resumed] {
        assert_eq!(status(turn), "completed", "{turn:#?}");
    }

    // Three servers (the model change restarts the bridge), each with its own
    // password, all for the same session id.
    let launches = fake.launches();
    assert_eq!(launches.len(), 3, "{launches:?}");
    let passwords: HashSet<&String> = launches.iter().map(|(password, _, _)| password).collect();
    assert_eq!(passwords.len(), 3);

    let cwd = std::env::current_dir().unwrap();
    let location = json!({"directory": cwd});
    let model = json!({"providerID": "local", "id": "qwen4:35b-a3b-nvfp4"});
    assert_eq!(
        fake.requests("POST", "/api/session"),
        [
            json!({"id": SESSION_ID, "location": location}),
            json!({"id": SESSION_ID, "location": location, "model": model}),
            json!({"id": SESSION_ID, "location": location}),
        ]
    );
    // The existing session kept its model, so the switch is applied to it.
    assert_eq!(
        fake.requests("POST", &format!("/api/session/{SESSION_ID}/model")),
        [json!({"model": model})]
    );
    assert_eq!(
        fake.requests("POST", &format!("/api/session/{SESSION_ID}/prompt"))
            .len(),
        3
    );
    assert_eq!(fake.state.lock().unwrap().sessions.len(), 1);

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn opencode_that_cannot_start_fails_the_turn_with_the_reason() {
    let dir = temp_dir("missing");
    let mut server = Server::start(&dir.join("no-such-opencode"));
    let turn = server.turn("say hello", json!({}));
    server.stop();

    assert_eq!(status(&turn), "failed", "{turn:#?}");
    assert!(
        error(&turn).starts_with("OpenCode did not start: failed to spawn"),
        "{turn:#?}"
    );
    let _ = std::fs::remove_dir_all(dir);
}
