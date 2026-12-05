//! OpenCode harness: drives `opencode serve`, OpenCode's V2 HTTP + SSE API.
//!
//! OpenCode has no stdio protocol, so the harness process the turn loop talks
//! to is a bridge: `harness-server opencode-bridge`, which owns one
//! `opencode serve` bound to 127.0.0.1 and translates between JSONL on its
//! stdio and the HTTP API. The bridge forwards OpenCode's session events
//! unchanged; [`OpenCodeEventNormalizer`] maps them onto Centaur's events.
//!
//! A turn is a `POST /api/session/{id}/prompt` and ends on
//! `session.execution.succeeded|failed|interrupted`. OpenCode persists the
//! session on disk under an id derived from the thread key, and creating a
//! session that exists returns it, so a respawn (after a crash or a model
//! switch) resumes the conversation.
//!
//! An interrupt stops the execution over the API and keeps the server running.
//!
//! OpenCode never gets to ask for permission: the sandbox config is expected
//! to allow or deny every action, and a `permission.asked` fails the turn
//! instead of hanging it.
//!
//! The model provider is configured in the sandbox's OpenCode config
//! (`OPENCODE_CONFIG`, see `contrib/opencode/opencode.json`), which the server
//! inherits along with the proxy and CA variables.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Child, Command as ProcessCommand, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use uuid::Uuid;

use crate::pi::{command_line, message_text};
use crate::protocol::UserInput;
use crate::{
    HarnessKind, HarnessServer, NormalizedContent, NormalizedEvent, NormalizedTokenUsage,
    NormalizedToolResult, Result, ThreadState,
};

/// Provider a bare model name belongs to: the sandbox's local model server.
const DEFAULT_PROVIDER: &str = "local";
/// OpenCode's HTTP Basic user; the password is per process.
const USERNAME: &str = "opencode";
const HOSTNAME: &str = "127.0.0.1";
/// How long `opencode serve` gets to answer `GET /api/info`.
const START_TIMEOUT: Duration = Duration::from_secs(60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// How long an interrupted execution gets to report that it stopped.
const INTERRUPT_SETTLE_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
pub struct OpenCodeHarness;

/// A model as OpenCode's API takes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelRef {
    provider: String,
    id: String,
    variant: Option<String>,
}

impl ModelRef {
    fn to_json(&self) -> Value {
        let mut model = json!({"providerID": self.provider, "id": self.id});
        if let Some(variant) = &self.variant {
            model["variant"] = json!(variant);
        }
        model
    }

    fn from_json(model: &Value) -> Option<Self> {
        Some(Self {
            provider: model["providerID"].as_str()?.to_string(),
            id: model["id"].as_str()?.to_string(),
            variant: model["variant"].as_str().map(str::to_string),
        })
    }
}

/// Any non-empty model is accepted, since the models are whatever the
/// sandbox's OpenCode config declares:
///
/// - a bare name (`qwen4:35b-a3b-nvfp4`) is a model of the `local` provider;
/// - `provider/model` is passed through, splitting at the first `/`;
/// - an optional `#variant` suffix selects a variant, as in OpenCode's own
///   model selectors.
///
/// OpenCode itself rejects a model its config does not have, failing the turn.
pub(crate) fn model_ref(model: &str) -> std::result::Result<ModelRef, String> {
    // "unsupported model" is one of the phrases Slack clears a thread's sticky
    // model on, so a rejected model doesn't fail every later turn.
    let unsupported = || {
        format!("unsupported model `{model}` for OpenCode; expected `model` or `provider/model`")
    };
    let trimmed = model.trim();
    let (selector, variant) = match trimmed.split_once('#') {
        Some((selector, variant)) => (selector, Some(variant)),
        None => (trimmed, None),
    };
    let (provider, id) = selector
        .split_once('/')
        .unwrap_or((DEFAULT_PROVIDER, selector));
    if provider.is_empty()
        || id.is_empty()
        || variant.is_some_and(str::is_empty)
        || trimmed.chars().any(char::is_whitespace)
    {
        return Err(unsupported());
    }
    Ok(ModelRef {
        provider: provider.to_string(),
        id: id.to_string(),
        variant: variant.map(str::to_string),
    })
}

/// The OpenCode session for this thread, stable across respawns. OpenCode
/// session ids must start with `ses`.
pub(crate) fn session_id(state: &ThreadState) -> String {
    format!("ses_{}", crate::pi::session_id(state))
}

/// Centaur's reasoning levels as the `low`/`medium`/`high` model variants the
/// sandbox config declares. Levels outside that range clamp to the nearest;
/// `none` has no variant and runs the model's default.
fn variant(requested: &str) -> Option<&'static str> {
    match requested.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" | "xhigh" | "max" | "ultra" => Some("high"),
        _ => None,
    }
}

/// Renders text from `session.text.ended`, not the streamed deltas, and holds
/// it until the step shows whether it was commentary before a tool call or the
/// final answer (downstream renderers treat unphased text as the answer). A
/// failed step renders no text at all, since OpenCode may retry it. Reasoning
/// streams as it arrives.
#[derive(Debug, Default)]
pub struct OpenCodeEventNormalizer {
    /// Set by the bridge's `bridge.turn.started`. Anything before it is left
    /// over from an earlier turn, such as one that was interrupted.
    started: bool,
    /// `provider/id` of the running step.
    model: Option<String>,
    /// Tool names by call id: only `session.tool.input.started` carries them.
    tools: HashMap<String, String>,
    /// Calls already rendered as tool items.
    called: HashSet<String>,
    /// Finished text parts of the running step, as `(item id, text)`.
    pending_text: Vec<(String, String)>,
    /// Token counts of the turn's steps so far.
    usage: NormalizedTokenUsage,
}

impl OpenCodeEventNormalizer {
    fn normalize(&mut self, event: Value) -> Vec<NormalizedEvent> {
        let kind = event["type"].as_str().unwrap_or_default();
        if kind == "bridge.turn.started" {
            self.started = true;
            return Vec::new();
        }
        if !self.started {
            return Vec::new();
        }
        let data = &event["data"];
        match kind {
            "bridge.error" => vec![NormalizedEvent::Error {
                message: event["message"]
                    .as_str()
                    .unwrap_or("OpenCode bridge failed")
                    .to_string(),
            }],
            "session.step.started" => {
                let model = &data["model"];
                if let (Some(provider), Some(id)) =
                    (model["providerID"].as_str(), model["id"].as_str())
                {
                    self.model = Some(format!("{provider}/{id}"));
                }
                Vec::new()
            }
            "session.text.ended" => {
                let text = data["text"].as_str().unwrap_or_default();
                if !text.is_empty() {
                    self.pending_text
                        .push((part_id(data, "text"), text.to_string()));
                }
                Vec::new()
            }
            "session.reasoning.delta" => vec![NormalizedEvent::ReasoningTextDelta {
                item_id: part_id(data, "reasoning"),
                delta: data["delta"].as_str().unwrap_or_default().to_string(),
            }],
            "session.reasoning.ended" => vec![NormalizedEvent::AssistantMessage {
                partial: false,
                stop_reason: None,
                content: vec![NormalizedContent::ReasoningText {
                    item_id: part_id(data, "reasoning"),
                    text: data["text"].as_str().unwrap_or_default().to_string(),
                }],
            }],
            "session.tool.input.started" => {
                if let (Some(id), Some(name)) = (data["id"].as_str(), data["name"].as_str()) {
                    self.tools.insert(id.to_string(), name.to_string());
                }
                // Text before a tool call is commentary.
                self.flush_text(Some("tool_use"))
            }
            "session.tool.called" => {
                let mut out = self.flush_text(Some("tool_use"));
                out.extend(self.tool_use(data, data["input"].clone()));
                out
            }
            "session.tool.success" => self.tool_result(data, false),
            "session.tool.failed" => self.tool_result(data, true),
            "session.step.ended" => {
                let mut out = self.token_usage(&data["tokens"]);
                let stop_reason = match data["finish"].as_str() {
                    Some("stop") => Some("end_turn"),
                    Some("tool-calls") => Some("tool_use"),
                    Some("length") => Some("max_tokens"),
                    Some("content-filter") => Some("refusal"),
                    _ => None,
                };
                let text = self.flush_text(stop_reason);
                if text.is_empty() {
                    // Still marks the step's stop, which decides whether a
                    // steer can reach the running execution.
                    out.push(NormalizedEvent::AssistantMessage {
                        partial: false,
                        stop_reason: stop_reason.map(str::to_string),
                        content: Vec::new(),
                    });
                }
                out.extend(text);
                out
            }
            "session.step.failed" => {
                self.pending_text.clear();
                self.token_usage(&data["tokens"])
            }
            "session.execution.succeeded" => {
                let mut out = self.flush_text(Some("end_turn"));
                out.push(NormalizedEvent::Result { error: None });
                out
            }
            "session.execution.failed" => {
                self.pending_text.clear();
                let error = &data["error"];
                let message = error["message"]
                    .as_str()
                    .filter(|message| !message.is_empty())
                    .or(error["type"].as_str())
                    .unwrap_or("OpenCode execution failed");
                vec![NormalizedEvent::Result {
                    error: Some(message.to_string()),
                }]
            }
            // Centaur's own interrupt never gets here: the bridge stops
            // forwarding before it asks OpenCode to stop.
            "session.execution.interrupted" => {
                let reason = data["reason"].as_str().unwrap_or("unknown");
                vec![NormalizedEvent::Result {
                    error: Some(format!("OpenCode execution interrupted ({reason})")),
                }]
            }
            "permission.asked" => {
                let action = data["action"].as_str().unwrap_or("an action");
                let resources = data["resources"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                vec![NormalizedEvent::Error {
                    message: format!(
                        "OpenCode asked for permission to `{action}` ({resources}), which this \
                         harness cannot grant; allow or deny the action in the OpenCode config"
                    ),
                }]
            }
            _ => Vec::new(),
        }
    }

    fn flush_text(&mut self, stop_reason: Option<&str>) -> Vec<NormalizedEvent> {
        if self.pending_text.is_empty() {
            return Vec::new();
        }
        let stop_reason = stop_reason.map(str::to_string);
        let mut out = Vec::new();
        let mut content = Vec::new();
        for (item_id, text) in self.pending_text.drain(..) {
            out.push(NormalizedEvent::AgentMessageStarted {
                item_id: item_id.clone(),
                stop_reason: stop_reason.clone(),
            });
            content.push(NormalizedContent::AgentText { item_id, text });
        }
        out.push(NormalizedEvent::AssistantMessage {
            partial: false,
            stop_reason,
            content,
        });
        out
    }

    fn tool_use(&mut self, data: &Value, arguments: Value) -> Vec<NormalizedEvent> {
        let Some(id) = data["id"].as_str() else {
            return Vec::new();
        };
        if !self.called.insert(id.to_string()) {
            return Vec::new();
        }
        let tool = match self.tools.get(id).map(String::as_str) {
            // Centaur renders `bash` calls as command executions; OpenCode's
            // `shell` takes the same `command` argument.
            Some("shell") => "bash",
            Some(name) => name,
            None => "tool",
        };
        vec![NormalizedEvent::AssistantMessage {
            partial: false,
            stop_reason: None,
            content: vec![NormalizedContent::ToolUse {
                raw_id: id.to_string(),
                tool: tool.to_string(),
                arguments,
            }],
        }]
    }

    fn tool_result(&mut self, data: &Value, is_error: bool) -> Vec<NormalizedEvent> {
        // A call can fail before it was ever called, on input OpenCode rejects.
        let mut out = self.tool_use(data, Value::Null);
        let mut content = data["content"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|block| match block["type"].as_str() {
                Some("text") => block["text"].as_str().map(str::to_string),
                Some("file") => Some(format!(
                    "[file: {}]",
                    block["name"]
                        .as_str()
                        .or(block["uri"].as_str())
                        .unwrap_or_default()
                )),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        if is_error && content.is_empty() {
            content = data["error"]["message"]
                .as_str()
                .unwrap_or("tool failed")
                .to_string();
        }
        out.push(NormalizedEvent::ToolResults(vec![NormalizedToolResult {
            tool_use_id: data["id"].as_str().unwrap_or_default().to_string(),
            content,
            is_error,
            // The shell tool's exit code.
            exit_code: data["metadata"]["exit"]
                .as_i64()
                .and_then(|code| i32::try_from(code).ok()),
        }]));
        out
    }

    /// Telemetry keeps the last usage it sees, so each step reports the turn's
    /// running total.
    fn token_usage(&mut self, tokens: &Value) -> Vec<NormalizedEvent> {
        if !tokens.is_object() {
            return Vec::new();
        }
        let add = |total: &mut Option<i64>, value: &Value| {
            // The API types counts as JSON numbers, which may arrive as floats.
            let count = value
                .as_i64()
                .or_else(|| value.as_f64().map(|count| count as i64));
            if let Some(count) = count {
                *total = Some(total.unwrap_or(0) + count);
            }
        };
        add(&mut self.usage.input_tokens, &tokens["input"]);
        add(&mut self.usage.output_tokens, &tokens["output"]);
        add(
            &mut self.usage.reasoning_output_tokens,
            &tokens["reasoning"],
        );
        add(
            &mut self.usage.cache_read_input_tokens,
            &tokens["cache"]["read"],
        );
        add(
            &mut self.usage.cache_creation_input_tokens,
            &tokens["cache"]["write"],
        );
        self.usage.model.clone_from(&self.model);
        vec![NormalizedEvent::TokenUsage {
            usage: self.usage.clone(),
        }]
    }
}

/// Item id of a text or reasoning part: unique per assistant message and part.
fn part_id(data: &Value, part: &str) -> String {
    format!(
        "{}-{part}-{}",
        data["assistantMessageID"].as_str().unwrap_or("opencode"),
        data["ordinal"].as_u64().unwrap_or(0)
    )
}

impl HarnessServer for OpenCodeHarness {
    type Event = Value;
    type EventNormalizer = OpenCodeEventNormalizer;

    fn kind(&self) -> HarnessKind {
        HarnessKind::OpenCode
    }

    fn cli_version(&self) -> &'static str {
        "opencode"
    }

    /// `provider/model` or a bare `local` model. Empty runs the model the
    /// OpenCode config selects.
    fn default_model(&self) -> String {
        env::var("CENTAUR_OPENCODE_MODEL").unwrap_or_default()
    }

    fn default_model_provider(&self) -> &'static str {
        "opencode"
    }

    /// The bridge, which starts `opencode serve` itself.
    fn command_for_turn(&self, state: &ThreadState) -> ProcessCommand {
        let bin = env::current_exe().unwrap_or_else(|_| "harness-server".into());
        let mut command = ProcessCommand::new(bin);
        command.args(["opencode-bridge", "--session-id"]);
        command.arg(session_id(state));
        if !state.model.is_empty() {
            command.args(["--model", &state.model]);
        }
        command
    }

    /// The bridge selects the model as it starts; the session resumes in the
    /// new process.
    fn restart_on_model_change(&self) -> bool {
        true
    }

    fn validate_model(&self, model: &str) -> std::result::Result<(), String> {
        model_ref(model).map(|_| ())
    }

    fn stdin_for_turn(&self, input: &[UserInput]) -> Result<Vec<u8>> {
        command_line(json!({"type": "prompt", "text": message_text(input)}))
    }

    /// The steer joins the running execution, which answers it before it ends.
    fn steers_mid_turn(&self) -> bool {
        true
    }

    fn stdin_for_steer(
        &self,
        _normalizer: &mut Self::EventNormalizer,
        input: &[UserInput],
    ) -> Result<Vec<u8>> {
        command_line(json!({"type": "steer", "text": message_text(input)}))
    }

    fn stdin_for_interrupt(&self) -> Option<Vec<u8>> {
        command_line(json!({"type": "interrupt"})).ok()
    }

    fn reasoning_effort(&self, requested: &str) -> Option<String> {
        if let Some(variant) = variant(requested) {
            return Some(variant.to_string());
        }
        eprintln!("ignoring unsupported OpenCode reasoning level {requested:?}");
        None
    }

    /// The variant persists in the session, so a turn without an override
    /// clears it explicitly.
    fn stdin_for_reasoning_effort(&self, effort: Option<&str>) -> Result<Vec<u8>> {
        command_line(json!({"type": "variant", "variant": effort}))
    }

    fn parse_stdout_line(&self, line: &str) -> Result<Self::Event> {
        Ok(serde_json::from_str(line)?)
    }

    fn normalize_events(
        &self,
        normalizer: &mut Self::EventNormalizer,
        event: Self::Event,
    ) -> Result<Vec<NormalizedEvent>> {
        Ok(normalizer.normalize(event))
    }
}

// --- The bridge process -----------------------------------------------------

enum BridgeInput {
    Command(Value),
    StdinClosed,
    Event(Value),
    EventsClosed(String),
}

/// Runs `harness-server opencode-bridge`: reads `prompt`, `steer`, `variant`,
/// and `interrupt` commands as JSONL on stdin, and writes the session's
/// OpenCode events as JSONL on stdout while a turn runs. Returns when stdin
/// closes; fails when the server or its event stream is lost, for the next
/// turn to start a fresh bridge.
pub fn run_opencode_bridge(session_id: String, model: Option<String>) -> Result<()> {
    let (tx, rx) = mpsc::channel();
    {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for line in io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let Ok(command) = serde_json::from_str(&line) else {
                    eprintln!("opencode bridge: ignoring invalid command");
                    continue;
                };
                if tx.send(BridgeInput::Command(command)).is_err() {
                    return;
                }
            }
            let _ = tx.send(BridgeInput::StdinClosed);
        });
    }

    let mut bridge = match Bridge::start(session_id, model.as_deref(), tx) {
        Ok(bridge) => bridge,
        Err(message) => {
            // Report the failure on the turn that needed the server.
            let message = format!("OpenCode did not start: {message}");
            for input in &rx {
                match input {
                    BridgeInput::Command(command) if command["type"] == "prompt" => {
                        write_line(&json!({"type": "bridge.turn.started"}))?;
                        write_line(&json!({"type": "bridge.error", "message": message}))?;
                        break;
                    }
                    BridgeInput::StdinClosed => break,
                    _ => {}
                }
            }
            return Err(io::Error::other(message).into());
        }
    };
    bridge
        .run(&rx)
        .map_err(|message| io::Error::other(message).into())
}

fn write_line(value: &Value) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, value)?;
    stdout.write_all(b"\n")?;
    stdout.flush()
}

struct Bridge {
    server: ServerProcess,
    api: Api,
    session_id: String,
    /// The session's model, when known; a variant change needs it.
    model: Option<ModelRef>,
    /// Whether a turn is running, and so whether events are forwarded.
    active: bool,
    /// Input read while waiting for an interrupted execution to stop.
    deferred: VecDeque<BridgeInput>,
}

impl Bridge {
    fn start(
        session_id: String,
        model: Option<&str>,
        tx: Sender<BridgeInput>,
    ) -> std::result::Result<Self, String> {
        let requested = model.map(model_ref).transpose()?;
        let port = free_port().map_err(|error| format!("finding a free port: {error}"))?;
        // Never logged; the server reads it from its environment.
        let password = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let mut server = ServerProcess::spawn(port, &password)?;
        let api = Api::new(port, password)?;
        api.wait_until_ready(&mut server)?;
        // Events are not replayed, so the stream opens before any prompt.
        api.subscribe(tx)?;

        let directory =
            env::current_dir().map_err(|error| format!("current directory: {error}"))?;
        let mut body = json!({"id": session_id, "location": {"directory": directory}});
        if let Some(model) = &requested {
            body["model"] = model.to_json();
        }
        let session = api.post("/api/session", Some(&body))?;
        // An existing session keeps the model it last ran: switch it to the
        // requested one, or clear the variant a previous process left selected.
        let current = ModelRef::from_json(&session["data"]["model"]);
        let wanted = requested.or_else(|| {
            current.clone().map(|model| ModelRef {
                variant: None,
                ..model
            })
        });
        let bridge = Self {
            server,
            api,
            session_id,
            model: wanted.clone(),
            active: false,
            deferred: VecDeque::new(),
        };
        if let Some(wanted) = wanted
            && current.as_ref() != Some(&wanted)
        {
            bridge.select_model(&wanted)?;
        }
        Ok(bridge)
    }

    fn run(&mut self, rx: &Receiver<BridgeInput>) -> std::result::Result<(), String> {
        loop {
            let input = match self.deferred.pop_front() {
                Some(input) => input,
                None => match rx.recv() {
                    Ok(input) => input,
                    Err(_) => return Ok(()),
                },
            };
            match input {
                BridgeInput::StdinClosed => return Ok(()),
                BridgeInput::Command(command) => self.command(&command, rx)?,
                BridgeInput::Event(event) => self.event(event, rx)?,
                BridgeInput::EventsClosed(reason) => {
                    let message = match self.server.exit_status() {
                        Some(status) => format!("OpenCode exited with {status}"),
                        None => format!("OpenCode event stream closed: {reason}"),
                    };
                    if self.active {
                        self.emit(&json!({"type": "bridge.error", "message": message}))?;
                    }
                    return Err(message);
                }
            }
        }
    }

    fn command(
        &mut self,
        command: &Value,
        rx: &Receiver<BridgeInput>,
    ) -> std::result::Result<(), String> {
        let text = command["text"].as_str().unwrap_or_default();
        match command["type"].as_str() {
            Some("prompt") => {
                self.active = true;
                self.emit(&json!({"type": "bridge.turn.started"}))?;
                if let Err(error) = self.prompt(text, "queue") {
                    self.active = false;
                    self.emit(&json!({"type": "bridge.error", "message": error}))?;
                }
            }
            Some("steer") => {
                if let Err(error) = self.prompt(text, "steer") {
                    eprintln!("opencode bridge: steer failed: {error}");
                }
            }
            Some("variant") => {
                let variant = command["variant"].as_str().map(str::to_string);
                if self.model.is_none() && variant.is_some() {
                    // The session runs the config's default model; selecting a
                    // variant takes naming that model.
                    self.model = self.default_model();
                }
                match self.model.clone() {
                    Some(model) if model.variant != variant => {
                        let model = ModelRef { variant, ..model };
                        match self.select_model(&model) {
                            Ok(()) => self.model = Some(model),
                            // The turn still runs, at the previous level.
                            Err(error) => eprintln!("opencode bridge: variant not set: {error}"),
                        }
                    }
                    Some(_) => {}
                    None if variant.is_some() => eprintln!(
                        "opencode bridge: no model is selected, so the variant cannot be set"
                    ),
                    None => {}
                }
            }
            Some("interrupt") => {
                self.active = false;
                self.interrupt(rx)?;
            }
            other => eprintln!("opencode bridge: ignoring unknown command {other:?}"),
        }
        Ok(())
    }

    fn event(
        &mut self,
        event: Value,
        rx: &Receiver<BridgeInput>,
    ) -> std::result::Result<(), String> {
        if !self.active {
            return Ok(());
        }
        let kind = event["type"].as_str().unwrap_or_default();
        // One server serves one conversation, so any request for permission
        // (a subagent session's included) blocks this turn. It is not granted:
        // the turn fails, and the execution is stopped so it does not linger.
        if kind == "permission.asked" {
            self.active = false;
            self.emit(&event)?;
            return self.interrupt(rx);
        }
        if event["data"]["sessionID"] != self.session_id.as_str() {
            return Ok(());
        }
        if is_execution_end(kind) {
            self.active = false;
        }
        self.emit(&event)
    }

    fn emit(&self, value: &Value) -> std::result::Result<(), String> {
        write_line(value).map_err(|error| format!("writing to harness-server: {error}"))
    }

    fn prompt(&self, text: &str, delivery: &str) -> std::result::Result<(), String> {
        let path = format!("/api/session/{}/prompt", self.session_id);
        self.api
            .post(&path, Some(&json!({"text": text, "delivery": delivery})))
            .map(|_| ())
    }

    fn default_model(&self) -> Option<ModelRef> {
        match self
            .api
            .request(reqwest::Method::GET, "/api/model/default", None)
        {
            Ok(model) => ModelRef::from_json(&model["data"]),
            Err(error) => {
                eprintln!("opencode bridge: {error}");
                None
            }
        }
    }

    fn select_model(&self, model: &ModelRef) -> std::result::Result<(), String> {
        let path = format!("/api/session/{}/model", self.session_id);
        self.api
            .post(&path, Some(&json!({"model": model.to_json()})))
            .map(|_| ())
    }

    /// Stops the running execution and waits for it to say so, so that its
    /// last events cannot be taken for the next turn's.
    fn interrupt(&mut self, rx: &Receiver<BridgeInput>) -> std::result::Result<(), String> {
        let path = format!("/api/session/{}/interrupt", self.session_id);
        let response = self
            .api
            .post(&path, None)
            .map_err(|error| format!("OpenCode interrupt failed: {error}"))?;
        if response["interrupted"] != true {
            return Ok(());
        }
        let deadline = Instant::now() + INTERRUPT_SETTLE_TIMEOUT;
        loop {
            let wait = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(wait) {
                Ok(BridgeInput::Event(event)) => {
                    if event["data"]["sessionID"] == self.session_id.as_str()
                        && is_execution_end(event["type"].as_str().unwrap_or_default())
                    {
                        return Ok(());
                    }
                }
                Ok(input) => self.deferred.push_back(input),
                Err(RecvTimeoutError::Timeout) => {
                    return Err("OpenCode did not stop after an interrupt".to_string());
                }
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    }
}

fn is_execution_end(kind: &str) -> bool {
    matches!(
        kind,
        "session.execution.succeeded"
            | "session.execution.failed"
            | "session.execution.interrupted"
    )
}

fn free_port() -> io::Result<u16> {
    Ok(TcpListener::bind((HOSTNAME, 0))?.local_addr()?.port())
}

/// The `opencode serve` child, stopped when the bridge goes away.
struct ServerProcess {
    child: Child,
}

impl ServerProcess {
    fn spawn(port: u16, password: &str) -> std::result::Result<Self, String> {
        let bin = env::var("CENTAUR_OPENCODE_BIN").unwrap_or_else(|_| "opencode".to_string());
        let mut command = ProcessCommand::new(&bin);
        command
            .args(["serve", "--hostname", HOSTNAME, "--port"])
            .arg(port.to_string())
            // The rest of the environment passes through: OPENCODE_CONFIG, the
            // provider keys, and the proxy and CA variables.
            .env("OPENCODE_PASSWORD", password)
            .env_remove("OPENCODE_SERVER_PASSWORD")
            .env("OPENCODE_DISABLE_AUTOUPDATE", "1")
            .env("OPENCODE_DISABLE_MODELS_FETCH", "1")
            .env("OPENCODE_DISABLE_CLAUDE_CODE", "1")
            .stdin(Stdio::null())
            // The bridge's stdout carries the protocol.
            .stdout(io::stderr())
            .stderr(Stdio::inherit());
        // The bridge can be killed outright, with no chance to stop the server.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt as _;
            // SAFETY: prctl is async-signal-safe and touches no memory we own.
            unsafe {
                command.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        let child = command
            .spawn()
            .map_err(|error| format!("failed to spawn `{bin} serve`: {error}"))?;
        Ok(Self { child })
    }

    fn exit_status(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }
}

impl Drop for ServerProcess {
    /// SIGTERM first, so OpenCode can finish writing its session state.
    fn drop(&mut self) {
        if let Ok(pid) = libc::pid_t::try_from(self.child.id()) {
            // SAFETY: kill takes no pointers; the child has not been reaped.
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
        }
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_)) | Err(_)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Api {
    client: reqwest::blocking::Client,
    /// Without a request timeout: the event stream stays open.
    events: reqwest::blocking::Client,
    base: String,
    password: String,
}

impl Api {
    fn new(port: u16, password: String) -> std::result::Result<Self, String> {
        // Loopback only: never through the sandbox's egress proxy.
        let builder = || reqwest::blocking::Client::builder().no_proxy();
        let build = |builder: reqwest::blocking::ClientBuilder| {
            builder
                .build()
                .map_err(|error| format!("building HTTP client: {error}"))
        };
        Ok(Self {
            client: build(builder().timeout(REQUEST_TIMEOUT))?,
            events: build(builder().timeout(None))?,
            base: format!("http://{HOSTNAME}:{port}"),
            password,
        })
    }

    fn wait_until_ready(&self, server: &mut ServerProcess) -> std::result::Result<(), String> {
        let deadline = Instant::now() + START_TIMEOUT;
        loop {
            let response = self
                .client
                .get(format!("{}/api/info", self.base))
                .basic_auth(USERNAME, Some(&self.password))
                .timeout(Duration::from_secs(2))
                .send();
            let last = match response {
                Ok(response) if response.status().is_success() => return Ok(()),
                Ok(response) => format!("HTTP {}", response.status()),
                Err(error) => error.without_url().to_string(),
            };
            if let Some(status) = server.exit_status() {
                return Err(format!("`opencode serve` exited with {status}"));
            }
            if Instant::now() >= deadline {
                return Err(format!("`opencode serve` was not ready in time: {last}"));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Opens `GET /api/event` and forwards each event from a reader thread.
    fn subscribe(&self, tx: Sender<BridgeInput>) -> std::result::Result<(), String> {
        let response = self
            .events
            .get(format!("{}/api/event", self.base))
            .basic_auth(USERNAME, Some(&self.password))
            .header("Accept", "text/event-stream")
            .send()
            .map_err(|error| format!("GET /api/event: {}", error.without_url()))?;
        if !response.status().is_success() {
            return Err(format!("GET /api/event: HTTP {}", response.status()));
        }
        std::thread::spawn(move || {
            let reason = match read_events(BufReader::new(response), &tx) {
                Ok(()) => "end of stream".to_string(),
                Err(error) => error.to_string(),
            };
            let _ = tx.send(BridgeInput::EventsClosed(reason));
        });
        Ok(())
    }

    fn post(&self, path: &str, body: Option<&Value>) -> std::result::Result<Value, String> {
        self.request(reqwest::Method::POST, path, body)
    }

    fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> std::result::Result<Value, String> {
        let mut request = self
            .client
            .request(method.clone(), format!("{}{path}", self.base))
            .basic_auth(USERNAME, Some(&self.password));
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request
            .send()
            .map_err(|error| format!("{method} {path}: {}", error.without_url()))?;
        let status = response.status();
        let text = response.text().unwrap_or_default();
        let body: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if !status.is_success() {
            // API errors are `{_tag, message}`.
            let detail = body["message"].as_str().unwrap_or(text.trim());
            return Err(format!("{method} {path}: HTTP {status}: {detail}"));
        }
        Ok(body)
    }
}

/// Reads server-sent events: each is the JSON in its `data:` lines. Comment
/// lines (the server's heartbeat) and other fields are skipped.
fn read_events(reader: impl BufRead, tx: &Sender<BridgeInput>) -> io::Result<()> {
    let mut data = String::new();
    for line in reader.lines() {
        let line = line?;
        if let Some(value) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
        } else if line.is_empty() && !data.is_empty() {
            match serde_json::from_str(&data) {
                Ok(event) => {
                    if tx.send(BridgeInput::Event(event)).is_err() {
                        return Ok(());
                    }
                }
                Err(error) => eprintln!("opencode bridge: ignoring invalid event: {error}"),
            }
            data.clear();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use serde_json::{Value, json};

    use super::{BridgeInput, ModelRef, OpenCodeEventNormalizer, model_ref, read_events, variant};
    use crate::{NormalizedContent, NormalizedEvent};

    fn event(kind: &str, data: Value) -> Value {
        let mut data = data;
        data["sessionID"] = json!("ses_test");
        json!({"id": "evt_1", "type": kind, "data": data})
    }

    fn started() -> OpenCodeEventNormalizer {
        let mut normalizer = OpenCodeEventNormalizer::default();
        normalizer.normalize(json!({"type": "bridge.turn.started"}));
        normalizer
    }

    #[test]
    fn any_model_is_accepted_and_bare_names_are_local() {
        let model = |provider: &str, id: &str, variant: Option<&str>| ModelRef {
            provider: provider.to_string(),
            id: id.to_string(),
            variant: variant.map(str::to_string),
        };
        assert_eq!(
            model_ref("qwen4:35b-a3b-nvfp4"),
            Ok(model("local", "qwen4:35b-a3b-nvfp4", None))
        );
        assert_eq!(
            model_ref("local/qwen4:35b-a3b-nvfp4#high"),
            Ok(model("local", "qwen4:35b-a3b-nvfp4", Some("high")))
        );
        assert_eq!(
            model_ref("openrouter/openai/gpt-5.5"),
            Ok(model("openrouter", "openai/gpt-5.5", None))
        );
        for invalid in ["", "  ", "/model", "provider/", "model#", "two words"] {
            let error = model_ref(invalid).unwrap_err();
            assert!(error.starts_with("unsupported model"), "{error}");
        }
    }

    #[test]
    fn reasoning_levels_clamp_to_the_declared_variants() {
        assert_eq!(variant("LOW"), Some("low"));
        assert_eq!(variant("minimal"), Some("low"));
        assert_eq!(variant("medium"), Some("medium"));
        assert_eq!(variant("max"), Some("high"));
        assert_eq!(variant("none"), None);
    }

    #[test]
    fn text_is_phased_by_what_follows_it() {
        let mut normalizer = started();
        let part = json!({"assistantMessageID": "msg_1", "ordinal": 0, "text": "Checking."});
        assert!(
            normalizer
                .normalize(event("session.text.delta", json!({"delta": "Che"})))
                .is_empty()
        );
        assert!(
            normalizer
                .normalize(event("session.text.ended", part))
                .is_empty()
        );
        let commentary = normalizer.normalize(event(
            "session.tool.input.started",
            json!({"id": "call_1", "name": "shell"}),
        ));
        assert!(matches!(
            commentary.as_slice(),
            [
                NormalizedEvent::AgentMessageStarted { item_id, stop_reason: Some(started) },
                NormalizedEvent::AssistantMessage { stop_reason: Some(stop), content, .. },
            ] if item_id == "msg_1-text-0" && started == "tool_use" && stop == "tool_use"
                && matches!(content.as_slice(), [NormalizedContent::AgentText { text, .. }] if text == "Checking.")
        ));

        // OpenCode's `shell` renders as Centaur's `bash` command execution.
        let called = normalizer.normalize(event(
            "session.tool.called",
            json!({"id": "call_1", "input": {"command": "false"}}),
        ));
        assert!(matches!(
            called.as_slice(),
            [NormalizedEvent::AssistantMessage { content, .. }]
                if matches!(content.as_slice(), [NormalizedContent::ToolUse { raw_id, tool, arguments }]
                    if raw_id == "call_1" && tool == "bash" && arguments["command"] == "false")
        ));
        let result = normalizer.normalize(event(
            "session.tool.success",
            json!({
                "id": "call_1",
                "content": [{"type": "text", "text": "(no output)"}, {"type": "text", "text": "Exit code: 1"}],
                "metadata": {"status": "completed", "exit": 1},
            }),
        ));
        assert!(matches!(
            result.as_slice(),
            [NormalizedEvent::ToolResults(results)]
                if results[0].tool_use_id == "call_1"
                    && results[0].content == "(no output)\nExit code: 1"
                    && !results[0].is_error
                    && results[0].exit_code == Some(1)
        ));

        let answer = json!({"assistantMessageID": "msg_2", "ordinal": 0, "text": "Done."});
        normalizer.normalize(event("session.text.ended", answer));
        let ended = normalizer.normalize(event(
            "session.step.ended",
            json!({"finish": "stop", "cost": 0, "tokens": {"input": 1, "output": 2, "reasoning": 0, "cache": {"read": 0, "write": 0}}}),
        ));
        assert!(matches!(
            ended.as_slice(),
            [
                NormalizedEvent::TokenUsage { .. },
                NormalizedEvent::AgentMessageStarted { stop_reason: Some(started), .. },
                NormalizedEvent::AssistantMessage { stop_reason: Some(stop), .. },
            ] if started == "end_turn" && stop == "end_turn"
        ));
        assert!(ended[2].is_terminal_assistant_stop());
        assert!(matches!(
            normalizer
                .normalize(event("session.execution.succeeded", json!({})))
                .as_slice(),
            [NormalizedEvent::Result { error: None }]
        ));
    }

    #[test]
    fn usage_accumulates_over_the_steps_of_a_turn() {
        let mut normalizer = started();
        normalizer.normalize(event(
            "session.step.started",
            json!({"model": {"providerID": "local", "id": "qwen"}}),
        ));
        let step = || {
            event(
                "session.step.ended",
                json!({"finish": "tool-calls", "tokens": {
                    "input": 10, "output": 5.0, "reasoning": 2, "cache": {"read": 3, "write": 1},
                }}),
            )
        };
        normalizer.normalize(step());
        let second = normalizer.normalize(step());
        let usage = second[0].token_usage().unwrap();
        assert_eq!(usage.model.as_deref(), Some("local/qwen"));
        assert_eq!(usage.input_tokens, Some(20));
        assert_eq!(usage.output_tokens, Some(10));
        assert_eq!(usage.reasoning_output_tokens, Some(4));
        assert_eq!(usage.cache_read_input_tokens, Some(6));
        assert_eq!(usage.cache_creation_input_tokens, Some(2));
    }

    #[test]
    fn a_failed_step_renders_no_text_and_only_the_execution_fails_the_turn() {
        let mut normalizer = started();
        let part = json!({"assistantMessageID": "msg_1", "ordinal": 0, "text": "partial"});
        normalizer.normalize(event("session.text.ended", part));
        let failed = normalizer.normalize(event(
            "session.step.failed",
            json!({"error": {"type": "provider", "message": "529 overloaded"}}),
        ));
        assert!(failed.is_empty(), "{failed:?}");
        assert!(matches!(
            normalizer
                .normalize(event(
                    "session.execution.failed",
                    json!({"error": {"type": "provider", "message": "529 overloaded"}}),
                ))
                .as_slice(),
            [NormalizedEvent::Result { error: Some(error) }] if error == "529 overloaded"
        ));
    }

    #[test]
    fn a_tool_that_fails_before_it_is_called_still_renders() {
        let mut normalizer = started();
        normalizer.normalize(event(
            "session.tool.input.started",
            json!({"id": "call_1", "name": "read"}),
        ));
        let failed = normalizer.normalize(event(
            "session.tool.failed",
            json!({"id": "call_1", "error": {"type": "tool", "message": "invalid input"}}),
        ));
        assert!(matches!(
            failed.as_slice(),
            [
                NormalizedEvent::AssistantMessage { content, .. },
                NormalizedEvent::ToolResults(results),
            ] if matches!(content.as_slice(), [NormalizedContent::ToolUse { tool, .. }] if tool == "read")
                && results[0].is_error && results[0].content == "invalid input"
        ));
    }

    #[test]
    fn permission_requests_and_stray_interrupts_fail_the_turn() {
        let mut normalizer = started();
        let asked = normalizer.normalize(event(
            "permission.asked",
            json!({"id": "per_1", "action": "webfetch", "resources": ["https://example.com"]}),
        ));
        assert!(matches!(
            asked.as_slice(),
            [NormalizedEvent::Error { message }]
                if message.contains("permission to `webfetch` (https://example.com)")
        ));
        assert!(matches!(
            normalizer
                .normalize(event("session.execution.interrupted", json!({"reason": "inactivity"})))
                .as_slice(),
            [NormalizedEvent::Result { error: Some(error) }] if error.contains("inactivity")
        ));
    }

    #[test]
    fn events_before_the_turn_starts_are_dropped() {
        let mut normalizer = OpenCodeEventNormalizer::default();
        assert!(
            normalizer
                .normalize(event("session.execution.succeeded", json!({})))
                .is_empty()
        );
        normalizer.normalize(json!({"type": "bridge.turn.started"}));
        assert_eq!(
            normalizer
                .normalize(event("session.execution.succeeded", json!({})))
                .len(),
            1
        );
    }

    #[test]
    fn server_sent_events_parse_data_lines_and_skip_heartbeats() {
        let stream = ": heartbeat\n\ndata: {\"type\":\"server.connected\"}\n\nevent: x\ndata: {\"type\":\n\
                      data: \"session.idle\"}\n\ndata: not json\n\n";
        let (tx, rx) = mpsc::channel();
        read_events(stream.as_bytes(), &tx).unwrap();
        drop(tx);
        let kinds: Vec<Value> = rx
            .iter()
            .map(|input| match input {
                BridgeInput::Event(event) => event["type"].clone(),
                _ => panic!("unexpected input"),
            })
            .collect();
        assert_eq!(kinds, [json!("server.connected"), json!("session.idle")]);
    }
}
