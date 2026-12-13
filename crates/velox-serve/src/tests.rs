use super::*;

/// Emits "hi" then one tool call, with fixed accounting.
struct Scripted;

impl ChatEngine for Scripted {
    fn architecture(&self) -> &str {
        "Scripted"
    }

    fn generate(&self, _: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        emit(Delta::Content("hi".into()));
        emit(Delta::ToolCall(
            json!({"index": 0, "id": "c1", "type": "function", "function": {"name": "click", "arguments": "{}"}}),
        ));
        Ok(Outcome {
            finish_reason: "tool_calls".into(),
            prompt_tokens: 100,
            cached_tokens: 60,
            completion_tokens: 11,
            queue_ms: 300.0,
            prompt_ms: 20.0,
            predicted_ms: 50.0,
            first_token: None,
            slot: None,
        })
    }
}

/// Emits a thinking answer: its reasoning, then the content and a call.
struct Thinking;

impl ChatEngine for Thinking {
    fn architecture(&self) -> &str {
        "Thinking"
    }

    fn generate(&self, _: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        emit(Delta::Reasoning("The menu is open.".into()));
        emit(Delta::Content("hi".into()));
        emit(Delta::ToolCall(
            json!({"index": 0, "id": "c1", "type": "function", "function": {"name": "click", "arguments": "{}"}}),
        ));
        Ok(Outcome {
            finish_reason: "tool_calls".into(),
            prompt_tokens: 100,
            cached_tokens: 0,
            completion_tokens: 20,
            queue_ms: 0.0,
            prompt_ms: 1.0,
            predicted_ms: 1.0,
            first_token: None,
            slot: None,
        })
    }
}

#[test]
fn reasoning_comes_back_as_reasoning_content() {
    let port = start(Box::new(Thinking));
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
    let (status, body) = http(port, "POST", "/v1/chat/completions", chat);
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "The menu is open.");
    assert_eq!(m["content"], "hi");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "click");

    let streamed = r#"{"model":"m","messages":[{"role":"user","content":"x"}],"stream":true}"#;
    let (_, body) = http(port, "POST", "/v1/chat/completions", streamed);
    let deltas: Vec<Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str::<Value>(d).unwrap()["choices"][0]["delta"].clone())
        .collect();
    let first = |key: &str| deltas.iter().position(|d| d.get(key).is_some());
    assert_eq!(
        deltas[first("reasoning_content").unwrap()]["reasoning_content"],
        "The menu is open."
    );
    assert!(first("reasoning_content") < first("tool_calls"));
}

/// A reply with no reasoning carries no `reasoning_content` field at all.
#[test]
fn an_answer_without_reasoning_has_no_reasoning_field() {
    let port = start(Box::new(Scripted));
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
    let (_, body) = http(port, "POST", "/v1/chat/completions", chat);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
}

fn start(engine: Box<dyn ChatEngine>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(
        Config {
            model_id: "m".into(),
            max_concurrency: 3,
            info: vec![("variant".into(), "generic".into())],
        },
        engine,
    );
    std::thread::spawn(move || server.serve(listener));
    port
}

fn http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status = out[9..12].parse().unwrap();
    (status, out.split_once("\r\n\r\n").unwrap().1.to_string())
}

/// An engine whose device context has failed: every generation errors like a sticky CUDA error.
struct Lost;

impl ChatEngine for Lost {
    fn architecture(&self) -> &str {
        "Lost"
    }

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        Err(ApiError {
            status: 500,
            kind: "server_error",
            code: "engine_error",
            message: "backend error: x: CUDA error 999: unknown error".into(),
        })
    }

    fn lost(&self) -> Option<String> {
        Some("x: CUDA error 999: unknown error".into())
    }
}

#[test]
fn health_reports_a_lost_device() {
    let port = start(Box::new(Lost));
    let (s, body) = http(port, "GET", "/health", "");
    assert_eq!(s, 503);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "device_lost");
    assert!(v["reason"].as_str().unwrap().contains("999"), "{body}");
    // The failing request still gets its 500 before the process would exit.
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
    assert_eq!(http(port, "POST", "/v1/chat/completions", chat).0, 500);
}

#[test]
fn models_health_metrics() {
    let port = start(Box::new(Scripted));
    assert_eq!(http(port, "GET", "/health", "").0, 200);
    let (s, body) = http(port, "GET", "/v1/models", "");
    assert_eq!(s, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["data"][0]["id"],
        "m"
    );
    let (_, metrics) = http(port, "GET", "/metrics", "");
    assert!(
        metrics.lines().any(|l| l == "velox_max_concurrency 3"),
        "{metrics}"
    );
    assert!(metrics.contains("variant=\"generic\""));
    assert!(metrics.lines().any(|l| l == "velox_prompt_tokens_total 0"));
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
    for _ in 0..2 {
        assert_eq!(http(port, "POST", "/v1/chat/completions", chat).0, 200);
    }
    let (_, metrics) = http(port, "GET", "/metrics", "");
    assert!(
        metrics
            .lines()
            .any(|l| l == "velox_prompt_tokens_total 200"),
        "{metrics}"
    );
    assert!(
        metrics
            .lines()
            .any(|l| l == "velox_prompt_tokens_cached_total 120"),
        "{metrics}"
    );
    // The engine's 300 ms queue wait lands between the 0.25 and 0.5 bounds.
    for line in [
        "velox_request_queue_seconds_bucket{le=\"0.25\"} 0",
        "velox_request_queue_seconds_bucket{le=\"0.5\"} 2",
        "velox_request_queue_seconds_count 2",
        "velox_time_to_first_token_seconds_bucket{le=\"+Inf\"} 2",
        "velox_request_duration_seconds_count 2",
    ] {
        assert!(metrics.lines().any(|l| l == line), "{line}\n{metrics}");
    }
    // Without scoring, the daemon's System One probe must read "unsupported".
    assert_eq!(http(port, "POST", "/v1/systemone", "{}").0, 404);
}

/// Scores the first candidate at -0.1 and the others at -3, after the prompt or after each
/// branch.
struct Scoring;

impl ChatEngine for Scoring {
    fn architecture(&self) -> &str {
        "Scoring"
    }

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented("scoring only"))
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        Ok(queries
            .iter()
            .map(|q| {
                let row = (0..q.candidates.len()).map(|i| if i == 0 { -0.1 } else { -3.0 });
                ScoreOutcome {
                    logprobs: (0..q.branches.len().max(1))
                        .flat_map(|_| row.clone())
                        .collect(),
                    prompt_tokens: 50,
                    cached_tokens: 40,
                    queue_ms: 0.0,
                    layers: 0,
                }
            })
            .collect())
    }
}

#[test]
fn systemone_answers_every_question() {
    let port = start(Box::new(Scoring));
    // The daemon's probe: an empty body is a 400 from a server that has the endpoint.
    let (s, body) = http(port, "POST", "/v1/systemone", "{}");
    assert_eq!(s, 400);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"],
        "missing required field: state"
    );
    let req = json!({
        "model": "m",
        "state": "s",
        "questions": {
            "pick": {"type": "choice", "instructions": "?", "criteria": {"a": null, "b": null}},
            "similar": {"type": "rank", "instructions": "?", "criteria": {"x": "1", "y": "2"}},
        },
    });
    let (s, body) = http(port, "POST", "/v1/systemone", &req.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["model"], "m");
    assert_eq!(v["answers"]["pick"]["choice"], "a");
    assert_eq!(v["answers"]["similar"]["type"], "rank");
    assert_eq!(
        v["usage"],
        json!({"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 3})
    );
    // llama.cpp's form leaves the model out: the loaded one answers.
    let mut no_model = req.clone();
    no_model.as_object_mut().unwrap().remove("model");
    let (s, body) = http(port, "POST", "/v1/systemone", &no_model.to_string());
    assert_eq!(s, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["model"], "m");
    let mut wrong = req.clone();
    wrong["model"] = "other".into();
    assert_eq!(
        http(port, "POST", "/v1/systemone", &wrong.to_string()).0,
        404
    );
    assert_eq!(http(port, "GET", "/v1/systemone", "").0, 405);
    let (_, metrics) = http(port, "GET", "/metrics", "");
    assert!(
        metrics
            .lines()
            .any(|l| l == "velox_prompt_tokens_total 200"),
        "{metrics}"
    );
}

#[test]
fn histogram_buckets_are_inclusive() {
    let mut h = Histogram::default();
    for s in [0.25, 0.2501, 2000.0, f64::NAN, -1.0] {
        h.observe(s);
    }
    let mut out = String::new();
    h.render(&mut out, "x", "help");
    for line in [
        "x_bucket{le=\"0.1\"} 0",
        "x_bucket{le=\"0.25\"} 1",
        "x_bucket{le=\"0.5\"} 2",
        "x_bucket{le=\"1\"} 2",
        "x_bucket{le=\"1280\"} 2",
        "x_bucket{le=\"+Inf\"} 3",
        "x_count 3",
    ] {
        assert!(out.lines().any(|l| l == line), "{line}\n{out}");
    }
}

#[test]
fn non_streaming_completion() {
    let port = start(Box::new(Scripted));
    let (s, body) = http(
        port,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#,
    );
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "hi");
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "click"
    );
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 60);
    assert_eq!(v["timings"]["prompt_n"], 40);
    assert_eq!(v["timings"]["predicted_per_second"], 200.0);
}

#[test]
fn streaming_completion_is_chunked_sse() {
    let port = start(Box::new(Scripted));
    let (s, body) = http(
        port,
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"x"}],"stream":true,"stream_options":{"include_usage":true}}"#,
    );
    assert_eq!(s, 200);
    let events: Vec<Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert_eq!(events[1]["choices"][0]["delta"]["content"], "hi");
    assert_eq!(
        events[2]["choices"][0]["delta"]["tool_calls"][0]["id"],
        "c1"
    );
    assert_eq!(events[3]["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(events[3]["timings"]["prompt_ms"], 20.0);
    assert_eq!(events[4]["usage"]["completion_tokens"], 11);
    assert!(body.contains("data: [DONE]"));
}

#[test]
fn errors_follow_openai_shape() {
    let port = start(Box::new(UnimplementedEngine {
        architecture: "Qwen3_5ForCausalLM".into(),
    }));
    let (s, body) = http(
        port,
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"x"}]}"#,
    );
    assert_eq!(s, 501);
    assert!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Qwen3_5ForCausalLM")
    );
    assert_eq!(
        http(port, "POST", "/v1/chat/completions", "not json").0,
        400
    );
    assert_eq!(
        http(port, "POST", "/v1/chat/completions", r#"{"messages":[]}"#).0,
        400
    );
    assert_eq!(
        http(
            port,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"other","messages":[{"role":"user","content":"x"}]}"#
        )
        .0,
        404
    );
    let (_, metrics) = http(port, "GET", "/metrics", "");
    assert!(
        metrics.contains("velox_request_errors_total 4"),
        "{metrics}"
    );
}

/// An engine with reserved slots: lane 2 for token "a" (renewed when it asks again), 409 for
/// "full", and "a" is the only active token; chat requests report the lane they held.
struct Slotted;

impl ChatEngine for Slotted {
    fn architecture(&self) -> &str {
        "Slotted"
    }

    fn generate(&self, req: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        let held = req.get("slot_token").and_then(Value::as_str) == Some("a");
        Ok(Outcome {
            finish_reason: "stop".into(),
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: 1,
            queue_ms: 0.0,
            prompt_ms: 1.0,
            predicted_ms: 1.0,
            first_token: None,
            slot: held.then_some(2),
        })
    }

    fn slot_reserve(&self, token: &str, d: Duration, w: Duration) -> Result<SlotGrant, SlotError> {
        if w.is_zero() {
            // A request whose token holds nothing reserves again without waiting (here: full).
            return Err(SlotError::NoSlot("held".into()));
        }
        assert_eq!(w, Duration::from_secs(30), "default wait");
        match token {
            "full" => Err(SlotError::NoSlot("held".into())),
            _ => Ok(SlotGrant {
                token: token.into(),
                lane: 2,
                expires_at_ms: 1_000 + d.as_millis() as u64,
                idle_timeout_s: d.as_secs_f64(),
                renewed: token == "a",
                waited_ms: 0,
            }),
        }
    }

    fn slot_release(&self, token: &str) -> Result<bool, SlotError> {
        Ok(token == "a")
    }

    fn slot_status(&self) -> Option<SlotStatus> {
        Some(SlotStatus {
            lanes: 4,
            max_holds: 2,
            holds: vec![SlotHold {
                token: "a".into(),
                lane: 2,
                expires_at_ms: 5_000,
                busy: false,
            }],
        })
    }

    fn slot_active(&self, token: &str) -> bool {
        token == "a"
    }

    fn load(&self) -> Option<EngineLoad> {
        Some(EngineLoad {
            slot_holds: 1,
            queue_depth: 3,
            lanes_busy: 2,
        })
    }
}

#[test]
fn slot_endpoints_follow_the_contract() {
    let port = start(Box::new(Slotted));
    let (status, body) = http(
        port,
        "POST",
        "/v1/slots/reserve",
        r#"{"token":"a"}"#,
    );
    assert_eq!(status, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v,
        json!({"token": "a", "lane": 2, "expires_at_ms": 61_000, "idle_timeout_s": 60.0, "renewed": true, "waited_ms": 0})
    );
    // An older client's duration_s is ignored: the idle timeout is the server's.
    let (status, body) = http(port, "POST", "/v1/slots/reserve", r#"{"token":"a","duration_s":5}"#);
    assert_eq!(status, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["idle_timeout_s"], 60.0);
    // A generated token when none is given.
    let (status, body) = http(port, "POST", "/v1/slots/reserve", "{}");
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["token"].as_str().unwrap().starts_with("slot_"));
    let (status, body) = http(
        port,
        "POST",
        "/v1/slots/reserve",
        r#"{"token":"full"}"#,
    );
    assert_eq!(status, 409);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "no_slot"
    );
    for bad in [
        r#"{"token":"a b"}"#,
        r#"{"wait_timeout_s":121}"#,
        "nope",
    ] {
        assert_eq!(http(port, "POST", "/v1/slots/reserve", bad).0, 400, "{bad}");
    }
    assert_eq!(
        http(port, "POST", "/v1/slots/release", r#"{"token":"a"}"#).0,
        200
    );
    let (status, body) = http(port, "POST", "/v1/slots/release", r#"{"token":"b"}"#);
    assert_eq!(status, 404);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "unknown_token"
    );
    let (status, body) = http(port, "GET", "/v1/slots", "");
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({"lanes": 4, "max_holds": 2, "holds": [{"token": "a", "lane": 2, "expires_at_ms": 5000, "busy": false}]})
    );
    let (_, metrics) = http(port, "GET", "/metrics", "");
    assert!(metrics.contains("velox_slot_holds 1"));
    assert!(metrics.contains("velox_queue_depth 3"));
    assert!(metrics.contains("velox_lanes_busy 2"));
}

#[test]
fn chat_timings_report_the_slot() {
    let port = start(Box::new(Slotted));
    let held = r#"{"model":"m","messages":[{"role":"user","content":"x"}],"slot_token":"a"}"#;
    let (_, body) = http(port, "POST", "/v1/chat/completions", held);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["timings"]["slot"], json!({"held": true, "lane": 2}));
    // An unknown token is not an error: not reserved again (all held), it runs unreserved.
    let other = r#"{"model":"m","messages":[{"role":"user","content":"x"}],"slot_token":"zz","stream":true}"#;
    let (status, body) = http(port, "POST", "/v1/chat/completions", other);
    assert_eq!(status, 200);
    let last = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str::<Value>(d).unwrap())
        .find(|c| c.get("timings").is_some())
        .unwrap();
    assert_eq!(
        last["timings"]["slot"],
        json!({"held": false, "lane": null})
    );
}

#[test]
fn engines_without_slots_answer_501() {
    let port = start(Box::new(Scripted));
    assert_eq!(http(port, "GET", "/v1/slots", "").0, 501);
    let (status, body) = http(port, "POST", "/v1/slots/reserve", "{}");
    assert_eq!(status, 501);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "slots_unsupported"
    );
}

/// [`Scoring`] plus a toy embedding model: a text is the unit vector of the first of "pump",
/// "valve", "boiler" it contains (else a fourth axis), 1 token per character plus the end token.
struct Embedding;

fn toy_embedding(text: &str) -> Vec<f32> {
    let axis = if text.contains("pump") {
        0
    } else if text.contains("valve") {
        1
    } else if text.contains("boiler") {
        3
    } else {
        2
    };
    (0..4).map(|i| if i == axis { 1.0 } else { 0.0 }).collect()
}

impl ChatEngine for Embedding {
    fn architecture(&self) -> &str {
        "Embedding"
    }

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented("scoring only"))
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        Scoring.score(queries)
    }

    fn embedder(&self) -> Option<&str> {
        Some("toy-embed")
    }

    fn embed_max_tokens(&self) -> usize {
        64
    }

    fn embed(&self, inputs: &[EmbedInput<'_>], max_tokens: usize, truncate: bool) -> Result<EmbedOutcome, ApiError> {
        let mut out = EmbedOutcome::default();
        for input in inputs {
            let (v, n) = match input {
                EmbedInput::Text(t) => (toy_embedding(t), t.chars().count() + 1),
                EmbedInput::Tokens(t) => (toy_embedding(""), t.len() + 1),
            };
            if n > max_tokens && !truncate {
                return Err(ApiError::invalid("too long"));
            }
            out.embeddings.push(v);
            out.tokens.push(n.min(max_tokens));
            out.truncated.push(n > max_tokens);
        }
        Ok(out)
    }
}

#[test]
fn rank_prefilter_grades_the_nearest_candidates() {
    let port = start(Box::new(Embedding));
    let rank = |pre: Value| {
        json!({"state": "the pump leaks", "questions": {"similar": {"type": "rank", "instructions": "?",
            "criteria": {"a": "valve stuck", "b": "pump seal leaking", "c": "door squeaks", "d": "pump noisy"},
            "prefilter": pre}}})
    };
    let (s, body) = http(port, "POST", "/v1/systemone", &rank(json!({"top_k": 2})).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let a = &v["answers"]["similar"];
    // Only the two pump orders were graded: two branches scored.
    assert_eq!(v["usage"]["output_tokens"], 2, "{body}");
    assert_eq!(a["prefilter"]["judged"], 2, "{body}");
    assert_eq!(a["prefilter"]["candidates"], 4);
    let sim = a["similarities"].as_object().unwrap();
    let keys: Vec<&str> = sim.keys().map(String::as_str).collect();
    // Graded first, then the skipped ones as null.
    assert_eq!(keys.len(), 4);
    assert!(sim["b"].is_number() && sim["d"].is_number(), "{body}");
    assert!(sim["a"].is_null() && sim["c"].is_null(), "{body}");
    assert!(keys[..2].contains(&"b") && keys[..2].contains(&"d"));
    assert!(a["ranking"].as_array().unwrap().iter().all(|r| r["key"] == "b" || r["key"] == "d"));
    assert_eq!(a["coarse"]["b"], json!({"score": 1.0, "rank": 0}));
    assert_eq!(a["coarse"]["d"]["rank"], 1);
    assert_eq!(a["coarse"]["a"]["score"], 0.0);
    // A floor both pump orders reach.
    let (s, body) = http(port, "POST", "/v1/systemone", &rank(json!({"top_k": 3, "min_score": 1.0})).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["usage"]["output_tokens"], 2, "{body}");
    let (s, body) = http(port, "POST", "/v1/systemone", &rank(json!({"top_k": 2, "min_score": 1.5})).to_string());
    assert_eq!(s, 400, "{body}");
    // A floor no candidate reaches: nothing is scored, every candidate is skipped.
    let mut none = rank(json!({"top_k": 2, "min_score": 0.99}));
    none["state"] = "the boiler".into();
    let (s, body) = http(port, "POST", "/v1/systemone", &none.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let a = &v["answers"]["similar"];
    assert_eq!(v["usage"]["output_tokens"], 0, "{body}");
    assert_eq!(a["prefilter"]["judged"], 0);
    assert!(a["similarities"].as_object().unwrap().values().all(Value::is_null), "{body}");
    assert_eq!(a["ranking"], json!([]));
    // Without an embedding model: every candidate graded, the answer says so.
    let plain = start(Box::new(Scoring));
    let (s, body) = http(plain, "POST", "/v1/systemone", &rank(json!({"top_k": 2})).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["answers"]["similar"]["prefilter"], "unavailable");
    assert_eq!(v["usage"]["output_tokens"], 4);
    assert!(v["answers"]["similar"]["similarities"].as_object().unwrap().values().all(Value::is_number));
}

#[test]
fn embeddings_follow_openai() {
    let port = start(Box::new(Embedding));
    let (s, body) = http(port, "POST", "/v1/embeddings", &json!({"model": "toy-embed", "input": "pump"}).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["model"], "toy-embed");
    assert_eq!(v["data"][0], json!({"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}));
    assert_eq!(v["usage"], json!({"prompt_tokens": 5, "total_tokens": 5}));
    // Arrays of texts and of token ids; dimensions renormalize; base64 is little-endian f32.
    let (s, body) = http(port, "POST", "/v1/embeddings", &json!({"input": ["valve", [1, 2, 3]], "dimensions": 2}).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["embedding"], json!([0.0, 1.0]));
    assert_eq!(v["data"][1]["embedding"], json!([0.0, 0.0]));
    assert_eq!(v["data"][1]["index"], 1);
    let (_, body) = http(port, "POST", "/v1/embeddings", &json!({"input": [5, 6], "encoding_format": "base64"}).to_string());
    let v: Value = serde_json::from_str(&body).unwrap();
    let raw = systemone::base64_decode(v["data"][0]["embedding"].as_str().unwrap()).unwrap();
    assert_eq!(raw.len(), 16);
    assert_eq!(f32::from_le_bytes(raw[8..12].try_into().unwrap()), 1.0);
    // Too long: a 400 unless truncated.
    let long = "x".repeat(100);
    assert_eq!(http(port, "POST", "/v1/embeddings", &json!({"input": long}).to_string()).0, 400);
    let (s, body) = http(port, "POST", "/v1/embeddings", &json!({"input": long, "truncate": true}).to_string());
    assert_eq!(s, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["usage"]["prompt_tokens"], 64);
    for bad in [
        json!({}),
        json!({"input": ""}),
        json!({"input": []}),
        json!({"input": [[]]}),
        json!({"input": [1, "a"]}),
        json!({"input": "a", "dimensions": 9}),
        json!({"input": "a", "encoding_format": "int8"}),
    ] {
        let (s, body) = http(port, "POST", "/v1/embeddings", &bad.to_string());
        assert_eq!(s, 400, "{bad} -> {body}");
        assert!(serde_json::from_str::<Value>(&body).unwrap()["error"]["message"].is_string());
    }
    assert_eq!(http(port, "POST", "/v1/embeddings", &json!({"model": "m", "input": "a"}).to_string()).0, 404);
    assert_eq!(http(port, "GET", "/v1/embeddings", "").0, 405);
    let (_, models) = http(port, "GET", "/v1/models", "");
    let ids: Vec<String> = serde_json::from_str::<Value>(&models).unwrap()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, ["m", "toy-embed"]);
    // Without an embedding model the route does not exist.
    assert_eq!(http(start(Box::new(Scoring)), "POST", "/v1/embeddings", "{}").0, 404);
}

/// [`Embedding`] plus a toy reranker: a text document scores 0.9 when it shares "pump" with the
/// query, else 0.1; an image scores 0.8 when it is the request's first image (bytes `IMG_A`),
/// else 0.2. Counts its calls.
struct Reranking {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// The instructions of reranked groups, and stage 0 generations, of [`Reranking`].
static RERANK_SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Held by the tests that read [`RERANK_SEEN`] or run stage 0, so they do not interleave.
static SEEN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const IMG_A: &str = "iVBORw0KGgoAAAA=";
const IMG_B: &str = "iVBORw0KGgoBBBB=";

impl ChatEngine for Reranking {
    fn architecture(&self) -> &str {
        "Reranking"
    }

    /// Stage 0's exclusion parts: "X without Y" shows X, "no Y" anything.
    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        let user = req["messages"][1]["content"].as_str().unwrap_or_default();
        let desc = user.split("description \"").nth(1).and_then(|r| r.split('"').next()).unwrap_or_default();
        RERANK_SEEN.lock().unwrap().push(format!("generate {desc}"));
        let reply = match desc.split_once(" without ") {
            Some((base, excluded)) => format!("SHOW: {base}\nWITHOUT: {excluded}"),
            None => format!("SHOW: none\nWITHOUT: {}", desc.trim_start_matches("no ")),
        };
        emit(Delta::Content(reply));
        Ok(Outcome {
            finish_reason: "stop".into(),
            prompt_tokens: 30,
            cached_tokens: 0,
            completion_tokens: 6,
            queue_ms: 0.0,
            prompt_ms: 0.0,
            predicted_ms: 0.0,
            first_token: None,
            slot: None,
        })
    }

    fn scores(&self) -> bool {
        true
    }

    /// Stage 0's classification (choice A retrieve, B exclude, C reason): "no ..." and "...
    /// without ..." exclude, "two ..." reasons; every other question as [`Scoring`].
    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        let mut out = Scoring.score(queries)?;
        for (q, o) in queries.iter().zip(out.iter_mut()) {
            let text = q.request.to_string();
            let Some(rest) = text.split("An image search description: \\\"").nth(1) else { continue };
            let desc = rest.split("\\\"").next().unwrap_or_default();
            RERANK_SEEN.lock().unwrap().push("classify".into());
            let pick = if desc.starts_with("no ") || desc.contains(" without ") {
                1
            } else if desc.starts_with("two ") {
                2
            } else {
                0
            };
            o.logprobs = (0..3).map(|i| if i == pick { -0.1 } else { -5.0 }).collect();
        }
        Ok(out)
    }

    fn embedder(&self) -> Option<&str> {
        Embedding.embedder()
    }

    fn embed_max_tokens(&self) -> usize {
        Embedding.embed_max_tokens()
    }

    fn embed(&self, inputs: &[EmbedInput<'_>], max_tokens: usize, truncate: bool) -> Result<EmbedOutcome, ApiError> {
        Embedding.embed(inputs, max_tokens, truncate)
    }

    fn relevance(&self) -> bool {
        true
    }

    /// Image `i`'s logit is `-i` for every query: the coarse order is the request's.
    fn relevance_coarse(&self, queries: &[&str], images: &[&[u8]], _: usize) -> Result<CoarseOutcome, ApiError> {
        Ok(CoarseOutcome {
            logits: queries.iter().map(|_| (0..images.len()).map(|i| -(i as f32)).collect()).collect(),
            query_tokens: vec![3; queries.len()],
            query_truncated: vec![false; queries.len()],
            ..Default::default()
        })
    }

    fn reranker(&self) -> Option<&str> {
        Some("toy-rerank")
    }

    fn rerank(&self, groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        RERANK_SEEN.lock().unwrap().extend(groups.iter().map(|g| format!("rerank {}", g.instruction)));
        let first = systemone::base64_decode(IMG_A).unwrap();
        let scores = groups
            .iter()
            .map(|g| {
                g.docs
                    .iter()
                    .map(|d| match d {
                        RerankInput::Text(t) if t.contains("pump") && g.query.contains("pump") => 0.9,
                        RerankInput::Text(_) => 0.1,
                        RerankInput::Image(b) if *b == first.as_slice() => 0.8,
                        RerankInput::Image(_) => 0.2,
                    })
                    .collect()
            })
            .collect();
        Ok(RerankOutcome { scores, tokens: 7, ..Default::default() })
    }
}

#[test]
fn the_reranker_judges_rank_and_each_image_noul() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls: calls.clone() }));
    let rank = |judge: Value| {
        json!({"state": "the pump leaks", "questions": {"similar": {"type": "rank", "instructions": "?",
            "criteria": {"a": "valve stuck", "b": "pump seal leaking"}, "judge": judge,
            "pipeline": {"verify": false}}}})
    };
    // Default: the reranker's scores are the similarities, in the chat model's format.
    let (s, body) = http(port, "POST", "/v1/systemone", &rank(Value::Null).to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let a = &v["answers"]["similar"];
    // Unverified: the reranker's order, no similarity (nothing compared with a threshold).
    assert_eq!(a["similarities"], json!({"b": null, "a": null}), "{body}");
    assert_eq!(a["ranking"], json!([{"key": "b", "rerank": 0.9, "verified": false},
                                    {"key": "a", "rerank": 0.1, "verified": false}]));
    assert_eq!(a["rerank"], json!({"b": 0.9, "a": 0.1}));
    assert_eq!(a["type"], "rank");
    assert!(a["legend"].is_object() && a["threshold"] == 0.5);
    assert_eq!(v["usage"], json!({"input_tokens": 7, "cached_input_tokens": 0, "output_tokens": 2}));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    // "judge": "chat" keeps the chat model (Scoring rates the first candidate's levels high).
    let (s, body) = http(port, "POST", "/v1/systemone", &rank("chat".into()).to_string());
    assert_eq!(s, 200, "{body}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1, "{body}");
    // each_image noul: one score per image; a choice question beside it stays on the chat model.
    let req = json!({"state": "photos", "images": [IMG_A, IMG_B], "questions": {
        "dog": {"type": "noul", "instructions": "a dog?", "each_image": true, "pipeline": {"verify": false}},
        "pick": {"type": "choice", "instructions": "?", "criteria": {"a": null, "b": null}}}});
    let (s, body) = http(port, "POST", "/v1/systemone", &req.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let d = &v["answers"]["dog"];
    assert_eq!(d["each_image"], true, "{body}");
    assert_eq!(d["images"][0], json!({"type": "noul", "noul": null, "verified": false, "rerank": 0.8}), "{body}");
    assert_eq!(d["images"][1]["rerank"], 0.2);
    assert_eq!(d["pipeline"]["top"], json!([0, 1]));
    assert_eq!(v["answers"]["pick"]["choice"], "a");
    // Asking for the reranker where it does not judge is a 400.
    let mut bad = req.clone();
    bad["questions"]["pick"]["judge"] = "rerank".into();
    assert_eq!(http(port, "POST", "/v1/systemone", &bad.to_string()).0, 400);
    // On a server without one, a rank question asking for it goes to the chat model.
    let plain = start(Box::new(Embedding));
    assert_eq!(http(plain, "POST", "/v1/systemone", &rank("rerank".into()).to_string()).0, 200);
}

#[test]
fn many_candidates_get_the_automatic_prefilter() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls }));
    let n = auto_text() + 6;
    let criteria: Map<String, Value> = (0..n)
        .map(|i| (format!("k{i:03}"), Value::from(if i % 2 == 0 { "pump seal" } else { "door" })))
        .collect();
    let body = |judge: Value, pre: Value| {
        json!({"state": "the pump leaks", "questions": {"similar": {"type": "rank", "instructions": "?",
            "criteria": criteria.clone(), "judge": judge, "prefilter": pre, "pipeline": {"verify": false}}}})
    };
    let (s, out) = http(port, "POST", "/v1/systemone", &body(Value::Null, Value::Null).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let a = &v["answers"]["similar"];
    // The embedding model kept auto_text() of them; the answer says so.
    assert_eq!(a["prefilter"]["judged"], auto_text(), "{out}");
    assert_eq!(a["prefilter"]["candidates"], n);
    assert_eq!(v["usage"]["output_tokens"], auto_text());
    let sims = a["similarities"].as_object().unwrap();
    assert_eq!(sims.len(), n);
    assert_eq!(a["rerank"].as_object().unwrap().len(), auto_text());
    // An explicit prefilter wins.
    let (s, out) = http(port, "POST", "/v1/systemone", &body(Value::Null, json!({"top_k": 3})).to_string());
    assert_eq!(s, 200, "{out}");
    assert_eq!(serde_json::from_str::<Value>(&out).unwrap()["answers"]["similar"]["prefilter"]["judged"], 3);
    // The chat model gets no automatic prefilter.
    let (s, out) = http(port, "POST", "/v1/systemone", &body("chat".into(), Value::Null).to_string());
    assert_eq!(s, 200, "{out}");
    assert!(serde_json::from_str::<Value>(&out).unwrap()["answers"]["similar"].get("prefilter").is_none(), "{out}");
}

#[test]
fn the_pipeline_routes_by_the_understood_description() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls }));
    let seen = || RERANK_SEEN.lock().unwrap().clone();
    // Rank asks for verification: the chat model (Scoring: every candidate at level 0,
    // irrelevant) verifies ceil(1 * 1) = 1, the reranker's best; nothing passes, so the ranking
    // is empty, never padded.
    let req = json!({"state": "the pump leaks", "questions": {"similar": {"type": "rank", "instructions": "?",
        "criteria": {"a": "valve stuck", "b": "pump seal leaking", "c": "door"},
        "judge": "rerank", "pipeline": {"reasoning_top_k": 1, "verify": 1}}}});
    let (s, body) = http(port, "POST", "/v1/systemone", &req.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let a = &v["answers"]["similar"];
    assert_eq!(a["ranking"], json!([]), "{body}");
    assert!(a["similarities"]["b"].is_number() && a["similarities"]["a"].is_null(), "{body}");
    assert_eq!(a["pipeline"], json!({"candidates": 3, "reranked": 3, "verified": 1, "relevant": 0, "k": 1}));
    assert_eq!(v["usage"]["output_tokens"], 3 + 1, "{body}");

    let images = |instructions: &str, pipeline: Value| {
        json!({"state": "photos", "images": [IMG_A, IMG_B], "questions": {"q": {"type": "noul",
            "instructions": instructions, "each_image": true, "judge": "rerank", "pipeline": pipeline}}})
    };
    let k1 = json!({"reasoning_top_k": 1, "verify": 1});
    let ask = |body: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &body.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str::<Value>(&out).unwrap()["answers"]["q"].clone()
    };
    // Retrieve: the reranker alone; its top K, unverified; no generation.
    RERANK_SEEN.lock().unwrap().clear();
    let q = ask(images("a dog", Value::Null));
    assert_eq!(q["pipeline"]["stage0"]["class"], "retrieve", "{q}");
    assert_eq!(q["pipeline"]["top"], json!([0, 1]));
    assert_eq!(q["pipeline"]["verified"], 0);
    assert_eq!(q["images"][0], json!({"type": "noul", "noul": null, "verified": false, "rerank": 0.8}));
    assert!(!seen().iter().any(|l| l.starts_with("generate")), "{:?}", seen());
    // Reason: the chat model verifies exactly the reranker's top K = 1 (verify 1 by default).
    let q = ask(images("two dogs", json!({"reasoning_top_k": 1})));
    assert_eq!(q["pipeline"]["stage0"]["class"], "reason", "{q}");
    assert_eq!(q["pipeline"]["verified"], 1);
    assert_eq!(q["pipeline"]["top"], json!([0]));
    // K = 2: both verified; P ~ 0.95 each, the reranker's order breaks the tie.
    let q = ask(images("two dogs", json!({"reasoning_top_k": 2})));
    assert_eq!(q["pipeline"]["verified"], 2, "{q}");
    assert_eq!(q["pipeline"]["top"], json!([0, 1]));
    // An exclusion with a base retrieves by the base; the chat model judges the original.
    RERANK_SEEN.lock().unwrap().clear();
    let q = ask(images("a street without cars", k1.clone()));
    let s0 = &q["pipeline"]["stage0"];
    assert_eq!((s0["class"].as_str(), s0["base"].as_str(), s0["excluded"].as_str()), (Some("exclude"), Some("a street"), Some("cars")), "{q}");
    assert_eq!(s0["retrieval"], "base");
    assert!(seen().iter().any(|l| l == "rerank Does the image show a street?"), "{:?}", seen());
    assert_eq!(q["pipeline"]["top"], json!([0]), "{q}");
    // Without a base: the images least like what it excludes (B, the reranker's lowest for
    // "dogs"), verified for the original with no inversion of the chat model's P.
    RERANK_SEEN.lock().unwrap().clear();
    let q = ask(images("no dogs", k1.clone()));
    assert_eq!(q["pipeline"]["stage0"]["retrieval"], "least like excluded", "{q}");
    assert!(seen().iter().any(|l| l == "rerank Does the image show dogs?"), "{:?}", seen());
    assert_eq!(q["images"][1]["verified"], true);
    assert_eq!(q["images"][1]["rerank"], 0.8, "inverted reranker order: {q}");
    assert!(q["images"][1]["noul"].as_f64().unwrap() > 0.9);
    assert_eq!(q["pipeline"]["top"], json!([1]));
    // The same description again: from the cache, no classification or generation.
    RERANK_SEEN.lock().unwrap().clear();
    let q = ask(images("no dogs", k1.clone()));
    assert_eq!(q["pipeline"]["stage0"]["source"], "cache", "{q}");
    assert!(!seen().iter().any(|l| l == "classify" || l.starts_with("generate")), "{:?}", seen());
    // Stage 0 off: no classification, the chat model verifies.
    RERANK_SEEN.lock().unwrap().clear();
    let q = ask(images("a cat", json!({"reasoning_top_k": 1, "verify": 1, "understand": false})));
    assert!(q["pipeline"].get("stage0").is_none(), "{q}");
    assert_eq!(q["pipeline"]["verified"], 1);
    assert!(!seen().iter().any(|l| l == "classify"), "{:?}", seen());
    // reasoning_top_k 0: the reranker alone, no stage 0.
    let q = ask(images("no cats", json!({"reasoning_top_k": 0})));
    assert!(q["pipeline"].get("stage0").is_none() && q["pipeline"]["verified"] == 0, "{q}");
    // Bad pipeline fields are 400s.
    for bad in [json!({"verify": 0.5}), json!({"reasoning_top_k": 600}), json!({"understand": 1})] {
        assert_eq!(http(port, "POST", "/v1/systemone", &images("a dog", bad).to_string()).0, 400);
    }
}

#[test]
fn many_images_get_the_sampled_cutoff() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls: calls.clone() }));
    // 40 images (above the automatic 32): IMG_A first, the rest score 0.2 with the reranker.
    let images: Vec<String> = std::iter::once(IMG_A.to_string())
        .chain((1..40).map(|i| format!("iVBORw0KGgo{i:02}AA=")))
        .collect();
    let body = |pre: Value| {
        json!({"state": "photos", "images": images, "questions": {"q": {"type": "noul", "instructions": "a dog",
            "each_image": true, "judge": "rerank", "pipeline": {"reasoning_top_k": 0}, "prefilter": pre}}})
    };
    let (s, out) = http(port, "POST", "/v1/systemone", &body(Value::Null).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let q = &v["answers"]["q"];
    // 10 segments of 4: heads 0.8, then 0.2, 0.2: only the first segment is kept, scored in the
    // one reranker call that carried the probes.
    let probe = &q["prefilter"]["probe"];
    assert_eq!(probe["segments"], 10, "{out}");
    assert_eq!(probe["kept_segments"], 1);
    assert_eq!(probe["heads"][0], 0.8);
    assert_eq!(q["prefilter"]["judged"], 4);
    assert_eq!(q["pipeline"]["reranked"], 4);
    assert_eq!(q["images"][10]["skipped"], "prefilter");
    assert_eq!(q["images"][3]["rerank"], 0.2);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    // A low threshold keeps every segment, up to max_keep; the kept images the probes did not
    // cover go in a second call.
    let (s, out) = http(port, "POST", "/v1/systemone",
        &body(json!({"query": "a dog", "probe": {"min": 0.1, "max_keep": 30}})).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let q = &v["answers"]["q"];
    assert_eq!(q["prefilter"]["probe"]["kept_segments"], 10, "{out}");
    assert_eq!(q["prefilter"]["judged"], 30);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    // An explicit top_k keeps the fixed cut; top_k with probe is a 400.
    let (s, out) = http(port, "POST", "/v1/systemone", &body(json!({"top_k": 5})).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["answers"]["q"]["prefilter"]["judged"], 5);
    assert!(v["answers"]["q"]["prefilter"].get("probe").is_none());
    assert_eq!(http(port, "POST", "/v1/systemone", &body(json!({"top_k": 5, "probe": {}})).to_string()).0, 400);
}

#[test]
fn reranker_judged_images_count_what_the_chat_model_is_asked() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls }));
    let images: Vec<String> = (0..256).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let body = |n: usize, judge: &str, pre: Value| {
        let qs: Map<String, Value> = (0..n)
            .map(|i| {
                (format!("q{i}"), json!({"type": "noul", "instructions": format!("a dog {i}"), "each_image": true,
                                         "judge": judge, "prefilter": pre}))
            })
            .collect();
        json!({"state": "photos", "images": images, "questions": qs})
    };
    // The demo's shape: 5 questions x 256 images with the sampled cutoff.
    let probe = json!({"query": "a dog", "probe": {}, "max_num_patches": 256});
    let (s, out) = http(port, "POST", "/v1/systemone", &body(5, "rerank", probe.clone()).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    for i in 0..5 {
        let q = &v["answers"][format!("q{i}")];
        assert!(q["pipeline"]["reranked"].as_u64().unwrap() >= 1, "{q}");
        assert!(q["prefilter"]["probe"].is_object(), "{q}");
    }
    // Without any prefilter too (the server's automatic one).
    let (s, out) = http(port, "POST", "/v1/systemone", &body(5, "rerank", Value::Null).to_string());
    assert_eq!(s, 200, "{out}");
    // The chat model keeps the cap: 512 prompts pass, more do not.
    let chat = body(2, "chat", Value::Null);
    assert_eq!(http(port, "POST", "/v1/systemone", &chat.to_string()).0, 200);
    assert_eq!(http(port, "POST", "/v1/systemone", &body(3, "chat", Value::Null).to_string()).0, 400);
    let top16 = json!({"query": "a dog", "top_k": 16});
    assert_eq!(http(port, "POST", "/v1/systemone", &body(5, "chat", top16).to_string()).0, 200);
    // Reranker-judged questions count their reasoning_top_k: 40 x 16 = 640 prompts are too many.
    let mut many = body(40, "rerank", probe);
    for q in many["questions"].as_object_mut().unwrap().values_mut() {
        q["pipeline"] = json!({"reasoning_top_k": 16});
    }
    let (s, out) = http(port, "POST", "/v1/systemone", &many.to_string());
    assert_eq!(s, 400, "{out}");
}

/// [`Reranking`] without its reranker: FG-CLIP (image `i`'s logit `-i`), stage 0 and the chat
/// model ([`Scoring`]: P(true) ~ 0.95 for every image).
/// The second field picks the chat model's each_image verdicts: 0 as [`Scoring`] (P ~ 0.906),
/// 1 image 1 ("...001A=") at P ~ 0.998 and the rest as 0, 2 every image at P ~ 0.009.
struct NoReranker(Reranking, u8);

impl ChatEngine for NoReranker {
    fn architecture(&self) -> &str {
        "NoReranker"
    }

    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        self.0.generate(req, emit)
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        let mut out = self.0.score(queries)?;
        for (q, o) in queries.iter().zip(out.iter_mut()) {
            if q.candidates.first().map(String::as_str) != Some(" true") {
                continue;
            }
            match self.1 {
                1 if q.request.to_string().contains("iVBORw0KGgo001A=") => o.logprobs = vec![-0.01, -6.0, -6.0, -6.0],
                2 => o.logprobs = vec![-5.0, -6.0, -0.01, -6.0],
                _ => {}
            }
        }
        Ok(out)
    }

    fn relevance(&self) -> bool {
        true
    }

    fn relevance_coarse(&self, queries: &[&str], images: &[&[u8]], n: usize) -> Result<CoarseOutcome, ApiError> {
        self.0.relevance_coarse(queries, images, n)
    }

    fn embedder(&self) -> Option<&str> {
        self.0.embedder()
    }

    fn embed_max_tokens(&self) -> usize {
        self.0.embed_max_tokens()
    }

    fn embed(&self, inputs: &[EmbedInput<'_>], max_tokens: usize, truncate: bool) -> Result<EmbedOutcome, ApiError> {
        self.0.embed(inputs, max_tokens, truncate)
    }
}

#[test]
fn without_a_reranker_images_route_through_fgclip_and_the_chat_model() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(NoReranker(Reranking { calls: calls.clone() }, 0)));
    let images: Vec<String> = (0..40).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let body = |instructions: &str, extra: Value| {
        let mut q = json!({"type": "noul", "instructions": instructions, "each_image": true});
        for (k, v) in extra.as_object().unwrap() {
            q[k] = v.clone();
        }
        json!({"state": "photos", "images": images, "questions": {"q": q}})
    };
    let ask = |b: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str(&out).unwrap()
    };
    let top8: Vec<usize> = (0..8).collect();
    let top16: Vec<usize> = (0..16).collect();
    // Retrieve: the chat model judges FG-CLIP's top 2 (P ~ 0.906 each: the anchor is rank 0), the
    // rest is calibrated from FG-CLIP's logits (image i's is -i): rank 2 already falls below 0.5.
    let v = ask(body("a dog", json!({})));
    let q = &v["answers"]["q"];
    assert_eq!(q["pipeline"]["mode"], "clip27", "{v}");
    assert_eq!(q["pipeline"]["stage0"]["class"], "retrieve");
    assert_eq!(v["usage"]["output_tokens"], 2);
    assert_eq!(q["pipeline"]["judged_ranks"], json!([0, 1]));
    assert_eq!(q["pipeline"]["anchor"]["rank"], 0);
    assert_eq!(q["pipeline"]["top"], json!([0, 1]));
    assert_eq!(q["images"][1]["verified"], true);
    assert_eq!(q["images"][2]["calibrated"], true, "{q}");
    assert!(q["images"][2]["noul"].as_f64().unwrap() < 0.5);
    assert_eq!(q["images"][0]["coarse"]["rank"], 0);
    assert!(q["images"][20]["noul"].is_number(), "every image is scored: {q}");
    // Reason: the chat model judges exactly FG-CLIP's top 16; all pass (P ~ 0.95), the top lists
    // the first K = 8 of them.
    let v = ask(body("two dogs", json!({})));
    let q = &v["answers"]["q"];
    assert_eq!(q["pipeline"]["stage0"]["class"], "reason", "{v}");
    assert_eq!(q["pipeline"]["verified"], 16);
    assert_eq!(v["usage"]["output_tokens"], 16);
    assert_eq!(q["pipeline"]["top"], json!(top8));
    assert_eq!(q["pipeline"]["judged_ranks"], json!(top16));
    assert_eq!(q["images"][15]["verified"], true);
    // A request cannot change the 16: its top_k, floor and verify are not used; reasoning_top_k
    // only sets the list length.
    let v = ask(body("two dogs", json!({"pipeline": {"reasoning_top_k": 3, "verify": 4},
                                        "prefilter": {"query": "two dogs", "top_k": 30, "min_score": 0.9}})));
    let q = &v["answers"]["q"];
    assert_eq!(v["usage"]["output_tokens"], 16, "{v}");
    assert_eq!(q["pipeline"]["verified"], 16);
    assert_eq!(q["pipeline"]["top"], json!([0, 1, 2]));
    // An exclusion without a base: the 16 images least like what it excludes, judged for the
    // original (rank 0 = the least like it, image 39).
    let v = ask(body("no dogs", json!({})));
    let q = &v["answers"]["q"];
    assert_eq!(q["pipeline"]["stage0"]["retrieval"], "least like excluded", "{v}");
    assert_eq!(v["usage"]["output_tokens"], 16);
    assert_eq!(q["pipeline"]["judged_ranks"], json!(top16));
    assert_eq!(q["pipeline"]["top"][0], 39);
    // ... a request cannot change it.
    let v = ask(body("no dogs", json!({"pipeline": {"verify": 3}, "prefilter": {"query": "no dogs", "top_k": 30}})));
    assert_eq!(v["usage"]["output_tokens"], 16, "{v}");
    assert_eq!(q["images"][39]["coarse"]["rank"], 0);
    // An explicit "rerank" takes this route too; "chat" keeps the chat model on every image.
    let v = ask(body("a cat", json!({"judge": "rerank"})));
    assert_eq!(v["answers"]["q"]["pipeline"]["mode"], "clip27", "{v}");
    let v = ask(body("a cat", json!({"judge": "chat"})));
    assert_eq!(v["usage"]["output_tokens"], 40, "{v}");
    assert!(v["answers"]["q"].get("pipeline").is_none());
    // Rank questions asking for the reranker go to the chat model.
    let (s, out) = http(port, "POST", "/v1/systemone", &json!({"state": "the pump leaks", "questions": {"r": {
        "type": "rank", "instructions": "?", "criteria": {"a": "valve", "b": "pump seal"}, "judge": "rerank"}}}).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert!(v["answers"]["r"]["similarities"]["a"].is_number(), "{out}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn retrieve_is_anchored_on_the_better_of_two_judged_images() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let images: Vec<String> = (0..40).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let body = |extra: Value| {
        let mut q = json!({"type": "noul", "instructions": "a dog", "each_image": true});
        for (k, v) in extra.as_object().unwrap() {
            q[k] = v.clone();
        }
        json!({"state": "photos", "images": images, "questions": {"q": q}})
    };
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(NoReranker(Reranking { calls: calls.clone() }, 1)));
    let ask = |port: u16, b: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str::<Value>(&out).unwrap()["answers"]["q"].clone()
    };
    // Image 1 (rank 1) has the higher P: it is the anchor; image 0 keeps its own P.
    let q = ask(port, body(json!({})));
    let p0 = q["images"][0]["noul"].as_f64().unwrap();
    let p1 = q["images"][1]["noul"].as_f64().unwrap();
    assert!(p1 > p0, "{q}");
    assert_eq!(q["pipeline"]["anchor"], json!({"rank": 1, "p": p1, "slope": 1.2}));
    assert_eq!(q["images"][0]["verified"], true);
    // Q_5 = sigmoid(logit(p1) + 1.2 * (z_5 - z_1)), z_i = -i, rounded to 4 decimals.
    let x = (p1 / (1.0 - p1)).ln() + 1.2 * (-5.0 - -1.0);
    let q5 = ((1.0 / (1.0 + (-x).exp())) * 1e4).round() / 1e4;
    assert_eq!(q["images"][5]["noul"], q5, "{q}");
    assert_eq!(q["images"][5], json!({"type": "noul", "noul": q5, "verified": false, "calibrated": true,
                                       "coarse": q["images"][5]["coarse"].clone()}));
    // The top: every image at least 0.5, by score, at most K = 8, the anchor first.
    let top: Vec<u64> = q["pipeline"]["top"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
    assert_eq!(top[0], 1);
    assert!(top.len() <= 8 && top.contains(&0));
    let scores: Vec<f64> = top.iter().map(|&i| q["images"][i as usize]["noul"].as_f64().unwrap()).collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]) && scores.iter().all(|&x| x >= 0.5), "{q}");
    // A request changes neither the 2 nor the slope.
    let q = ask(port, body(json!({"pipeline": {"verify": 4, "slope": 5},
                                  "prefilter": {"query": "a dog", "top_k": 30, "min_score": 0.9}})));
    assert_eq!(q["pipeline"]["judged_ranks"], json!([0, 1]), "{q}");
    assert_eq!(q["pipeline"]["anchor"]["slope"], 1.2);
    // No match: both judged low, so nothing reaches 0.5 and the top is empty.
    let low = start(Box::new(NoReranker(Reranking { calls }, 2)));
    let q = ask(low, body(json!({})));
    assert_eq!(q["pipeline"]["top"], json!([]), "{q}");
    assert!(q["images"][0]["noul"].as_f64().unwrap() < 0.05);
}

/// A server with the text reranker and no VL reranker (production's shape for the text route):
/// the embedding model ([`Embedding`]), the chat model ([`Scoring`]: every candidate rated mostly
/// level 0), text stage 0 ("... not ..." / "... other than ..." exclude, "two ..." reason, else
/// retrieve) and a text reranker scoring a candidate mentioning "pump" 0.9 (less 0.001 per
/// position), any other 0.3 (likewise).
struct TextReranking {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl ChatEngine for TextReranking {
    fn architecture(&self) -> &str {
        "TextReranking"
    }

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented("the text route generates nothing"))
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        let mut out = Scoring.score(queries)?;
        for (q, o) in queries.iter().zip(out.iter_mut()) {
            let text = q.request.to_string();
            let Some(rest) = text.split("A search request over text records (work orders, notes, documents):\\n\\\"").nth(1)
            else {
                continue;
            };
            let desc = rest.split("\\\"").next().unwrap_or_default();
            RERANK_SEEN.lock().unwrap().push(format!("classify text {desc}"));
            let pick = if desc.contains(" not ") || desc.contains("other than") {
                1
            } else if desc.starts_with("two ") {
                2
            } else {
                0
            };
            o.logprobs = (0..3).map(|i| if i == pick { -0.1 } else { -5.0 }).collect();
        }
        Ok(out)
    }

    fn embedder(&self) -> Option<&str> {
        Embedding.embedder()
    }

    fn embed_max_tokens(&self) -> usize {
        Embedding.embed_max_tokens()
    }

    fn embed(&self, inputs: &[EmbedInput<'_>], max_tokens: usize, truncate: bool) -> Result<EmbedOutcome, ApiError> {
        Embedding.embed(inputs, max_tokens, truncate)
    }

    fn text_reranker(&self) -> Option<&str> {
        Some("toy-text-rerank")
    }

    fn text_rerank(&self, groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let scores = groups
            .iter()
            .map(|g| {
                g.docs
                    .iter()
                    .enumerate()
                    .map(|(i, d)| match d {
                        RerankInput::Text(t) if t.contains("pump") => 0.9 - 0.001 * i as f32,
                        _ => 0.3 - 0.001 * i as f32,
                    })
                    .collect()
            })
            .collect();
        Ok(RerankOutcome { scores, tokens: 11, ..Default::default() })
    }
}

/// `n` candidates `c000 ..`: even ones about the pump, odd ones about a valve.
fn text_candidates(n: usize) -> Value {
    let mut m = serde_json::Map::new();
    for i in 0..n {
        let t = if i % 2 == 0 { format!("pump seal leaking {i}") } else { format!("valve stuck {i}") };
        m.insert(format!("c{i:03}"), t.into());
    }
    Value::Object(m)
}

fn text_rank(state: &str, n: usize, extra: Value) -> Value {
    let mut q = json!({"type": "rank", "instructions": "Rate each past work order.", "criteria": text_candidates(n)});
    for (k, v) in extra.as_object().unwrap() {
        q[k] = v.clone();
    }
    json!({"state": state, "questions": {"r": q}})
}

#[test]
fn rank_questions_without_judge_stay_on_the_chat_model_with_the_text_reranker() {
    // Production: VELOX_SYSTEMONE_JUDGE=rerank (the tests' default, unset) and real rank traffic
    // without "judge"; VELOX_TEXT_JUDGE is not set, so nothing changes for them.
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(TextReranking { calls: calls.clone() }));
    for extra in [json!({}), json!({"judge": "chat"}), json!({"pipeline": {"reasoning_top_k": 4}}),
                  json!({"pipeline": {"retrieve_top": 5}})] {
        let (s, out) = http(port, "POST", "/v1/systemone", &text_rank("the pump leaks", 20, extra.clone()).to_string());
        assert_eq!(s, 200, "{out}");
        let v: Value = serde_json::from_str(&out).unwrap();
        let a = &v["answers"]["r"];
        // The chat model graded all 20: every similarity a number, no pipeline, no rerank scores.
        assert_eq!(v["usage"]["output_tokens"], 20, "{extra}: {out}");
        assert_eq!(a["similarities"].as_object().unwrap().len(), 20);
        assert!(a["similarities"].as_object().unwrap().values().all(Value::is_number), "{out}");
        assert!(a.get("pipeline").is_none() && a.get("rerank").is_none(), "{out}");
        assert_eq!(a["threshold"], 0.5);
        assert!(v.get("timings_ms").is_none());
    }
    // The same request as before: the chat model's answer exactly (a server without the text
    // reranker answers it byte for byte the same).
    let plain = start(Box::new(Embedding));
    let body = text_rank("the pump leaks", 20, json!({})).to_string();
    let (_, with) = http(port, "POST", "/v1/systemone", &body);
    let (_, without) = http(plain, "POST", "/v1/systemone", &body);
    assert_eq!(with, without);
    // More than 512 candidates without "judge" or a prefilter stay a 400.
    assert_eq!(http(port, "POST", "/v1/systemone", &text_rank("x", 600, json!({})).to_string()).0, 400);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn text_route_by_stage0_class() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(TextReranking { calls: calls.clone() }));
    let ask = |b: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str(&out).unwrap()
    };
    let rerank = json!({"judge": "rerank"});
    // Retrieve: the reranker over all 40, the chat model grades its top 32 (the default; one
    // question each, P(true) ~ 0.906 in this fake), the other 8 are calibrated from them.
    let v = ask(text_rank("the pump leaks", 40, rerank.clone()));
    let a = &v["answers"]["r"];
    let p = &a["pipeline"];
    assert_eq!(p["mode"], "text27", "{v}");
    assert_eq!(p["stage0"]["class"], "retrieve");
    assert_eq!(p["stage0"]["source"], "model");
    assert!(p["stage0"]["wait_ms"].is_number());
    assert_eq!(p["verified"], true);
    assert_eq!(p["judged"].as_array().unwrap().len(), 32);
    assert_eq!(p["calibrated"], 8);
    assert_eq!(p["retrieve_top"], 32);
    assert_eq!(p["reranked"], 40);
    assert_eq!(v["usage"]["output_tokens"], 72);
    // A question's own retrieve_top: 5 graded, echoed; 0: the reranker alone (no chat model).
    let v = ask(text_rank("the pump leaks", 40, json!({"judge": "rerank", "pipeline": {"retrieve_top": 5}})));
    assert_eq!(v["answers"]["r"]["pipeline"]["judged"].as_array().unwrap().len(), 5, "{v}");
    assert_eq!(v["answers"]["r"]["pipeline"]["retrieve_top"], 5);
    assert_eq!(v["usage"]["output_tokens"], 45);
    let v = ask(text_rank("the pump leaks", 40, json!({"judge": "rerank", "pipeline": {"retrieve_top": 0}})));
    assert_eq!(v["answers"]["r"]["pipeline"]["verified"], false, "{v}");
    assert_eq!(v["answers"]["r"]["pipeline"]["retrieve_top"], 0);
    assert_eq!(v["usage"]["output_tokens"], 40);
    // Outside [0, 64]: a 400 that says so.
    for bad in [json!(65), json!(-1), json!(2.5), json!("8")] {
        let body = text_rank("the pump leaks", 40, json!({"judge": "rerank", "pipeline": {"retrieve_top": bad}}));
        let (s, out) = http(port, "POST", "/v1/systemone", &body.to_string());
        assert_eq!(s, 400, "{out}");
        assert!(out.contains("pipeline.retrieve_top must be an integer in [0, 64]"), "{out}");
    }
    // The text route's default threshold is 0.3.
    assert_eq!(a["threshold"], 0.3);
    assert_eq!(a["ranking"][0]["verified"], true);
    assert!(a.get("prefilter").is_none() && p.get("prefilter_ignored").is_none());
    assert!(v["timings_ms"]["text_rerank"].is_number());
    // The same state again: stage 0 from the cache. A question's own threshold is kept.
    let v = ask(text_rank("the pump leaks", 40, rerank.clone()));
    assert_eq!(v["answers"]["r"]["pipeline"]["stage0"]["source"], "cache");
    let v = ask(text_rank("the pump leaks", 40, json!({"judge": "rerank", "threshold": 0.25})));
    assert_eq!(v["answers"]["r"]["threshold"], 0.25);
    // reasoning_top_k 0: the reranker's probabilities against the 0.3 default: the 20 pump
    // candidates (~0.9), not the valve ones (~0.27); 0.25 lists all 40.
    let only = |t: Value| {
        let mut x = json!({"judge": "rerank", "pipeline": {"reasoning_top_k": 0}});
        if !t.is_null() {
            x["threshold"] = t;
        }
        ask(text_rank("the pump leaks", 40, x))
    };
    let v = only(Value::Null);
    assert_eq!(v["answers"]["r"]["ranking"].as_array().unwrap().len(), 20, "{v}");
    assert_eq!(v["answers"]["r"]["ranking"][0], json!({"key": "c000", "similarity": 0.9, "verified": false}));
    assert_eq!(v["answers"]["r"]["similarities"]["c001"], 0.299);
    assert_eq!(only(json!(0.25))["answers"]["r"]["ranking"].as_array().unwrap().len(), 40);
    // Exclude: the chat model grades the reranker's top 32 with the original question (the
    // anchors); the other 8 are calibrated from them. A question's retrieve_top does not apply.
    let v = ask(text_rank("leaks not from the pump", 40, json!({"judge": "rerank", "pipeline": {"retrieve_top": 3}})));
    let a = &v["answers"]["r"];
    assert_eq!(a["pipeline"]["stage0"]["class"], "exclude", "{v}");
    assert_eq!(a["pipeline"]["judged"].as_array().unwrap().len(), 32);
    assert_eq!(a["pipeline"]["calibrated"], 8);
    // One yes / no question per judged candidate (Scoring: P(true) ~ 0.906 each).
    assert_eq!(a["pipeline"]["judge_form"], "each");
    let s0 = a["similarities"]["c000"].as_f64().unwrap();
    assert!((s0 - 0.906).abs() < 0.01, "{a}");
    assert_eq!(v["answers"].as_object().unwrap().len(), 1, "the per-candidate answers stay internal: {v}");
    assert!(a["pipeline"]["fit"]["offset"].is_number());
    assert_eq!(a["pipeline"]["fit"]["slope"], pipeline::text_anchor_slope());
    assert_eq!(v["usage"]["output_tokens"], 72);
    assert!(a["similarities"].as_object().unwrap().values().all(Value::is_number), "{a}");
    // Reason too.
    let v = ask(text_rank("two pump repairs", 40, rerank.clone()));
    assert_eq!(v["answers"]["r"]["pipeline"]["stage0"]["class"], "reason", "{v}");
    assert_eq!(v["usage"]["output_tokens"], 72);
    // reasoning_top_k 0: the reranker alone, no stage 0, at most the limit.
    let v = ask(text_rank("leaks not from the pump", 20, json!({"judge": "rerank", "limit": 3, "pipeline": {"reasoning_top_k": 0}})));
    let a = &v["answers"]["r"];
    assert!(a["pipeline"].get("stage0").is_none(), "{v}");
    assert_eq!(a["ranking"], json!([{"key": "c000", "similarity": 0.9, "verified": false},
                                    {"key": "c002", "similarity": 0.898, "verified": false},
                                    {"key": "c004", "similarity": 0.896, "verified": false}]));
    assert_eq!(v["usage"]["output_tokens"], 20);
    // No embedding on this route: 300 candidates all go to the reranker, and a request's own
    // prefilter is ignored (and said so).
    let v = ask(text_rank("the pump leaks", 300, rerank.clone()));
    let a = &v["answers"]["r"];
    assert_eq!(a["pipeline"]["reranked"], 300, "{a}");
    assert!(a.get("prefilter").is_none() && a.get("coarse").is_none());
    let v = ask(text_rank("the pump leaks", 300, json!({"judge": "rerank", "prefilter": {"top_k": 40}})));
    let a = &v["answers"]["r"];
    assert_eq!(a["pipeline"]["reranked"], 300, "{v}");
    assert_eq!(a["pipeline"]["prefilter_ignored"], true);
    assert!(a.get("coarse").is_none());
    // At most 1024 candidates.
    assert_eq!(ask(text_rank("the pump leaks", 1024, rerank.clone()))["answers"]["r"]["pipeline"]["reranked"], 1024);
    let (s, out) = http(port, "POST", "/v1/systemone", &text_rank("the pump leaks", 1025, rerank.clone()).to_string());
    assert_eq!(s, 400, "{out}");
    assert!(out.contains("at most 1024"), "{out}");
}

#[test]
fn many_rank_candidates_need_a_prefilter_off_the_text_route() {
    // Asking for the reranker lifts the 512-candidate parse limit, but a server without the text
    // reranker would hand them all to the chat model: a 400.
    let port = start(Box::new(Embedding));
    let (s, out) = http(port, "POST", "/v1/systemone", &text_rank("x", 600, json!({"judge": "rerank"})).to_string());
    assert_eq!(s, 400, "{out}");
    assert!(out.contains("need a prefilter"), "{out}");
    let (s, out) = http(port, "POST", "/v1/systemone",
                        &text_rank("pump", 600, json!({"judge": "rerank", "prefilter": {"top_k": 10}})).to_string());
    assert_eq!(s, 200, "{out}");
}

#[test]
fn image_route_per_question_judged_counts() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(NoReranker(Reranking { calls }, 0)));
    let images: Vec<String> = (0..40).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let body = |instructions: &str, pipeline: Value| {
        json!({"state": "photos", "images": images, "questions": {"q": {"type": "noul", "instructions": instructions,
               "each_image": true, "pipeline": pipeline}}})
    };
    let ask = |b: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str(&out).unwrap()
    };
    // Defaults (no fields): 2 anchors for retrieve, 16 for reason, both echoed.
    let v = ask(body("a dog", json!({})));
    assert_eq!(v["usage"]["output_tokens"], 2, "{v}");
    assert_eq!(v["answers"]["q"]["pipeline"]["retrieve_top"], 2);
    assert_eq!(v["answers"]["q"]["pipeline"]["reason_top"], 16);
    // retrieve_top 4: four anchors.
    let v = ask(body("a dog", json!({"retrieve_top": 4})));
    assert_eq!(v["usage"]["output_tokens"], 4, "{v}");
    assert_eq!(v["answers"]["q"]["pipeline"]["judged_ranks"], json!([0, 1, 2, 3]));
    assert_eq!(v["answers"]["q"]["pipeline"]["retrieve_top"], 4);
    // retrieve_top 0: no chat model, FG-CLIP's own order (its top K).
    let v = ask(body("a dog", json!({"retrieve_top": 0})));
    assert_eq!(v["usage"]["output_tokens"], 0, "{v}");
    assert_eq!(v["answers"]["q"]["pipeline"]["top"], json!([0, 1, 2, 3, 4, 5, 6, 7]), "{v}");
    assert!(v["answers"]["q"]["images"][0]["coarse"]["score"].is_number());
    // reason_top 8 for a reasoning description; retrieve_top does not apply to it.
    let v = ask(body("two dogs", json!({"reason_top": 8, "retrieve_top": 1})));
    assert_eq!(v["usage"]["output_tokens"], 8, "{v}");
    assert_eq!(v["answers"]["q"]["pipeline"]["verified"], 8);
    assert_eq!(v["answers"]["q"]["pipeline"]["reason_top"], 8);
    // reason_top 0: no chat model.
    let v = ask(body("two dogs", json!({"reason_top": 0})));
    assert_eq!(v["usage"]["output_tokens"], 0, "{v}");
    // Out of range: 400s that name the range.
    for (p, msg) in [(json!({"retrieve_top": 17}), "pipeline.retrieve_top must be an integer in [0, 16] for each_image"),
                     (json!({"reason_top": 65}), "pipeline.reason_top must be an integer in [0, 64]"),
                     (json!({"reason_top": -1}), "pipeline.reason_top must be an integer in [0, 64]")] {
        let (s, out) = http(port, "POST", "/v1/systemone", &body("two dogs", p).to_string());
        assert_eq!(s, 400, "{out}");
        assert!(out.contains(msg), "{out}");
    }
    // The request's chat-model prompt cap still holds: 9 questions x 64 judged images > 512.
    let mut qs = serde_json::Map::new();
    for i in 0..9 {
        qs.insert(format!("q{i}"), json!({"type": "noul", "instructions": format!("two dogs {i}"), "each_image": true,
                                          "pipeline": {"reason_top": 64}}));
    }
    let images64: Vec<String> = (0..64).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let (s, out) = http(port, "POST", "/v1/systemone",
                        &json!({"state": "photos", "images": images64, "questions": qs}).to_string());
    assert_eq!(s, 400, "{out}");
    assert!(out.contains("at most 512"), "{out}");
}

/// A side model that echoes what it was asked (see [`SideService`]).
struct Echo;

impl SideService for Echo {
    fn model_id(&self) -> &str {
        "asr"
    }

    fn chat(&self, request: &Value) -> Result<Value, ApiError> {
        match request["messages"][0]["content"].as_str() {
            Some("bad") => Err(ApiError::invalid("bad audio")),
            other => Ok(json!({"model": "asr", "heard": other})),
        }
    }
}

#[test]
fn side_model_answers_requests_that_name_it() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let cfg = Config { model_id: "m".into(), max_concurrency: 1, info: vec![] };
    let server = Server::with_side(cfg, Box::new(Scripted), vec![Arc::new(Echo)]);
    std::thread::spawn(move || server.serve(listener));

    // Named: the side model answers.
    let (status, body) = http(port, "POST", "/v1/chat/completions",
        r#"{"model":"asr","messages":[{"role":"user","content":"x"}]}"#);
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["heard"], "x");
    // Its errors keep their status.
    let (status, body) = http(port, "POST", "/v1/chat/completions",
        r#"{"model":"asr","messages":[{"role":"user","content":"bad"}]}"#);
    assert_eq!(status, 400);
    assert!(body.contains("bad audio"));
    // The id only inside a message is not a request to it: the chat engine answers.
    let (status, body) = http(port, "POST", "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"\"asr\""}]}"#);
    assert_eq!(status, 200);
    assert!(body.contains("hi"));
    // Listed with the chat model.
    let (_, body) = http(port, "GET", "/v1/models", "");
    let ids: Vec<String> = serde_json::from_str::<Value>(&body).unwrap()["data"]
        .as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect();
    assert_eq!(ids, ["m", "asr"]);
}

/// A side model whose engine has stopped.
struct Stopped;

impl SideService for Stopped {
    fn model_id(&self) -> &str {
        "asr"
    }

    fn chat(&self, _: &Value) -> Result<Value, ApiError> {
        Err(ApiError::internal("stopped"))
    }

    fn lost(&self) -> Option<String> {
        Some("engine stopped".into())
    }
}

#[test]
fn a_lost_side_model_fails_health() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let cfg = Config { model_id: "m".into(), max_concurrency: 1, info: vec![] };
    let server = Server::with_side(cfg, Box::new(Scripted), vec![Arc::new(Stopped)]);
    std::thread::spawn(move || server.serve(listener));
    let (status, body) = http(port, "GET", "/health", "");
    assert_eq!(status, 503);
    assert!(body.contains("asr: engine stopped"), "{body}");
}
