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

const IMG_A: &str = "iVBORw0KGgoAAAA=";
const IMG_B: &str = "iVBORw0KGgoBBBB=";

impl ChatEngine for Reranking {
    fn architecture(&self) -> &str {
        "Reranking"
    }

    /// Stage 0: "no ..." descriptions are exclusions, "two ..." reasoning, the rest retrieval.
    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
        let user = req["messages"][1]["content"].as_str().unwrap_or_default();
        RERANK_SEEN.lock().unwrap().push(format!("generate {user}"));
        let desc = user.split("description:\n\"").nth(1).and_then(|r| r.split('"').next()).unwrap_or_default();
        let reply = if let Some(rest) = desc.strip_prefix("no ") {
            format!("EXCLUDE: {rest}")
        } else if desc.starts_with("two ") {
            "REASON".to_string()
        } else {
            "RETRIEVE".to_string()
        };
        emit(Delta::Content(reply));
        Ok(Outcome {
            finish_reason: "stop".into(),
            prompt_tokens: 30,
            cached_tokens: 0,
            completion_tokens: 3,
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

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        Scoring.score(queries)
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
    assert_eq!(a["similarities"], json!({"b": 0.9f32 as f64, "a": 0.1f32 as f64}), "{body}");
    assert_eq!(a["ranking"], json!([{"key": "b", "similarity": 0.9f32 as f64}]));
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
    assert_eq!(d["images"][0], json!({"type": "noul", "noul": 0.8f32 as f64}), "{body}");
    assert_eq!(d["images"][1]["noul"], 0.2f32 as f64);
    assert_eq!(v["answers"]["pick"]["choice"], "a");
    // Asking for the reranker where it does not judge is a 400.
    let mut bad = req.clone();
    bad["questions"]["pick"]["judge"] = "rerank".into();
    assert_eq!(http(port, "POST", "/v1/systemone", &bad.to_string()).0, 400);
    // ... and so is asking for it on a server without one.
    let plain = start(Box::new(Embedding));
    assert_eq!(http(plain, "POST", "/v1/systemone", &rank("rerank".into()).to_string()).0, 400);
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
    assert_eq!(sims.values().filter(|x| x.is_null()).count(), 6);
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
fn the_pipeline_verifies_the_reranker_top_with_the_chat_model() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls }));
    // Rank: the reranker orders, the chat model (Scoring: every candidate at level 0, irrelevant)
    // verifies ceil(1 * 1) = 1, the reranker's best; nothing passes, so the ranking is empty.
    let req = json!({"state": "the pump leaks", "questions": {"similar": {"type": "rank", "instructions": "?",
        "criteria": {"a": "valve stuck", "b": "pump seal leaking", "c": "door"},
        "judge": "rerank", "pipeline": {"k": 1, "verify": 1}}}});
    let (s, body) = http(port, "POST", "/v1/systemone", &req.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let a = &v["answers"]["similar"];
    assert_eq!(a["ranking"], json!([]), "{body}");
    assert!(a["similarities"]["b"].is_number() && a["similarities"]["a"].is_null(), "{body}");
    assert_eq!(a["rerank"]["b"], 0.9);
    assert_eq!(a["pipeline"], json!({"candidates": 3, "reranked": 3, "verified": 1, "relevant": 0, "k": 1}));
    // The reranker's three pairs and the verified candidate's branch.
    assert_eq!(v["usage"]["output_tokens"], 3 + 1, "{body}");

    // each_image: the chat model (P(true) ~ 0.95) verifies the reranker's best image.
    let images = |instructions: &str| {
        json!({"state": "photos", "images": [IMG_A, IMG_B], "questions": {"q": {"type": "noul",
            "instructions": instructions, "each_image": true, "judge": "rerank", "pipeline": {"k": 1, "verify": 1}}}})
    };
    let (s, body) = http(port, "POST", "/v1/systemone", &images("a dog").to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let q = &v["answers"]["q"];
    assert!(q["images"][0]["noul"].as_f64().unwrap_or_else(|| panic!("{body}")) > 0.9, "{body}");
    assert_eq!(q["images"][0]["rerank"], 0.8);
    assert_eq!(q["images"][1], json!({"type": "noul", "noul": null, "rerank": 0.2}));
    assert_eq!(q["pipeline"]["top"], json!([0]));
    assert_eq!(q["pipeline"]["stage0"]["class"], "retrieve");

    // An exclusion: judged for its positive form, which the reranker and the chat model see; the
    // reranker's bottom image (B) is verified and the chat model's P inverted: it shows dogs, so
    // it is not a match, and the top is empty rather than padded.
    RERANK_SEEN.lock().unwrap().clear();
    let (s, body) = http(port, "POST", "/v1/systemone", &images("no dogs").to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let q = &v["answers"]["q"];
    assert_eq!(q["pipeline"]["stage0"]["class"], "exclude", "{body}");
    assert_eq!(q["pipeline"]["stage0"]["positive"], "dogs");
    assert_eq!(q["pipeline"]["stage0"]["inverted"], true);
    assert!(q["images"][1]["noul"].as_f64().unwrap() < 0.1, "{body}");
    assert!(q["images"][0]["noul"].is_null(), "{body}");
    assert_eq!(q["pipeline"]["top"], json!([]));
    let seen = RERANK_SEEN.lock().unwrap().clone();
    assert!(seen.iter().any(|l| l == "rerank Does the image show dogs?"), "{seen:?}");

    // Reasoning verifies everything the reranker kept; stage 0 off skips the generation.
    let (_, body) = http(port, "POST", "/v1/systemone", &images("two dogs").to_string());
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["answers"]["q"]["pipeline"]["verified"], 2, "{body}");
    RERANK_SEEN.lock().unwrap().clear();
    let mut off = images("no dogs");
    off["questions"]["q"]["pipeline"]["understand"] = false.into();
    let (_, body) = http(port, "POST", "/v1/systemone", &off.to_string());
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["answers"]["q"]["pipeline"].get("stage0").is_none(), "{body}");
    assert!(!RERANK_SEEN.lock().unwrap().iter().any(|l| l.starts_with("generate")));
    // Bad pipeline fields are 400s.
    let mut bad = images("a dog");
    bad["questions"]["q"]["pipeline"]["verify"] = 0.5.into();
    assert_eq!(http(port, "POST", "/v1/systemone", &bad.to_string()).0, 400);
}
