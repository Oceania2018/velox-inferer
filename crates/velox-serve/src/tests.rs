use super::*;

/// Emits "hi" then one tool call, with fixed accounting.
struct Scripted;

impl ChatEngine for Scripted {
    fn architecture(&self) -> &str {
        "Scripted"
    }

    fn generate(&self, _: &Value, emit: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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

    fn generate(&self, _: &Value, emit: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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
            "level": {"type": "score", "instructions": "?", "criteria": ["low", "high"]},
        },
    });
    let (s, body) = http(port, "POST", "/v1/systemone", &req.to_string());
    assert_eq!(s, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["model"], "m");
    assert_eq!(v["answers"]["pick"]["choice"], "a");
    assert_eq!(v["answers"]["level"]["type"], "score");
    assert_eq!(
        v["usage"],
        json!({"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 2})
    );
    // ninfer's rank extension is not accepted.
    let rank = json!({"state": "s", "questions": {"similar": {"type": "rank", "instructions": "?",
                      "criteria": {"x": "1", "y": "2"}}}});
    let (s, body) = http(port, "POST", "/v1/systemone", &rank.to_string());
    assert_eq!(s, 400, "{body}");
    assert!(body.contains("rank is not supported"), "{body}");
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

    fn generate(&self, req: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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
fn the_request_prefilter_keeps_the_nearest_score_questions() {
    let port = start(Box::new(Embedding));
    let q = |text: &str| json!({"type": "score", "instructions": text, "criteria": ["unrelated", "same problem"]});
    let body = |pre: Value| {
        json!({"state": "the pump leaks", "prefilter": pre, "questions": {
            "a": q("pump seal leaking"), "b": q("valve stuck"), "c": q("pump motor noisy"), "d": q("door")}})
    };
    let (s, out) = http(port, "POST", "/v1/systemone", &body(json!({"top_k": 2, "query": "pump"})).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let a = &v["answers"];
    // The two pump questions are judged (by the chat model here); the others are skipped.
    assert!(a["a"]["score"].is_number() && a["c"]["score"].is_number(), "{out}");
    assert_eq!(a["b"]["skipped"], "prefilter", "{out}");
    assert_eq!(a["d"]["skipped"], "prefilter");
    assert_eq!(a["a"]["coarse"]["rank"], 0);
    assert_eq!(a["c"]["coarse"]["rank"], 1);
    assert!(a["b"]["coarse"]["score"].is_number());
    assert_eq!(v["prefilter"]["judged"], 2);
    assert_eq!(v["prefilter"]["candidates"], 4);
    assert_eq!(v["usage"]["output_tokens"], 2);
    // A floor keeps fewer.
    let (s, out) = http(port, "POST", "/v1/systemone", &body(json!({"top_k": 4, "query": "pump", "min_score": 0.5})).to_string());
    assert_eq!(s, 200, "{out}");
    assert_eq!(serde_json::from_str::<Value>(&out).unwrap()["prefilter"]["judged"], 2);
    // Without an embedding model every question is judged and the response says so.
    let (s, out) = http(start(Box::new(Scoring)), "POST", "/v1/systemone", &body(json!({"top_k": 1})).to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["prefilter"], "unavailable");
    assert_eq!(v["usage"]["output_tokens"], 4);
    // Out of range, on a request with images, or on a single question: 400.
    for bad in [json!({"top_k": 65}), json!({"top_k": 0}), json!({"top_k": 2, "max_num_patches": 256})] {
        assert_eq!(http(port, "POST", "/v1/systemone", &body(bad.clone()).to_string()).0, 400, "{bad}");
    }
    let mut with_images = body(json!({"top_k": 1}));
    with_images["images"] = json!([IMG_A]);
    assert_eq!(http(port, "POST", "/v1/systemone", &with_images.to_string()).0, 400);
    let mut on_question = body(Value::Null);
    on_question["questions"]["a"]["prefilter"] = json!({"top_k": 1});
    assert_eq!(http(port, "POST", "/v1/systemone", &on_question.to_string()).0, 400);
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
    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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
fn the_reranker_judges_each_image_noul() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls: calls.clone() }));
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
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn the_pipeline_routes_by_the_understood_description() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(Reranking { calls }));
    let seen = || RERANK_SEEN.lock().unwrap().clone();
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

    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta), cancelled: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
        self.0.generate(req, emit, cancelled)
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

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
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

#[test]
fn text_score_questions_can_ask_for_the_text_reranker() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(TextReranking { calls: calls.clone() }));
    let q = |text: &str, judge: Value| {
        json!({"type": "score", "instructions": text, "criteria": ["no", "partly", "yes"], "judge": judge})
    };
    let body = json!({"state": "the pump leaks", "questions": {
        "a": q("pump seal leaking", "rerank".into()), "b": q("valve stuck", "rerank".into()),
        "c": q("pump motor", Value::Null), "pick": {"type": "choice", "instructions": "?", "criteria": {"x": null, "y": null}}}});
    let (s, out) = http(port, "POST", "/v1/systemone", &body.to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let a = &v["answers"];
    // One reranker call for both rerank questions: P = 0.9 and 0.299, scaled to the 3 levels.
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(a["a"]["judge"], "rerank", "{out}");
    assert!((a["a"]["score"].as_f64().unwrap() - 1.8).abs() < 1e-5, "{out}");
    assert!((a["a"]["probabilities"]["1"].as_f64().unwrap() - 0.2).abs() < 1e-5);
    assert!((a["a"]["probabilities"]["2"].as_f64().unwrap() - 0.8).abs() < 1e-5);
    assert_eq!(a["a"]["legend"]["2"], "yes");
    assert!((a["b"]["score"].as_f64().unwrap() - 0.598).abs() < 1e-5, "{out}");
    // Without "judge" (VELOX_TEXT_JUDGE unset) and for other types: the chat model.
    assert!(a["c"].get("judge").is_none(), "{out}");
    assert_eq!(a["pick"]["type"], "choice");
    // Reranker tokens and pairs count with the chat model's.
    assert_eq!(v["usage"]["output_tokens"], 2 + 2, "{out}");
    // A request-level prefilter cuts before the reranker: only "a" is left to judge.
    let mut pre = body.clone();
    pre["prefilter"] = json!({"top_k": 1, "query": "pump seal"});
    pre["questions"].as_object_mut().unwrap().remove("c");
    let before = calls.load(std::sync::atomic::Ordering::SeqCst);
    let (s, out) = http(port, "POST", "/v1/systemone", &pre.to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    // The text reranker cuts too, although this engine has an embedding model; then it judges.
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before + 2, "{out}");
    assert_eq!(v["prefilter"]["model"], "toy-text-rerank", "{out}");
    assert_eq!(v["prefilter"]["score"], "probability", "{out}");
    assert!((v["answers"]["a"]["coarse"]["score"].as_f64().unwrap() - 0.9).abs() < 1e-4, "{out}");
    assert_eq!(v["answers"]["a"]["judge"], "rerank", "{out}");
    assert_eq!(v["answers"]["b"]["skipped"], "prefilter");
    // A score question over images cannot ask for it; a server without it has the chat model
    // answer, and the answer says so.
    let mut images = body.clone();
    images["images"] = json!([IMG_A]);
    assert_eq!(http(port, "POST", "/v1/systemone", &images.to_string()).0, 400);
    let (s, out) = http(start(Box::new(Scoring)), "POST", "/v1/systemone", &body.to_string());
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["answers"]["a"]["judge"], "chat", "{out}");
    assert!(v["answers"]["c"].get("judge").is_none(), "{out}");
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

/// A side model that reads "text".
struct Reader;

impl SideService for Reader {
    fn model_id(&self) -> &str {
        "ocr"
    }

    fn chat(&self, _request: &Value) -> Result<Value, ApiError> {
        Err(ApiError::invalid("reads images"))
    }

    fn ocr_form(&self, _content_type: &str, _body: &[u8], single: bool) -> Option<(u16, Value)> {
        Some((200, json!({"single": single})))
    }

    fn ocr(&self, request: &[u8]) -> Option<(u16, Value)> {
        Some(match request {
            b"{}" => (422, json!({"detail": "no image"})),
            _ => (200, json!({"results": [[]], "image_count": 1})),
        })
    }
}

#[test]
fn ocr_requests_go_to_the_side_model_that_reads() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let cfg = Config { model_id: "m".into(), max_concurrency: 1, info: vec![] };
    let server = Server::with_side(cfg, Box::new(Scripted), vec![Arc::new(Echo), Arc::new(Reader)]);
    std::thread::spawn(move || server.serve(listener));

    let (status, body) = http(port, "POST", "/ocr/recognize/json", r#"{"image":"x"}"#);
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["image_count"], 1);
    let (status, body) = http(port, "POST", "/ocr/recognize/json", "{}");
    assert_eq!(status, 422);
    assert!(body.contains("detail"));
    for (path, single) in [("/ocr/recognize/upload", true), ("/ocr/recognize", false)] {
        let (status, body) = http(port, "POST", path, "");
        assert_eq!(status, 200);
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["single"], single);
    }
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

#[test]
fn fg_clip_serves_no_embeddings() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(NoReranker(Reranking { calls }, 0)));
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAA="}});
    // The engine's own embedding model reads text only.
    for (body, want) in [
        (json!({"input": [image]}), 400),
        (json!({"input": "a boiler", "model": "fg-clip2"}), 404),
        (json!({"input": "a boiler"}), 200),
    ] {
        let (status, out) = http(port, "POST", "/v1/embeddings", &body.to_string());
        assert_eq!(status, want, "{out}");
    }
}

/// Only the multimodal embedding model beside the chat model: a text or image embeds as
/// `[1, 0]`, or `[0, 1]` when the text names a valve.
struct OnlyMultimodal;

impl ChatEngine for OnlyMultimodal {
    fn architecture(&self) -> &str {
        "OnlyMultimodal"
    }

    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta), cancelled: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
        Scoring.generate(req, emit, cancelled)
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        Scoring.score(queries)
    }

    fn multimodal(&self) -> Option<MultimodalInfo<'_>> {
        Some(MultimodalInfo { id: "toy-mm", max_image_tokens: 256 })
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
        _instruction: &str,
        max_image_tokens: usize,
        _truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        let embeddings = inputs
            .iter()
            .map(|i| match i {
                MultimodalInput::Text(t) if t.contains("valve") => vec![0.0, 1.0],
                _ => vec![1.0, 0.0],
            })
            .collect();
        Ok(EmbedOutcome {
            embeddings,
            tokens: inputs
                .iter()
                .map(|i| if matches!(i, MultimodalInput::Image(_)) { max_image_tokens } else { 4 })
                .collect(),
            truncated: vec![false; inputs.len()],
            tokenize_ms: 0.0,
            model_ms: 0.0,
        })
    }

    fn relevance(&self) -> bool {
        true
    }

    fn coarse_is_multimodal(&self) -> bool {
        true
    }

    fn relevance_coarse(&self, queries: &[&str], images: &[&[u8]], n: usize) -> Result<CoarseOutcome, ApiError> {
        Ok(CoarseOutcome {
            logits: queries.iter().map(|_| (0..images.len()).map(|i| 0.5 - 0.01 * i as f32).collect()).collect(),
            query_tokens: vec![n; queries.len()],
            query_truncated: vec![false; queries.len()],
            ..Default::default()
        })
    }
}

#[test]
fn embeddings_go_to_the_multimodal_model() {
    let port = start(Box::new(OnlyMultimodal));
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAA="}});
    let post = |b: Value| http(port, "POST", "/v1/embeddings", &b.to_string());
    let (status, body) = post(json!({"input": [image, "a valve"], "max_image_tokens": 64}));
    assert_eq!(status, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["model"], "toy-mm");
    assert_eq!(v["data"][1]["embedding"], json!([0.0, 1.0]));
    // Without max_image_tokens an image gets 64; a request may ask up to the server's cap.
    for (asked, got) in [(None, 64), (Some(256), 256)] {
        let mut body = json!({"input": [image]});
        if let Some(n) = asked {
            body["max_image_tokens"] = n.into();
        }
        let (_, body) = post(body);
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["usage"]["prompt_tokens"], got, "{body}");
    }
    assert_eq!(post(json!({"input": "a", "model": "toy-mm", "dimensions": 1})).0, 200);
    assert_eq!(post(json!({"input": "a", "model": "fg-clip2"})).0, 404);
    assert_eq!(post(json!({"input": "a", "max_image_tokens": 32})).0, 400);
    assert_eq!(post(json!({"input": "a", "max_image_tokens": 257})).0, 400);
    let remote = json!({"type": "image_url", "image_url": {"url": "http://example.com/a.png"}});
    assert_eq!(post(json!({"input": remote})).0, 400);
    assert_eq!(post(json!({"input": [[1, 2]]})).0, 400);
}

/// FG-CLIP ([`NoReranker`]) and the multimodal model together.
struct ClipAndMultimodal(NoReranker);

impl ChatEngine for ClipAndMultimodal {
    fn architecture(&self) -> &str {
        "ClipAndMultimodal"
    }

    fn generate(&self, req: &Value, emit: &mut dyn FnMut(Delta), cancelled: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
        self.0.generate(req, emit, cancelled)
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        self.0.score(queries)
    }

    fn relevance(&self) -> bool {
        true
    }

    fn relevance_coarse(&self, queries: &[&str], images: &[&[u8]], n: usize) -> Result<CoarseOutcome, ApiError> {
        self.0.relevance_coarse(queries, images, n)
    }

    fn multimodal(&self) -> Option<MultimodalInfo<'_>> {
        OnlyMultimodal.multimodal().map(|m| MultimodalInfo { id: "toy-mm", ..m })
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
        instruction: &str,
        max_image_tokens: usize,
        truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        OnlyMultimodal.embed_multimodal(inputs, instruction, max_image_tokens, truncate)
    }
}

#[test]
fn with_both_models_fgclip_orders_images_and_the_multimodal_one_judges_texts() {
    let _serial = SEEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let port = start(Box::new(ClipAndMultimodal(NoReranker(Reranking { calls }, 0))));
    let ask = |b: Value| -> Value {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str(&out).unwrap()
    };
    // FG-CLIP's logits are no cosines: they must not reach the multimodal model's calibration.
    let images: Vec<String> = (0..40).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let v = ask(json!({"state": "photos", "images": images, "questions": {"q":
        {"type": "noul", "instructions": "a dog", "each_image": true, "judge": "rerank"}}}));
    assert_eq!(v["answers"]["q"]["pipeline"]["mode"], "clip27", "{v}");
    let v = ask(json!({"state": "a leak", "questions": {"q":
        {"type": "score", "instructions": "a leak", "criteria": ["no", "yes"], "judge": "rerank"}}}));
    assert_eq!(v["usage"]["output_tokens"], 1, "{v}");
    assert_eq!(v["answers"]["q"]["judge"], "rerank", "{v}");
    // Unnamed embeddings are the multimodal model's, images too: one space for both.
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}});
    for input in [json!("a dog"), json!([image]), json!([image, "a dog"])] {
        let (s, out) = http(port, "POST", "/v1/embeddings", &json!({"input": input}).to_string());
        assert_eq!(s, 200, "{out}");
        assert_eq!(serde_json::from_str::<Value>(&out).unwrap()["model"], "toy-mm", "{out}");
    }
    for input in [json!("a dog"), json!([image])] {
        let (s, out) = http(port, "POST", "/v1/embeddings", &json!({"input": input, "model": "fg-clip2"}).to_string());
        assert_eq!(s, 404, "{out}");
    }
}

#[test]
fn pipeline_anchor_opts_an_image_question_into_the_chat_model_route() {
    let port = start(Box::new(OnlyMultimodal));
    let images: Vec<String> = (0..20).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let post = |q: Value| http(port, "POST", "/v1/systemone", &json!({"state": "photos", "images": images, "questions": {"q": q}}).to_string());
    let ask = |judge: Option<&str>, pipeline: Value| -> Value {
        let mut q = json!({"type": "noul", "instructions": "a dog", "each_image": true, "pipeline": pipeline});
        if let Some(j) = judge {
            q["judge"] = j.into();
        }
        let (s, out) = post(q);
        assert_eq!(s, 200, "{out}");
        serde_json::from_str(&out).unwrap()
    };
    // Without the opt-in each judge is what it was: WeMM alone, or the chat model on every image.
    for judge in [Some("rerank"), None] {
        let v = ask(judge, json!({}));
        assert_eq!(v["answers"]["q"]["judge"], "rerank", "{v}");
        assert!(v["answers"]["q"].get("pipeline").is_none(), "{v}");
    }
    let v = ask(Some("chat"), json!({"anchor": false}));
    assert!(v["answers"]["q"].get("pipeline").is_none(), "{v}");
    assert_eq!(v["usage"]["output_tokens"], 20, "{v}");
    // With it, whatever the judge: stage 0, then the chat model on the coarse model's best only.
    for judge in [Some("rerank"), Some("chat"), None] {
        let v = ask(judge, json!({"anchor": true}));
        let p = &v["answers"]["q"]["pipeline"];
        assert_eq!(p["mode"], "clip27", "{v}");
        let judged = if p["stage0"]["class"] == "retrieve" { 2 } else { 16 };
        assert_eq!(p["verified"].as_u64().unwrap_or(p["judged_ranks"].as_array().unwrap().len() as u64), judged, "{v}");
        assert_eq!(v["usage"]["output_tokens"], judged, "{v}");
    }
    let (s, out) = post(json!({"type": "score", "instructions": "a dog", "criteria": ["no", "yes"], "each_image": true,
                               "pipeline": {"anchor": true}}));
    assert_eq!(s, 400, "{out}");
    let (s, out) = post(json!({"type": "noul", "instructions": "a dog", "each_image": true, "pipeline": {"anchor": 1}}));
    assert_eq!(s, 400, "{out}");
}

#[test]
fn system_one_runs_on_the_multimodal_model_alone() {
    let port = start(Box::new(OnlyMultimodal));
    let post = |b: Value| {
        let (s, out) = http(port, "POST", "/v1/systemone", &b.to_string());
        assert_eq!(s, 200, "{out}");
        serde_json::from_str::<Value>(&out).unwrap()
    };
    let score = |text: &str, judge: Option<&str>| {
        let mut q = json!({"type": "score", "instructions": text, "criteria": ["no", "yes"]});
        if let Some(j) = judge {
            q["judge"] = j.into();
        }
        q
    };
    // The prefilter keeps the two valve questions; the embedding model judges one asked by name
    // and one left to the default, and "chat" stays on the chat model.
    let v = post(json!({"state": "a valve", "prefilter": {"top_k": 3, "query": "a valve"},
                        "questions": {"a": score("pump", Some("rerank")), "b": score("valve", Some("rerank")),
                                      "c": score("valve 2", None), "d": score("valve 3", Some("chat"))}}));
    assert_eq!(v["answers"]["a"]["skipped"], "prefilter", "{v}");
    let p = crate::judge::text_calibration().probability(1.0);
    for name in ["b", "c"] {
        assert_eq!(v["answers"][name]["judge"], "rerank", "{v}");
        assert!((v["answers"][name]["score"].as_f64().unwrap() - p).abs() < 1e-9, "{v}");
    }
    assert_ne!(v["answers"]["d"]["judge"], "rerank", "{v}");
    assert!(v["answers"]["d"]["score"].is_number(), "{v}");

    // Every image, whatever its number, and whatever the description asks for.
    let images: Vec<String> = (0..20).map(|i| format!("iVBORw0KGgo{i:03}A=")).collect();
    let calibration = crate::judge::image_calibration();
    for judge in [Some("rerank"), None] {
        let mut q = json!({"type": "noul", "instructions": "a photo without a dog", "each_image": true});
        if let Some(j) = judge {
            q["judge"] = j.into();
        }
        let v = post(json!({"state": "photos", "images": images, "questions": {"q": q}}));
        assert_eq!(v["answers"]["q"]["judge"], "rerank", "{v}");
        for i in [0, 19] {
            let p = calibration.probability(f64::from(0.5 - 0.01 * i as f32));
            let a = &v["answers"]["q"]["images"][i];
            assert_eq!(a["judge"], "rerank", "{v}");
            assert!((a["noul"].as_f64().unwrap() - p).abs() < 1e-9, "{v}");
        }
        // The mock's query tokens are the patches it was asked for.
        assert_eq!(v["usage"]["input_tokens"], 256, "{v}");
    }

    // prefilter.max_num_patches sets the budget. An explicit prefilter.query is the description,
    // so the prefilter's comparison answers the judge; without one the images are compared again,
    // with the instructions.
    for (query, judged) in [(Some("a dog"), 0), (None, 1024)] {
        let mut prefilter = json!({"top_k": 20, "max_num_patches": 1024});
        if let Some(q) = query {
            prefilter["query"] = q.into();
        }
        let v = post(json!({"state": "photos", "images": images, "questions": {"q": {
            "type": "noul", "instructions": "a dog", "each_image": true, "prefilter": prefilter}}}));
        assert_eq!(v["usage"]["input_tokens"], judged, "{v}");
        let p = calibration.probability(0.5);
        assert!((v["answers"]["q"]["images"][0]["noul"].as_f64().unwrap() - p).abs() < 1e-9, "{v}");
    }
}

struct Matching;

impl ChatEngine for Matching {
    fn architecture(&self) -> &str {
        "Matching"
    }

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta), _: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented("matching only"))
    }

    fn matcher(&self) -> Option<&str> {
        Some("toy-match")
    }

    fn match_images(&self, images: &[&[u8]], pairs: &[(usize, usize)], max_points: usize) -> Result<MatchOutcome, ApiError> {
        Ok(MatchOutcome {
            sizes: images.iter().map(|b| (b.len(), 1)).collect(),
            points: pairs.iter().map(|&(i, j)| vec![[i as f32, 0.126, j as f32, 1.0]; max_points]).collect(),
            ..Default::default()
        })
    }
}

#[test]
fn image_match_checks_the_request_and_answers_per_pair() {
    let port = start(Box::new(Matching));
    let post = |body: Value| http(port, "POST", "/v1/image-match", &body.to_string());
    let images = json!(["data:image/jpeg;base64,AAAA", "data:image/jpeg;base64,AAAAAAAA"]);
    let (s, out) = post(json!({"images": images, "pairs": [[0, 1], [1, 0]], "max_points": 2}));
    assert_eq!(s, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["model"], "toy-match");
    assert_eq!(v["images"][1], json!({"width": 6, "height": 1}));
    assert_eq!(v["data"][1], json!({"pair": [1, 0], "points": [[1.0, 0.13, 0.0, 1.0], [1.0, 0.13, 0.0, 1.0]]}));
    for bad in [
        json!({"pairs": [[0, 1]]}),
        json!({"images": images}),
        json!({"images": images, "pairs": [[0, 2]]}),
        json!({"images": images, "pairs": [[0, 1, 1]]}),
        json!({"images": images, "pairs": [[0, 1]], "max_points": 0}),
    ] {
        assert_eq!(post(bad.clone()).0, 400, "{bad}");
    }
    assert_eq!(http(port, "GET", "/v1/image-match", "").0, 405);
    // No model: no route.
    assert_eq!(http(start(Box::new(Embedding)), "POST", "/v1/image-match", "{}").0, 404);
}

/// Generates until its client leaves, or for `0`: then it answers "done".
struct Long(Duration);

impl ChatEngine for Long {
    fn architecture(&self) -> &str {
        "Long"
    }

    fn generate(
        &self,
        req: &Value,
        emit: &mut dyn FnMut(Delta),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Outcome, ApiError> {
        let t = Instant::now();
        while t.elapsed() < self.0 {
            if cancelled() {
                return Err(ApiError::cancelled());
            }
            if req["stream"] == true {
                emit(Delta::Content("x".into()));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Scripted.generate(req, emit, cancelled)
    }
}

/// Sends a chat request and returns the open connection, its answer unread.
fn open_chat(port: u16, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s
}

/// The value of an unlabelled metric.
fn metric(port: u16, name: &str) -> u64 {
    let (_, text) = http(port, "GET", "/metrics", "");
    let line = text.lines().find_map(|l| l.strip_prefix(&format!("{name} ")));
    line.unwrap().parse().unwrap()
}

fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < Duration::from_secs(5), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

const ASK: &str = r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
const ASK_STREAM: &str = r#"{"model":"m","messages":[{"role":"user","content":"x"}],"stream":true}"#;

/// More clients than lanes leave: the running requests stop and the queued ones never start,
/// so a new one is answered at once.
#[test]
fn a_disconnect_cancels_running_and_queued_requests() {
    let port = start(Box::new(Long(Duration::from_secs(60))));
    let mut clients: Vec<_> = [ASK, ASK_STREAM, ASK, ASK, ASK].iter().map(|b| open_chat(port, b)).collect();
    wait_for("three lanes busy, two waiting", || metric(port, "velox_queue_depth") == 2);
    assert_eq!(metric(port, "velox_requests_cancelled_total"), 0);
    clients.clear();
    wait_for("all five cancelled", || metric(port, "velox_requests_cancelled_total") == 5);
    assert_eq!(metric(port, "velox_queue_depth"), 0);
    assert_eq!(metric(port, "velox_request_errors_total"), 0);
}

/// A client that waits gets its whole answer, also when it sent bytes past its request.
#[test]
fn a_waiting_client_is_not_cancelled() {
    let port = start(Box::new(Long(Duration::from_millis(300))));
    for body in [ASK, ASK_STREAM] {
        let mut s = open_chat(port, body);
        s.write_all(b"\r\n").unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 200") && out.contains("click"), "{out}");
    }
    assert_eq!(metric(port, "velox_requests_cancelled_total"), 0);
}

#[test]
fn models_status_lists_loaded_models() {
    let change = residency::load(None);
    residency::loaded("status-test", "ocr", 80, 0, change, None);
    let port = start(Box::new(Scripted));
    let (status, body) = http(port, "GET", "/v1/models/status", "");
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["chat_model"], "m");
    assert_eq!(v["lanes"], json!({"total": 3, "busy": 0, "queued": 0}));
    assert!(v["device_memory"].is_null());
    let m = v["models"].as_array().unwrap().iter().find(|m| m["id"] == "status-test").unwrap();
    assert_eq!((m["state"].as_str(), m["device_bytes"].as_u64()), (Some("device"), Some(80)));
    assert_eq!(m["events"][0]["event"], "loaded");
    assert_eq!(http(port, "POST", "/v1/models/status", "{}").0, 405);
}
