# Reserved slots

When all lanes are busy, a new request waits. A program that works in many small steps, such as an
agent, then waits before each step. With a reserved slot it keeps one lane for itself.

## Reserve

```bash
curl http://127.0.0.1:8010/v1/slots/reserve \
  -H "Content-Type: application/json" \
  -d '{"token": "session-42", "wait_timeout_s": 30}'
```

```json
{
  "token": "session-42",
  "lane": 0,
  "expires_at_ms": 1798749915787,
  "idle_timeout_s": 60.0,
  "renewed": false,
  "waited_ms": 0
}
```

- `token` is up to 128 letters, digits and `_ . : -`. Leave it out and the server makes one.
- `wait_timeout_s` is how long to wait for a free lane: 0 to 120, 30 by default.

## Use

Add the token to each request:

```python
client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=messages,
    extra_body={"slot_token": "session-42"},
)
```

System One accepts `slot_token` too. The slot stays reserved while you use it, and ends after 60
seconds without a request. The next request with the token then tries to reserve it again. If that
fails, it runs as a normal request.

## Release

```bash
curl http://127.0.0.1:8010/v1/slots/release \
  -H "Content-Type: application/json" -d '{"token": "session-42"}'
```

Release a slot as soon as you are done, so that others can use the lane.

## See who holds one

`GET /v1/slots` lists the reserved slots, and the most there can be: three quarters of the lanes,
rounded down. With 4 lanes that is 3. With one lane, nothing can be reserved.

## Errors

| Status and code | Meaning |
|---|---|
| 409 `no_slot` | No slot can be reserved |
| 504 `wait_timeout` | No lane became free in time |
| 404 `unknown_token` | On release: the token holds no slot |

A token only gives priority. It is not a password.
