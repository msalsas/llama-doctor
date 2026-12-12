# T12: dual auth headers

## 1. Scope

Some wrapper servers accept only `x-api-key` on diagnostic endpoints (`/metrics`, `/props`, `/slots`) and return 401 for `Authorization: Bearer`. When an API key is configured, `LlamaClient._headers()` sends both headers with the same key value. When no key is configured, it sends no auth headers. This changes the client auth contract pinned in T1-core.md.

Files touched (exhaustive):
- `src/llama_doctor/client.py`
- `tests/test_client.py`
- `README.md`
- `docs/contracts/T12-dual-auth-headers.md` (new)

## 2. Implementation

Replace `LlamaClient._headers` in `src/llama_doctor/client.py` (currently lines 162-166) with this exact method:

```python
    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key is not None:
            key = self._api_key.reveal()
            headers["Authorization"] = "Bearer " + key
            headers["x-api-key"] = key
        return headers
```

Header names stay inline literals. The file has no header-name constants, and two literals used once each do not justify adding them.

Make no other change to `client.py`. Do not add a comment, a docstring, or a new import.

## 3. Tests

Location: `tests/test_client.py`, in the existing TestCase class that contains `test_bearer_header_sent`. Use the existing `FakeLlamaServer`, `load_fixture`, `LlamaClient`, and `Secret` imports. Do not add imports, fixtures, or helpers.

Header-name casing: `urllib` applies `str.capitalize()` to header names, so `x-api-key` is recorded as `X-api-key`. Every new assertion on header names goes through a lowered copy of the recorded headers:

```python
lowered = {k.lower(): v for k, v in headers.items()}
```

### 3a. New test: both headers sent with a key

Insert directly after `test_bearer_header_sent`:

```python
    def test_both_auth_headers_sent(self):
        with FakeLlamaServer() as server:
            server.set_route("/metrics", 200, load_fixture("metrics_minimal.txt"))
            client = LlamaClient(server.url, api_key=Secret("k3y"))
            client.fetch_metrics()
            headers = server.requests[0][2]
            lowered = {k.lower(): v for k, v in headers.items()}
            self.assertEqual(lowered.get("authorization"), "Bearer k3y")
            self.assertEqual(lowered.get("x-api-key"), "k3y")
            self.assertEqual(lowered.get("accept"), "application/json")
```

### 3b. Extend the existing test: no auth headers without a key

Keep the name `test_no_auth_header_without_key`, because T1-core.md references it. Its final body:

```python
    def test_no_auth_header_without_key(self):
        with FakeLlamaServer() as server:
            server.set_route("/metrics", 200, load_fixture("metrics_minimal.txt"))
            client = LlamaClient(server.url)
            client.fetch_metrics()
            headers = server.requests[0][2]
            lowered = {k.lower(): v for k, v in headers.items()}
            self.assertNotIn("authorization", lowered)
            self.assertNotIn("x-api-key", lowered)
```

### 3c. Sentinel invariant

Add no new test. The existing `test_api_key_absent_from_errors` still covers the new header. `FetchError` is built from the response status and body, not from request headers, and that test already sends the sentinel key, which now travels in both headers.

### 3d. Casing robustness

Add no separate test. 3a and 3b compare header names through `lowered`, so they pass whatever casing the transport records.

### Existing tests that must pass with no edits

- `test_bearer_header_sent`. It reads `headers.get("Authorization")`, and urllib records `Authorization` unchanged under `capitalize()`.
- `test_api_key_absent_from_errors`
- Every other test in `tests/test_client.py`

## 4. Invariants

1. No secret in errors: the key value never appears in `str()` or `repr()` of `FetchError`.
2. No auth headers without a key: if `self._api_key is None`, neither `Authorization` nor `x-api-key` is sent.
3. `Accept: application/json` is always sent, unchanged.
4. Behavior against keyless servers (plain llama.cpp) is unchanged. The request headers are identical to the current ones.
5. With a key, both headers carry the same value, which comes from a single `reveal()` call.
6. Stdlib only, with no new dependencies or imports.

## 5. Docs

Edit `README.md` in one place only, the sentence at line 64. Find this anchor text:

> take it from an environment variable via `--api-key-env`:

Replace it with:

> take it from an environment variable via `--api-key-env` (sent as both `Authorization: Bearer` and `x-api-key`):

Keep the code example after it, the flag table, and every other part of the README unchanged.

## Requirements

1. Targeted tests pass:
   ```
   PYTHONPATH=src python3 -m unittest tests.test_client -v
   ```
   If that import path does not resolve in this repo, use this instead:
   ```
   PYTHONPATH=src python3 -m unittest discover -s tests -p test_client.py -v
   ```
2. The invariant check below, using a dummy key and no network call, prints exactly:
   ```
   PYTHONPATH=src python3 -c "from llama_doctor.client import LlamaClient; from llama_doctor.redact import Secret; print(LlamaClient('http://127.0.0.1:1', api_key=Secret('k'))._headers()); print(LlamaClient('http://127.0.0.1:1')._headers())"
   ```
   Expected output:
   ```
   {'Accept': 'application/json', 'Authorization': 'Bearer k', 'x-api-key': 'k'}
   {'Accept': 'application/json'}
   ```
3. The full suite and lint pass: `PYTHONPATH=src python3 -m unittest discover` and `ruff check src tests` both exit 0.
