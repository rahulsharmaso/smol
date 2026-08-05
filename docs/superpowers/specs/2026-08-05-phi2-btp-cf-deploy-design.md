# Deploy Phi-2 as a REST API on SAP BTP Cloud Foundry (Trial)

## Goal
Run Microsoft's Phi-2 (2.7B params) as a text-generation HTTP service on a SAP BTP trial
Cloud Foundry org, within the confirmed 4GB total CF memory quota, with no authentication.

## Constraints
- BTP trial org quota: `Cloud Foundry Runtime / APPLICATION_RUNTIME / MEMORY` = 4 units (GB) total.
- A single app instance must fit comfortably under that ceiling, leaving headroom for CF platform
  overhead — target 3072M (3GB) instance memory.
- No Docker: trial orgs do not have the `diego_docker` feature flag enabled (no platform-admin
  access to turn it on), so deployment must use the standard `python_buildpack`.
- No GPU: CF trial instances are CPU-only, so inference must run on CPU.
- No auth required (internal/testing use for now).
- No Hugging Face token available — the model must be pulled from a fully public repo.

## Model
`TheBloke/phi-2-GGUF`, file `phi-2.Q4_K_M.gguf` (~1.79GB, 4-bit quantization). Public, no
authentication needed. Downloaded at container startup rather than vendored into the build,
to keep the droplet/build small and the repo free of large binaries.

## Architecture
- **Runtime:** CF `python_buildpack`, 1 app, 1 instance, 1 Uvicorn worker (a second worker would
  double memory for no throughput benefit on CPU-bound inference).
- **Inference engine:** `llama-cpp-python` (installed from a prebuilt manylinux wheel — no
  on-container compilation), loading the GGUF file via mmap.
- **API layer:** FastAPI served by Uvicorn.

## API contract
- `POST /generate`
  - Request body: `{"prompt": string, "max_tokens": int = 128, "temperature": float = 0.7}`
  - `max_tokens` is server-capped at 256 regardless of the requested value, to bound latency and
    peak memory (KV cache grows with context length).
  - Response: `{"completion": string}`
  - `400` on missing/empty `prompt`.
  - `500` with an error message on inference failure.
- `GET /health`
  - Returns `200` only once the model has finished loading; used as the CF HTTP health check so
    CF doesn't route traffic to an instance that's still downloading/loading the model.

## Deployment configuration (`manifest.yml`)
- `memory: 3072M`
- `disk_quota: 2048M` (model file + Python dependencies)
- `instances: 1`
- `health-check-type: http`, `health-check-http-endpoint: /health`
- Generous health check `timeout` (~180s) to cover first-boot model download + load time
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

## Startup behavior
On boot, before accepting traffic:
1. Check if the GGUF file already exists on local (ephemeral) disk; if not, download it from
   Hugging Face.
2. Retry the download up to 3 times with backoff on failure; if it still fails, the process exits
   non-zero so CF restarts the instance rather than serving without a model.
3. Load the model into `llama_cpp.Llama` with a modest context window (e.g. `n_ctx=1024`) to keep
   KV cache memory bounded.
4. Mark `/health` as ready.

Because CF containers are ephemeral, this download+load happens on every restart/restage — this
is an accepted tradeoff for the trial environment (no persistent volume service in scope).

## Error handling
- Reject empty/missing prompts and non-numeric `max_tokens`/`temperature` with `400`.
- Cap `max_tokens` server-side regardless of client input.
- Catch inference exceptions and return `500` with a short error message (not a stack trace).
- Model download failure at startup crashes the process intentionally (fail loudly, let CF
  restart) rather than serving a broken instance.

## Testing plan
1. **Local smoke test:** run the FastAPI app locally with the same GGUF file and
   `llama-cpp-python` before pushing, to catch prompt formatting / API issues cheaply.
2. **Post-deploy verification:** after `cf push`, curl `/health`, then `/generate` with a sample
   prompt; confirm a reasonable completion is returned.
3. **Resource check:** review `cf logs --recent` for OOM kills or memory warnings; if the instance
   crashes on load, fall back to a smaller quantization (Q3_K or Q2_K) rather than raising memory
   further (already near the quota ceiling).
4. **Latency expectation:** CPU inference on a quantized 2.7B model is expected to take several
   seconds per response, not sub-second — this is normal and not a bug.

## Out of scope (for this iteration)
- Authentication (API key / XSUAA) — noted as a possible future addition, not built now.
- OpenAI-compatible API schema.
- Persistent model caching across restarts (would require a BTP storage service binding).
- Docker-based deployment (blocked by trial feature-flag limits).
