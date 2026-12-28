# LLM Gateway

One API in front of several LLM providers. Applications send chat requests to the gateway with their own key, and it handles provider failures, usage limits, caching and monitoring.

Built with FastAPI, Redis and SQLAlchemy. It uses [Groq](https://groq.com) first and falls back to [OpenRouter](https://openrouter.ai).

**[Try the live demo](https://llm-gateway-router-production.up.railway.app)**: send a prompt, then simulate a Groq outage and watch the gateway switch to OpenRouter. It runs on a free plan, so the first visit may take a moment to load.

## Features

- **Fallback:** if a model fails, the request moves to the next model, then to the next provider.
- **Streaming:** answers can be sent as they are written, with the same fallback, quotas and caching.
- **Retries:** temporary failures are retried with increasing delays, following `Retry-After` when it is short.
- **Circuit breakers:** a provider that keeps failing is skipped for a while instead of slowing every request.
- **API clients:** each client has its own key, request limit and monthly token quota. Only a hash of the key is stored.
- **Caching:** a client's repeated requests are answered from Redis for 5 minutes, without using its token quota.
- **Monitoring:** logs carry a request ID, and `/metrics` provides Prometheus totals.

## Quick start with Docker

This starts the gateway and Redis together. You need Docker and an API key for Groq, OpenRouter or both.

1. Create your settings file, then add at least one provider key to it:

   ```bash
   cp .env.example .env
   ```

2. Start everything, with the [demo page](#demo-page) turned on:

   ```bash
   DEMO_MODE=true docker compose up --build
   ```

3. In another terminal, create an API client and copy its key:

   ```bash
   docker compose exec gateway python -m scripts.create_api_client --name demo --requests-per-minute 60
   ```

Open `http://localhost:8000/demo` and enter the key. If port 8000 is taken, set another with `GATEWAY_PORT=8080`.

Clients and usage are kept in a Docker volume, so they survive restarts. `docker compose down` stops everything, and `docker compose down -v` also deletes that data.

## Setup without Docker

You need **Python 3.14 or newer**, a running Redis server, and an API key for Groq, OpenRouter or both.

1. Install the dependencies, from the project folder:

   ```bash
   python3.14 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create your settings file, then add at least one provider key to it:

   ```bash
   cp .env.example .env
   ```

3. Create the database:

   ```bash
   alembic upgrade head
   ```

4. Create an API client. Its key is shown only once, so copy it:

   ```bash
   python -m scripts.create_api_client --name my-app
   ```

5. Start the gateway:

   ```bash
   uvicorn main:app
   ```

It runs at `http://localhost:8000`, with interactive API docs at `/docs`. If a setting is wrong, or Redis or the database isn't ready, it stops with a message saying what to fix.

## Using the API

Put the client's key in the `X-Gateway-Key` header:

```bash
export GATEWAY_KEY="gw_..."
```

### Chat

```bash
curl -i http://localhost:8000/v1/chat/completions \
  -H "X-Gateway-Key: $GATEWAY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "balanced", "messages": [{"role": "user", "content": "Name one planet"}]}'
```

```json
{
  "id": "chatcmpl-5f8995c6-138d-414e-ac23-b5d452d85cef",
  "object": "chat.completion",
  "created": 1798477930,
  "model": "openai/gpt-oss-120b",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Mars."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 74, "completion_tokens": 47, "total_tokens": 121}
}
```

`model` is a gateway route rather than a provider's model name. The response shows which model answered.

| Route | Models tried, in order |
|---|---|
| `balanced` | `GROQ_MODEL`, `GROQ_FALLBACK_MODEL`, then OpenRouter |
| `openrouter-free` | `OPENROUTER_MODEL`, by default a random free model |

Providers without a key are left out. You can also send `temperature` (0 to 2, default 0.7) and `max_completion_tokens`.

Successful chat responses include `X-Cache-Status` (`HIT` or `MISS`). Responses also carry an `X-Request-ID`, which you can search for in the logs.

### Streaming

Add `"stream": true` to receive the answer as it is written, in the same event format as OpenAI's API:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "X-Gateway-Key: $GATEWAY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "balanced", "stream": true, "messages": [{"role": "user", "content": "Write a short poem"}]}'
```

The stream ends with `data: [DONE]`. If the provider fails halfway, it ends with an event containing `error` instead, and the text so far is incomplete. Failures before the first text are normal HTTP errors.

To also get token counts, send `"stream_options": {"include_usage": true}`. They arrive just before `[DONE]`, if the provider reported them.

### Other endpoints

| Endpoint | Purpose | Needs a key |
|---|---|---|
| `GET /v1/models` | Available routes | Yes |
| `GET /v1/usage` | This month's requests, tokens and remaining quota | Yes |
| `GET /health` | Whether the API is running | No |
| `GET /metrics` | Prometheus metrics | Only `METRICS_TOKEN`, if set |

### Errors

| Status | Meaning |
|---|---|
| 400 | Unknown route in `model` |
| 401 | Missing, unknown or deactivated key |
| 422 | Invalid request body |
| 429 | Request limit or monthly quota reached, or the client's previous request is still running |
| 502 | The provider failed, rejected the request or sent an unusable answer |
| 503 | Redis or the database is unavailable, or every provider's circuit breaker is open |
| 504 | The provider took too long |

## Demo page

The gateway includes a page that shows which models each request tried, how long the answer took and how many tokens it used. It also has a switch that simulates a Groq outage, so you can watch the fallback happen.

Create a client for it, then start the gateway in demo mode:

```bash
python -m scripts.create_api_client --name demo --requests-per-minute 60
DEMO_MODE=true uvicorn main:app
```

Open `http://localhost:8000/demo` and enter the client's key. The outage switch needs `OPENROUTER_API_KEY`. After three simulated outages in a row, Groq's circuit breaker opens and Groq is skipped for 15 seconds. Each client has its own breakers during a simulated outage, so nobody else is affected.

### Public demo

With `DEMO_MODE=public`, visitors press a button instead of entering a key. Each gets a limited client, and shares your provider quotas within these limits:

| Limit | Amount |
|---|---|
| New prompts from one address | 20 a day |
| New visitors from one address | 10 an hour |
| Prompts from everyone together | 80 a day |
| Simulated outages from everyone together | 15 a day |
| New visitors in total | 200 a day |
| Prompt and answer length | 1,000 characters and 1,500 tokens |

Repeated prompts answered from the cache don't count. The totals reset at midnight UTC, and are kept in the database so that they survive a restart. They suit the free plans of Groq and OpenRouter, and can be changed in `visitors.py`. Clients you create yourself aren't affected by them.

Behind a proxy, set `CLIENT_IP_HEADER` to the header holding the visitor's address, such as `X-Real-IP`. Without it, all visitors share one address's allowance.

## Deploying to Railway

The public demo fits [Railway](https://railway.com)'s free plan, with two services in one project:

1. **Redis:** a service from the image `redis:8-alpine`, named `redis`, with this start command. It closes idle connections, so that both services can go to sleep:

   ```bash
   redis-server --timeout 60
   ```

2. **Gateway:** a service from this repository, with a volume mounted at `/data`, a public domain, and these variables:

   | Variable | Value |
   |---|---|
   | `GROQ_API_KEY`, `OPENROUTER_API_KEY` | Your keys |
   | `GROQ_MODEL`, `GROQ_FALLBACK_MODEL` | As in `.env.example` |
   | `REDIS_URL` | `redis://redis.railway.internal:6379/0` |
   | `DEMO_MODE` | `public` |
   | `CLIENT_IP_HEADER` | `X-Real-IP` |
   | `METRICS_TOKEN` | A long random value |
   | `RAILWAY_RUN_UID` | `0` |

`RAILWAY_RUN_UID` lets the container prepare the volume, which belongs to root. It then gives up root access before starting the gateway. Don't give Redis a public address, because it has no password.

Free services sleep when idle, so the first visit takes longer. Redis forgets its data when it sleeps, which clears cached answers and the limits per address, but not the daily totals.

## Managing clients

```bash
# Create a client with its own limits (defaults: 100,000 tokens and 5 requests)
python -m scripts.create_api_client --name my-app --monthly-token-limit 500000 --requests-per-minute 30

# Deactivate or reactivate a client by ID
python -m scripts.set_client_status 1 inactive
python -m scripts.set_client_status 1 active
```

Quotas follow calendar months in UTC.

## Configuration

Settings come from environment variables or `.env`. Environment variables win if both are set.

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | One provider key is required | Enables Groq |
| `OPENROUTER_API_KEY` | One provider key is required | Enables OpenRouter |
| `GROQ_MODEL` | With Groq, unless a fallback is set | First Groq model |
| `GROQ_FALLBACK_MODEL` | No | Second Groq model |
| `OPENROUTER_MODEL` | No | Defaults to `openrouter/free`, which picks a free model at random. Models without `:free` in their ID cost money |
| `REDIS_URL` | No | Defaults to `redis://localhost:6379/0` |
| `DATABASE_URL` | No | Defaults to `sqlite+aiosqlite:///./gateway.db` |
| `DEMO_MODE` | No | Set to `true` or `public` to enable the [demo page](#demo-page). Off by default |
| `METRICS_TOKEN` | No | Token needed to read `/metrics`, sent as `Authorization: Bearer …`. Without it, `/metrics` is open, or off in a public demo |
| `CLIENT_IP_HEADER` | No | Header holding the caller's address, used by the [public demo](#public-demo). Only set it if your proxy always overwrites it |
| `GATEWAY_API_KEY` | No | Used only by `scripts/register_client.py`, to register a key you chose |

## How it works

```mermaid
flowchart TD
    A[Chat request] --> B[Check API key]
    B --> C[Check request limit]
    C --> D{Cached?}
    D -- Yes --> K[Return answer]
    D -- No --> E[Take client lock, check token quota]
    E --> F[Router]
    F --> G[Groq models]
    G -- Failed or skipped --> H[OpenRouter]
    G -- Answered --> J[Save usage, cache answer]
    H -- Answered --> J
    J --> K
```

- **Retries:** each model gets up to three attempts for timeouts, connection errors and statuses 429, 500, 502, 503 and 504. A `Retry-After` of more than 5 seconds skips straight to the next model.
- **Fallback:** any provider failure moves on to the next model, including a rejected key. Statuses 400, 413 and 422 don't, because the request itself is the problem.
- **Time limit:** model calls get 60 seconds in total, split between the models still to be tried, so one that hangs can't use up the time meant for the others.
- **Slow starts:** a streamed answer must begin within 15 seconds, or the gateway moves on. The last model gets up to three tries within the time limit, because `openrouter/free` may pick a different model each time. Normal requests can't be checked this way, so they only have the overall limit.
- **Reasoning:** OpenRouter models are asked for low reasoning effort, so that answers start sooner.
- **Circuit breakers:** a provider is skipped for 15 seconds after three requests in a row in which all its models failed. One trial request then decides whether it is used again.
- **Streaming:** another model can take over until the first text arrives, and the time limit above applies only until then. After that, an answer may take up to 10 minutes, with no silence longer than 30 seconds.
- **Interrupted streams:** if the provider fails or the caller disconnects, usage is estimated at four bytes per token, and the answer isn't cached.
- **Quota lock:** each client makes one model call at a time, so simultaneous requests can't all pass the quota check. Cached answers don't wait.

| File | Contents |
|---|---|
| `main.py` | App, endpoints and startup checks |
| `router.py`, `circuit_breaker.py` | Routes, fallback, time limit and breakers |
| `providers/` | Provider calls and shared retry handling |
| `auth.py`, `rate_limiter.py`, `quota_lock.py` | Client keys and limits |
| `streaming.py` | Streamed answers |
| `cache.py` | Response cache |
| `telemetry.py` | Logs and metrics |
| `demo.py`, `demo.html` | Demo page and simulated outage |
| `visitors.py` | Public demo clients and limits |
| `config.py`, `database.py`, `db_models.py`, `migrations/` | Settings and storage |

## Monitoring

Each chat request ends with a summary line, shown here with example values:

```
INFO: request completed request_id=9f2c… method=POST path=/v1/chat/completions status_code=200 duration_ms=3120.55 client_id=1 route=balanced cache=miss provider=openrouter model=… attempts=7 fallback=true
```

For streamed answers, the line is written when the stream ends. It also shows how it ended (`stream`), the time to the first text (`first_text_ms`), and whether usage was `reported` or `estimated`.

Every provider attempt, timeout, failed model and skipped provider also gets its own line with the same request ID. Timeout lines show whether the model sent `reasoning` or `nothing` while the gateway waited. Prompts and answers are not logged.

Main metrics at `/metrics`:

| Metric | Counts |
|---|---|
| `gateway_http_requests_total` | Requests by path and status |
| `gateway_http_request_duration_seconds` | Response times |
| `gateway_provider_attempts_total` | Provider calls by model and outcome |
| `gateway_provider_attempt_duration_seconds` | Provider call times (for streams, until the provider starts responding) |
| `gateway_streams_total` | Streamed answers by how they ended |
| `gateway_stream_first_text_seconds` | Time to the first text |
| `gateway_provider_retries_total` | Retries |
| `gateway_provider_skips_total` | Providers skipped by an open breaker |
| `gateway_fallbacks_total` | Requests not answered by the first choice |
| `gateway_cache_lookups_total` | Cache hits and misses |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use fake providers, a fake Redis and temporary databases, so they need no keys and make no network calls.

## Benchmark

Measured on an Apple M4 with one gateway process, Python 3.14, SQLite and a local Redis. The providers are stand-ins that answer at once, so this shows the gateway's own speed and behaviour, not a model's.

| Speed | Result |
|---|---|
| Delay added to a model call | 4.0 ms median, 4.3 ms p95 |
| Cached answer | 1.9 ms median, 2.3 ms p95 |
| Model calls, 32 at a time | 435 per second |
| Cached answers, 32 at a time | 1,857 per second |

| Simulated failures | With | Without |
|---|---|---|
| Groq down: requests answered, with and without fallback | 150 of 150 | 0 of 150 |
| Groq down: average wait, with and without the circuit breaker | 0.96 s | 3.79 s |
| 30% of provider calls fail at random: requests answered, through the gateway and by one direct call | 1,000 of 1,000 | 719 of 1,000 |

In the outage tests, requests arrive five times a second for 30 seconds. Real models take longer to answer and can fail in other ways, so expect longer waits and some failures in practice.

To run it yourself, which takes about 90 seconds and uses no provider quota:

```bash
python -m scripts.benchmark
```

It needs a running Redis. It uses database 15 and stops if that isn't empty; `--redis-url` picks another.

## Limitations

- Tool calls and images are not supported.
- A request can take a client past its monthly quota, because its size is only known afterwards. The next request is then blocked.
- Usage of interrupted streams is an estimate, and can be lower than what the provider charges.
- If saving usage fails, the client still gets its answer, but those tokens don't count towards its quota. They are written to the log.
- Circuit breakers and metrics are kept in memory, so they reset on restart and are separate for each worker process.
- The Compose setup is for trying the gateway on one computer. A public deployment also needs HTTPS in front of it, which hosts such as Railway provide.
- Only SQLite has been tested. Another database needs its async driver installed, and the migrations checked first.

## Licence

[MIT](LICENSE)
