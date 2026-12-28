"""Measure the gateway's speed and reliability. Takes about 90 seconds.

    python -m scripts.benchmark

Everything runs on this computer against stand-in providers that answer at once,
so no provider quota is used and the results show the gateway's own behaviour,
not a model's speed. It uses a temporary database and an empty Redis database.
"""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter, sleep

import httpx

PROJECT = Path(__file__).resolve().parents[1]
CLIENTS = 100  # A client can only make one model call at a time.
CONCURRENCY = 32
FAILURE_RATE = 0.3
OUTAGE_SECONDS = 30
REQUESTS_PER_SECOND = 5


# Servers. Each runs in its own process, started by uvicorn below.


def provider_app():
    """Stands in for Groq and OpenRouter."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    chance = random.Random(1)

    async def chat(request):
        body = await request.json()
        behaviour = request.path_params["behaviour"]

        if behaviour == "down" or (
            behaviour == "flaky" and chance.random() < FAILURE_RATE
        ):
            return JSONResponse({"error": "simulated"}, status_code=503)

        return JSONResponse({
            "id": "benchmark",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "word " * 100},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 20, "completion_tokens": 100, "total_tokens": 120
            },
        })

    return Starlette(routes=[Route("/{behaviour}", chat, methods=["POST"])])


def gateway_app():
    """The real gateway, with only the provider addresses changed."""
    from providers.groq import GroqProvider
    from providers.openrouter import OpenRouterProvider

    GroqProvider.url = os.environ["BENCHMARK_GROQ_URL"]
    OpenRouterProvider.url = os.environ["BENCHMARK_OPENROUTER_URL"]

    if os.environ["BENCHMARK_BREAKER"] == "off":
        from circuit_breaker import CircuitBreaker

        async def never_open(self):
            pass

        CircuitBreaker.record_failure = never_open

    from main import app

    return app


@contextmanager
def server(factory, log_folder, **env):
    """Run one of the apps above, and yield its address."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    log_path = Path(log_folder) / f"{factory}-{port}.log"

    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", f"scripts.benchmark:{factory}",
                "--factory", "--port", str(port), "--no-access-log",
            ],
            cwd=PROJECT, env={**os.environ, **env}, stdout=log, stderr=log,
        )

    try:
        for _ in range(100):
            if process.poll() is not None:
                break
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    yield f"http://127.0.0.1:{port}"
                    return
            sleep(0.1)

        raise SystemExit(f"{factory} did not start:\n{log_path.read_text()[-2000:]}")
    finally:
        process.terminate()
        process.wait(10)


# Load


class Load:
    """Sends chat requests, each with a new prompt unless told otherwise."""

    def __init__(self, http, keys):
        self.http = http
        self.keys = keys
        self.sent = 0

    def _next(self, prompt):
        """The key and body of the next request. A repeated prompt always uses
        the same client, because each client has its own cached answers."""
        self.sent += 1
        key = self.keys[self.sent % len(self.keys) if prompt is None else 0]
        content = prompt or f"Prompt {self.sent}"
        return key, {
            "model": "balanced",
            "messages": [{"role": "user", "content": content}],
        }

    async def ask(self, url, prompt=None):
        """Return the time taken in milliseconds and the status."""
        key, body = self._next(prompt)
        started_at = perf_counter()
        response = await self.http.post(url, headers={"X-Gateway-Key": key}, json=body)
        return (perf_counter() - started_at) * 1000, response.status_code

    async def one_at_a_time(self, url, count):
        return check([await self.ask(url) for _ in range(count)])

    async def flat_out(self, url, seconds, prompt=None):
        """Keep CONCURRENCY requests running, and return requests per second.

        This uses bare connections, because httpx is slower than the gateway and
        would end up measuring itself.
        """
        address = httpx.URL(url)
        started_at = perf_counter()
        finished = 0

        async def worker():
            nonlocal finished
            reader, writer = await asyncio.open_connection(address.host, address.port)

            while perf_counter() - started_at < seconds:
                key, body = self._next(prompt)
                content = json.dumps(body).encode()
                writer.write(
                    f"POST {address.path} HTTP/1.1\r\nHost: {address.host}\r\n"
                    f"X-Gateway-Key: {key}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(content)}\r\n\r\n".encode() + content
                )
                head = (await reader.readuntil(b"\r\n\r\n")).lower()

                if not head.startswith(b"http/1.1 200"):
                    raise SystemExit(f"A request failed: {head.splitlines()[0]}")

                length = head.split(b"content-length:")[1].split(b"\r\n")[0]
                await reader.readexactly(int(length))
                finished += 1

            writer.close()

        await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
        return finished / (perf_counter() - started_at)

    async def steady(self, url):
        """Send requests at a fixed rate, however long the answers take."""
        tasks = []
        started_at = perf_counter()

        for number in range(OUTAGE_SECONDS * REQUESTS_PER_SECOND):
            due = started_at + number / REQUESTS_PER_SECOND
            await asyncio.sleep(max(0, due - perf_counter()))
            tasks.append(asyncio.create_task(self.ask(url)))

        return await asyncio.gather(*tasks)

    async def batch(self, url, count):
        limit = asyncio.Semaphore(CONCURRENCY)

        async def one():
            async with limit:
                return await self.ask(url)

        return await asyncio.gather(*(one() for _ in range(count)))


def check(results):
    """Speed is only worth reporting if every request worked."""
    failed = [status for _, status in results if status != 200]
    if failed:
        raise SystemExit(f"{len(failed)} requests failed, such as {failed[0]}.")
    return [duration for duration, _ in results]


def p95(values):
    return quantiles(values, n=20)[-1]


def answered(results):
    count = sum(status == 200 for _, status in results)
    return f"{count} of {len(results)} ({count / len(results):.1%})"


def seconds(results):
    values = [duration / 1000 for duration, _ in results]
    return (
        f"{median(values):.2f} s median, {mean(values):.2f} s average, "
        f"{p95(values):.2f} s p95"
    )


# Benchmark


async def create_clients():
    from database import SessionLocal, engine
    from db_models import APIClient

    keys = [f"benchmark-{number}" for number in range(CLIENTS)]

    async with SessionLocal() as session:
        session.add_all(
            APIClient(
                name=key,
                key_hash=hashlib.sha256(key.encode()).hexdigest(),
                monthly_token_limit=10**9,
                requests_per_minute=10**9,
            )
            for key in keys
        )
        await session.commit()

    await engine.dispose()
    return keys


async def measure_speed(load, provider, gateway):
    print("Measuring speed...", file=sys.stderr)
    await load.flat_out(gateway, 1)  # Warm up.

    # Alternate, so that a change in the computer's load affects both alike.
    direct, through = [], []
    for _ in range(5):
        direct += await load.one_at_a_time(f"{provider}/ok", 200)
        through += await load.one_at_a_time(gateway, 200)

    generator = await load.flat_out(f"{provider}/ok", 3)
    model_calls = [await load.flat_out(gateway, 4) for _ in range(3)]

    await load.ask(gateway, "Repeated")
    cached = check([await load.ask(gateway, "Repeated") for _ in range(500)])
    cache_hits = [await load.flat_out(gateway, 3, "Repeated") for _ in range(3)]

    def rate(rounds):
        return f"{median(rounds):.0f} per second ({min(rounds):.0f} to {max(rounds):.0f})"

    return [
        ("Direct call to the stand-in", f"{median(direct):.1f} ms median"),
        ("Added by the gateway", f"{median(through) - median(direct):.1f} ms median, "
                                 f"{p95(through) - median(direct):.1f} ms p95"),
        ("Cached answer", f"{median(cached):.1f} ms median, {p95(cached):.1f} ms p95"),
        ("Throughput, model calls", rate(model_calls)),
        ("Throughput, cached answers", rate(cache_hits)),
        ("Load generator's own limit", f"{generator:.0f} per second"),
    ]


async def measure_reliability(load, provider, gateways):
    print("Simulating failures...", file=sys.stderr)
    protected, no_breaker, no_fallback, flaky, once = await asyncio.gather(
        load.steady(gateways["protected"]),
        load.steady(gateways["no breaker"]),
        load.steady(gateways["no fallback"]),
        load.batch(gateways["flaky"], 1000),
        load.batch(f"{provider}/flaky", 1000),
    )
    return [
        ("Groq down: answered with fallback", answered(protected)),
        ("Groq down: answered without fallback", answered(no_fallback)),
        ("Groq down: wait with circuit breaker", seconds(protected)),
        ("Groq down: wait without circuit breaker", seconds(no_breaker)),
        (f"{FAILURE_RATE:.0%} of calls fail: answered by gateway", answered(flaky)),
        (f"{FAILURE_RATE:.0%} of calls fail: answered by one direct call",
         answered(once)),
    ]


async def run(folder):
    keys = await create_clients()

    with server("provider_app", folder) as provider:

        def gateway(groq, openrouter="ok", breaker="on", **env):
            return server(
                "gateway_app", folder,
                BENCHMARK_GROQ_URL=f"{provider}/{groq}",
                BENCHMARK_OPENROUTER_URL=f"{provider}/{openrouter}",
                BENCHMARK_BREAKER=breaker,
                **env,
            )

        limits = httpx.Limits(max_connections=None, max_keepalive_connections=200)

        async with httpx.AsyncClient(timeout=90, limits=limits) as http:
            load = Load(http, keys)
            path = "/v1/chat/completions"

            with gateway("ok") as normal:
                rows = await measure_speed(load, provider, normal + path)

            with (
                gateway("down") as protected,
                gateway("down", breaker="off") as no_breaker,
                gateway("down", OPENROUTER_API_KEY="") as no_fallback,
                gateway("flaky", "flaky") as flaky,
            ):
                rows += await measure_reliability(load, provider, {
                    "protected": protected + path,
                    "no breaker": no_breaker + path,
                    "no fallback": no_fallback + path,
                    "flaky": flaky + path,
                })

    print(f"\n{platform.platform()}, Python {platform.python_version()}, "
          f"one gateway process, {CONCURRENCY} requests at a time\n")
    print("| Measurement | Result |\n|---|---|")
    for name, result in rows:
        print(f"| {name} | {result} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--redis-url",
        default="redis://localhost:6379/15",
        help="an empty Redis database, which is emptied again afterwards",
    )
    args = parser.parse_args()

    import redis

    store = redis.Redis.from_url(args.redis_url)
    if store.dbsize():
        parser.error("that Redis database isn't empty. Choose another with --redis-url.")

    with tempfile.TemporaryDirectory() as folder:
        # Set before the app is imported. These also win over the values in .env.
        os.environ.update(
            GROQ_API_KEY="benchmark",
            OPENROUTER_API_KEY="benchmark",
            GROQ_MODEL="stand-in-primary",
            GROQ_FALLBACK_MODEL="stand-in-backup",
            OPENROUTER_MODEL="stand-in-openrouter",
            REDIS_URL=args.redis_url,
            DATABASE_URL=f"sqlite+aiosqlite:///{folder}/benchmark.db",
            DEMO_MODE="false",
        )
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=PROJECT, check=True, capture_output=True,
        )
        try:
            asyncio.run(run(folder))
        finally:
            store.flushdb()  # It was empty before, so everything in it is ours.


if __name__ == "__main__":
    main()
