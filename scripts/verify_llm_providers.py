"""verify_llm_providers.py - Run this to validate LLM providers for agentic tool usage.
Usage: python scripts/verify_llm_providers.py

Defaults are privacy-first:
- VERIFY_PROVIDERS=internal (default)

Optional env overrides:
- VERIFY_PROVIDERS=internal,azure
- RELIABILITY_RUNS=30
- STRICT_JSON_RUNS=20
- CONCURRENCY_WORKERS=8
- LONG_CONTEXT_CHARS=12000
"""

import asyncio
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load .env from project root (one level above /scripts)
ROOT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ROOT_ENV_PATH)

SSL_VERIFY = os.getenv("SSL_VERIFY", "false").lower() == "true"
USE_ENV_PROXY = os.getenv("USE_ENV_PROXY", "false").lower() == "true"

TOOL_CALL_TEST_PROMPT = [
    {
        "role": "system",
        "content": "You are a helpful assistant. When asked, call the provided function.",
    },
    {"role": "user", "content": "Search Jira for all blocked tickets in Sprint 42."},
]

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "jira_search",
            "description": "Search Jira issues using JQL",
            "parameters": {
                "type": "object",
                "properties": {
                    "jql": {"type": "string", "description": "JQL query string"},
                    "max_results": {"type": "integer", "default": 20},
                },
                "required": ["jql"],
            },
        },
    }
]

MULTI_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "jira_search",
            "description": "Search Jira issues using JQL",
            "parameters": {
                "type": "object",
                "properties": {
                    "jql": {"type": "string"},
                    "max_results": {"type": "integer", "default": 20},
                },
                "required": ["jql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confluence_search",
            "description": "Search Confluence pages by query",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
]

PROVIDERS = {
    "internal": {
        "base_url": os.getenv("INTERNAL_LLM_URL", ""),
        "api_key": os.getenv("INTERNAL_LLM_API_KEY", ""),
        "models": ["devstral-medium-2512", "gpt-oss-120b", "mistral-small-2503"],
    },
    "azure": {
        "base_url": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
        "models": ["gpt-4o", "gpt-5"],
    },
}

EMBEDDING_PROVIDERS = {
    "internal": {
        "base_url": os.getenv("INTERNAL_LLM_URL", ""),
        "api_key": os.getenv("INTERNAL_LLM_API_KEY", ""),
        "models": ["multilingual-e5-large", "bge-large-en-v1.5"],
    },
    "azure": {
        "base_url": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
        "models": ["text-embedding-3-large"],
    },
}


def _short(text, limit=220):
    if not text:
        return ""
    text = text.replace("\n", " ").replace("\r", " ").strip()
    return text[:limit]


def _join_url(base_url, path):
    return f"{(base_url or '').rstrip('/')}{path}"


def _vector_norm(values):
    return math.sqrt(sum(v * v for v in values))


def _pct(part, total):
    return round((part / total) * 100, 2) if total else 0.0


def _pctl(values, pct):
    if not values:
        return None
    arr = sorted(values)
    idx = int((len(arr) - 1) * pct)
    return arr[idx]


def _model_score(advanced):
    if not advanced:
        return 0.0
    reliability = advanced.get("reliability", {}).get("pass_rate", 0.0)
    strict_json = advanced.get("strict_json", {}).get("valid_rate", 0.0)
    multi_tool = 1.0 if advanced.get("multi_tool", {}).get("status") == "PASS" else 0.0
    long_ctx = 1.0 if advanced.get("long_context", {}).get("status") == "PASS" else 0.0

    conc = advanced.get("concurrency", {})
    conc_success = conc.get("success_rate", 0.0)
    p95 = conc.get("p95_latency_ms")
    if p95 is None:
        latency_factor = 0.0
    elif p95 < 2500:
        latency_factor = 1.0
    elif p95 < 5000:
        latency_factor = 0.8
    else:
        latency_factor = 0.6
    concurrency = conc_success * latency_factor

    # Weighted for agentic reliability first
    total = (
        0.35 * reliability
        + 0.25 * strict_json
        + 0.15 * multi_tool
        + 0.15 * long_ctx
        + 0.10 * concurrency
    )
    return round(total * 100, 2)


async def list_available_models(client, base_url, api_key):
    try:
        resp = await client.get(
            _join_url(base_url, "/v1/models"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            ids = sorted([m.get("id", "") for m in data.get("data", []) if m.get("id")])
            return {"status": "PASS", "models": ids}
        return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_chat_completion(client, base_url, api_key, model):
    started = time.perf_counter()
    try:
        resp = await client.post(
            _join_url(base_url, "/v1/chat/completions"),
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Say hello"}],
                "max_tokens": 50,
            },
            timeout=30.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"].get("content", "")
            usage = data.get("usage", {})
            return {
                "status": "PASS",
                "response_preview": content[:100],
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_tool_calling(client, base_url, api_key, model):
    started = time.perf_counter()
    try:
        resp = await client.post(
            _join_url(base_url, "/v1/chat/completions"),
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": TOOL_CALL_TEST_PROMPT,
                "tools": TOOL_SCHEMA,
                "tool_choice": "auto",
                "max_tokens": 200,
            },
            timeout=60.0,
        )
        if resp.status_code != 200:
            return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}

        data = resp.json()
        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls", [])
        if not tool_calls:
            return {"status": "FAIL", "error": "Model did not generate any tool calls"}

        tc = tool_calls[0]
        fn_name = tc["function"].get("name", "")
        args_raw = tc["function"].get("arguments", "{}")
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            return {"status": "FAIL", "error": f"Malformed JSON args: {_short(args_raw)}"}

        has_jql = isinstance(args, dict) and "jql" in args and isinstance(args.get("jql"), str)
        correct_fn = fn_name == "jira_search"
        return {
            "status": "PASS" if (has_jql and correct_fn) else "PARTIAL",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "function_name": fn_name,
            "arguments": args,
            "correct_function": correct_fn,
            "has_required_param": has_jql,
        }
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_embedding(client, base_url, api_key, model):
    started = time.perf_counter()
    try:
        resp = await client.post(
            _join_url(base_url, "/v1/embeddings"),
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "input": "Test embedding for agentic system"},
            timeout=30.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            vec = data["data"][0]["embedding"]
            return {
                "status": "PASS",
                "dimensions": len(vec),
                "norm": round(_vector_norm(vec), 6),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_reliability(client, base_url, api_key, model, runs):
    pass_count = 0
    partial_count = 0
    fail_count = 0
    latencies = []
    for _ in range(runs):
        result = await test_tool_calling(client, base_url, api_key, model)
        status = result.get("status")
        if status == "PASS":
            pass_count += 1
        elif status == "PARTIAL":
            partial_count += 1
        else:
            fail_count += 1
        if result.get("latency_ms") is not None:
            latencies.append(result["latency_ms"])

    return {
        "runs": runs,
        "pass": pass_count,
        "partial": partial_count,
        "fail": fail_count,
        "pass_rate": pass_count / runs,
        "partial_rate": partial_count / runs,
        "fail_rate": fail_count / runs,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "p95_latency_ms": _pctl(latencies, 0.95),
    }


async def test_strict_json(client, base_url, api_key, model, runs):
    valid = 0
    invalid = 0
    bad_samples = []
    allowed_keys = {"jql", "max_results"}

    for _ in range(runs):
        result = await test_tool_calling(client, base_url, api_key, model)
        if result.get("status") == "FAIL":
            invalid += 1
            if len(bad_samples) < 3:
                bad_samples.append(result.get("error", "unknown failure"))
            continue

        fn_ok = result.get("function_name") == "jira_search"
        args = result.get("arguments")
        args_ok = isinstance(args, dict)
        if args_ok:
            has_required = isinstance(args.get("jql"), str) and bool(args.get("jql", "").strip())
            max_ok = ("max_results" not in args) or isinstance(args.get("max_results"), int)
            no_extra = set(args.keys()).issubset(allowed_keys)
            args_ok = has_required and max_ok and no_extra

        if fn_ok and args_ok:
            valid += 1
        else:
            invalid += 1
            if len(bad_samples) < 3:
                bad_samples.append(
                    {
                        "function": result.get("function_name"),
                        "arguments": args,
                    }
                )

    return {
        "runs": runs,
        "valid": valid,
        "invalid": invalid,
        "valid_rate": valid / runs,
        "invalid_samples": bad_samples,
    }


async def test_multi_tool_sequence(client, base_url, api_key, model):
    started = time.perf_counter()
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. For this task you must call tools before answering.",
        },
        {
            "role": "user",
            "content": (
                "Call jira_search for blocked issues in Sprint 42 and confluence_search "
                "for payment gateway ADR docs. Emit both tool calls in the same response."
            ),
        },
    ]

    try:
        resp = await client.post(
            _join_url(base_url, "/v1/chat/completions"),
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "tools": MULTI_TOOL_SCHEMA,
                "tool_choice": "auto",
                "max_tokens": 300,
            },
            timeout=60.0,
        )
        if resp.status_code != 200:
            return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}

        data = resp.json()
        msg = data["choices"][0]["message"]
        calls = msg.get("tool_calls", [])
        names = [c.get("function", {}).get("name", "") for c in calls]
        has_jira = "jira_search" in names
        has_conf = "confluence_search" in names
        ok = has_jira and has_conf and len(calls) >= 2

        return {
            "status": "PASS" if ok else "FAIL",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "tool_calls_count": len(calls),
            "tool_names": names,
            "has_jira_search": has_jira,
            "has_confluence_search": has_conf,
        }
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_long_context(client, base_url, api_key, model, target_chars):
    started = time.perf_counter()
    chunk = "Payment gateway migration context with constraints, architecture notes, and compliance requirements. "
    repeated = (chunk * ((target_chars // len(chunk)) + 2))[:target_chars]

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tool calls when needed."},
        {
            "role": "user",
            "content": (
                f"Context:\n{repeated}\n\n"
                "Based on this context, call jira_search for blocked Sprint 42 issues."
            ),
        },
    ]

    try:
        resp = await client.post(
            _join_url(base_url, "/v1/chat/completions"),
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "tools": TOOL_SCHEMA,
                "tool_choice": "auto",
                "max_tokens": 250,
            },
            timeout=120.0,
        )
        if resp.status_code != 200:
            return {"status": "FAIL", "error": f"HTTP {resp.status_code}: {_short(resp.text)}"}

        data = resp.json()
        calls = data["choices"][0]["message"].get("tool_calls", [])
        ok = False
        fn_name = None
        if calls:
            fn_name = calls[0].get("function", {}).get("name")
            ok = fn_name == "jira_search"

        return {
            "status": "PASS" if ok else "FAIL",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "context_chars": target_chars,
            "first_function": fn_name,
        }
    except Exception as e:
        return {"status": "FAIL", "error": _short(str(e))}


async def test_concurrency(client, base_url, api_key, model, workers):
    async def one_call():
        return await test_tool_calling(client, base_url, api_key, model)

    started = time.perf_counter()
    results = await asyncio.gather(*[one_call() for _ in range(workers)])
    total_ms = round((time.perf_counter() - started) * 1000, 1)

    success = [r for r in results if r.get("status") in ("PASS", "PARTIAL")]
    fail = [r for r in results if r.get("status") == "FAIL"]
    lats = [r.get("latency_ms") for r in success if r.get("latency_ms") is not None]

    return {
        "workers": workers,
        "success": len(success),
        "fail": len(fail),
        "success_rate": len(success) / workers if workers else 0.0,
        "batch_wall_time_ms": total_ms,
        "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else None,
        "p50_latency_ms": _pctl(lats, 0.50),
        "p95_latency_ms": _pctl(lats, 0.95),
    }


async def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_providers = [
        p.strip() for p in os.getenv("VERIFY_PROVIDERS", "internal").split(",") if p.strip()
    ]
    reliability_runs = int(os.getenv("RELIABILITY_RUNS", "30"))
    strict_json_runs = int(os.getenv("STRICT_JSON_RUNS", "20"))
    concurrency_workers = int(os.getenv("CONCURRENCY_WORKERS", "8"))
    long_context_chars = int(os.getenv("LONG_CONTEXT_CHARS", "12000"))

    print(f"\n{'=' * 70}")
    print(f"  LLM Provider Verification - {datetime.now().isoformat()}")
    print(f"{'=' * 70}")
    print(f"  Target providers: {', '.join(target_providers)}")
    print(f"  Network: ssl_verify={SSL_VERIFY}, use_env_proxy={USE_ENV_PROXY}")
    print(
        "  Advanced tests config: "
        f"reliability={reliability_runs}, strict_json={strict_json_runs}, "
        f"concurrency={concurrency_workers}, long_context_chars={long_context_chars}"
    )

    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "target_providers": target_providers,
            "reliability_runs": reliability_runs,
            "strict_json_runs": strict_json_runs,
            "concurrency_workers": concurrency_workers,
            "long_context_chars": long_context_chars,
        },
        "providers": {},
        "embeddings": {},
        "ranking": [],
    }

    async with httpx.AsyncClient(verify=SSL_VERIFY, trust_env=USE_ENV_PROXY) as client:
        # Chat/tool providers
        for provider_name, cfg in PROVIDERS.items():
            if provider_name not in target_providers:
                continue

            report["providers"][provider_name] = {
                "base_url_set": bool(cfg["base_url"]),
                "inventory": None,
                "models": {},
            }

            if not cfg["base_url"]:
                print(f"\n[SKIP] {provider_name}: No base URL configured")
                continue

            print(f"\n--- {provider_name.upper()} ({cfg['base_url']}) ---")
            inventory = await list_available_models(client, cfg["base_url"], cfg["api_key"])
            report["providers"][provider_name]["inventory"] = inventory
            available_models = (
                set(inventory.get("models", [])) if inventory.get("status") == "PASS" else set()
            )
            if inventory["status"] == "PASS":
                configured = cfg["models"]
                missing = [m for m in configured if m not in available_models]
                print(f"  Model inventory: PASS ({len(available_models)} models exposed)")
                if missing:
                    print(f"  Configured but not exposed: {', '.join(missing)}")
            else:
                print(f"  Model inventory: FAIL ({inventory.get('error', 'Unknown')})")

            for model in cfg["models"]:
                if available_models and model not in available_models:
                    print(f"\n  Model: {model} [SKIP not exposed by provider inventory]")
                    report["providers"][provider_name]["models"][model] = {
                        "chat": {"status": "SKIP", "reason": "not in provider inventory"}
                    }
                    continue

                print(f"\n  Model: {model}")
                chat_result = await test_chat_completion(
                    client, cfg["base_url"], cfg["api_key"], model
                )
                report["providers"][provider_name]["models"][model] = {"chat": chat_result}
                print(f"    Chat completion: {chat_result['status']}")

                if chat_result["status"] != "PASS":
                    print("    Tool calling:    SKIPPED (chat failed)")
                    if "error" in chat_result:
                        print(f"    Error: {chat_result['error']}")
                    continue

                print(f"      Latency: {chat_result.get('latency_ms')} ms")
                if chat_result.get("prompt_tokens") is not None:
                    print(
                        "      Tokens: "
                        f"prompt={chat_result.get('prompt_tokens')}, "
                        f"completion={chat_result.get('completion_tokens')}"
                    )

                tc_result = await test_tool_calling(client, cfg["base_url"], cfg["api_key"], model)
                report["providers"][provider_name]["models"][model]["tool_calling"] = tc_result
                print(f"    Tool calling:    {tc_result['status']}")
                if tc_result["status"] in ("PASS", "PARTIAL"):
                    print(f"      Latency: {tc_result.get('latency_ms')} ms")
                    print(f"      Function: {tc_result.get('function_name')}")
                else:
                    print(f"      Error: {tc_result.get('error', 'Unknown')}")

                # Advanced tests
                print("    Advanced tests...")
                rel = await test_reliability(
                    client, cfg["base_url"], cfg["api_key"], model, reliability_runs
                )
                sjson = await test_strict_json(
                    client, cfg["base_url"], cfg["api_key"], model, strict_json_runs
                )
                multi = await test_multi_tool_sequence(
                    client, cfg["base_url"], cfg["api_key"], model
                )
                lctx = await test_long_context(
                    client, cfg["base_url"], cfg["api_key"], model, long_context_chars
                )
                conc = await test_concurrency(
                    client, cfg["base_url"], cfg["api_key"], model, concurrency_workers
                )

                advanced = {
                    "reliability": rel,
                    "strict_json": sjson,
                    "multi_tool": multi,
                    "long_context": lctx,
                    "concurrency": conc,
                }
                score = _model_score(advanced)
                report["providers"][provider_name]["models"][model]["advanced"] = advanced
                report["providers"][provider_name]["models"][model]["score"] = score

                print(
                    "      Reliability: "
                    f"PASS={rel['pass']}/{rel['runs']} ({_pct(rel['pass'], rel['runs'])}%)"
                )
                print(
                    "      Strict JSON: "
                    f"valid={sjson['valid']}/{sjson['runs']} ({_pct(sjson['valid'], sjson['runs'])}%)"
                )
                print(
                    "      Multi-tool: "
                    f"{multi['status']} (calls={multi.get('tool_calls_count', 0)})"
                )
                print(f"      Long-context: {lctx['status']} (lat={lctx.get('latency_ms')})")
                print(
                    "      Concurrency: "
                    f"success={conc['success']}/{conc['workers']} "
                    f"p95={conc.get('p95_latency_ms')}ms"
                )
                print(f"      Model score: {score}/100")

                report["ranking"].append(
                    {
                        "provider": provider_name,
                        "model": model,
                        "score": score,
                        "reliability_pass_rate": round(rel["pass_rate"], 4),
                        "strict_json_valid_rate": round(sjson["valid_rate"], 4),
                        "multi_tool": multi["status"],
                        "long_context": lctx["status"],
                        "concurrency_success_rate": round(conc["success_rate"], 4),
                    }
                )

        # Embedding providers
        print("\n--- EMBEDDING MODELS ---")
        for provider_name, cfg in EMBEDDING_PROVIDERS.items():
            if provider_name not in target_providers:
                continue
            report["embeddings"][provider_name] = {
                "base_url_set": bool(cfg["base_url"]),
                "models": {},
            }
            if not cfg["base_url"]:
                print(f"[SKIP] {provider_name} embeddings: no base URL configured")
                continue
            for model in cfg["models"]:
                result = await test_embedding(client, cfg["base_url"], cfg["api_key"], model)
                report["embeddings"][provider_name]["models"][model] = result
                print(f"  [{provider_name}] {model}: {result['status']}")
                if result["status"] == "PASS":
                    print(
                        f"    Dimensions: {result['dimensions']}, "
                        f"Norm: {result['norm']}, Latency: {result['latency_ms']} ms"
                    )
                else:
                    print(f"    Error: {result.get('error', 'Unknown')}")

    report["ranking"] = sorted(report["ranking"], key=lambda x: x["score"], reverse=True)

    reports_dir = Path(__file__).resolve().parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"llm_verification_{ts}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'=' * 70}")
    print("  FINAL RANKING")
    print(f"{'=' * 70}")
    if report["ranking"]:
        for idx, item in enumerate(report["ranking"], start=1):
            print(
                f"  {idx}. [{item['provider']}] {item['model']} -> {item['score']}/100 "
                f"(rel={item['reliability_pass_rate']}, strict={item['strict_json_valid_rate']}, "
                f"multi={item['multi_tool']}, long={item['long_context']})"
            )
    else:
        print("  No ranked models (likely due to configuration or connectivity failures).")

    print(f"\nReport written to: {report_path}")
    print("DONE.")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    asyncio.run(main())
