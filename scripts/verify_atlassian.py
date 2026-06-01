"""verify_atlassian.py - Tests PAT authentication and API access for all Atlassian products.
Usage: python scripts/verify_atlassian.py
"""

import asyncio
import os
import socket
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

# Load .env from project root (one level above /scripts)
ROOT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ROOT_ENV_PATH)


def _env_first(*keys, default=""):
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return default


def _normalize_base_url(url):
    return (url or "").strip().strip('"').rstrip("/")


ATLASSIAN_TARGETS = {
    "jira": {
        "env_base_url": "JIRA_URL",
        "env_token": "JIRA_PERSONAL_TOKEN",
        "base_url": _normalize_base_url(_env_first("JIRA_URL")),
        "token": os.getenv("JIRA_PERSONAL_TOKEN", ""),
        "tests": [
            {"name": "Server info", "path": "/rest/api/2/serverInfo", "method": "GET"},
            {"name": "Current user", "path": "/rest/api/2/myself", "method": "GET"},
            {
                "name": "Search (JQL)",
                "path": "/rest/api/2/search?jql=project%20IS%20NOT%20EMPTY&maxResults=1",
                "method": "GET",
            },
            {
                "name": "Boards (Agile)",
                "path": "/rest/agile/1.0/board?maxResults=1",
                "method": "GET",
            },
        ],
    },
    "confluence": {
        "env_base_url": "CONFLUENCE_URL",
        "env_token": "CONFLUENCE_PERSONAL_TOKEN",
        "base_url": _normalize_base_url(_env_first("CONFLUENCE_URL")),
        "token": os.getenv("CONFLUENCE_PERSONAL_TOKEN", ""),
        "tests": [
            {
                "name": "Server info",
                "path": "/rest/api/settings/systemInfo",
                "method": "GET",
                "required": False,
            },
            {"name": "Current user", "path": "/rest/api/user/current", "method": "GET"},
            {
                "name": "Search (CQL)",
                "path": "/rest/api/content/search?cql=type%3Dpage&limit=1",
                "method": "GET",
            },
            {"name": "Spaces", "path": "/rest/api/space?limit=1", "method": "GET"},
        ],
    },
    "bitbucket": {
        "env_base_url": "BITBUCKET_URL",
        "env_token": "BITBUCKET_TOKEN or BITBUCKET_PERSONAL_TOKEN",
        "base_url": _normalize_base_url(_env_first("BITBUCKET_URL")),
        "token": _env_first("BITBUCKET_TOKEN", "BITBUCKET_PERSONAL_TOKEN"),
        "tests": [
            {
                "name": "Server info",
                "path": "/rest/api/1.0/application-properties",
                "method": "GET",
            },
            {"name": "Projects", "path": "/rest/api/1.0/projects?limit=1", "method": "GET"},
            {
                "name": "Repos (first project)",
                "path": "/rest/api/1.0/repos?limit=1",
                "method": "GET",
            },
        ],
    },
}


def _short(text, limit=220):
    if not text:
        return ""
    text = text.replace("\n", " ").replace("\r", " ").strip()
    return text[:limit]


def _host_port(base_url):
    parsed = urlparse(base_url)
    host = parsed.hostname
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return host, port


def preflight_network(base_url):
    """Lightweight network diagnostics to separate DNS/TCP issues from auth issues."""
    if not base_url:
        return {
            "url": "",
            "host": "",
            "port": 0,
            "dns": "SKIP",
            "tcp": "SKIP",
            "dns_error": "",
            "tcp_error": "",
        }

    host, port = _host_port(base_url)
    diag = {
        "url": base_url,
        "host": host or "",
        "port": port,
        "dns": "PASS",
        "tcp": "PASS",
        "dns_error": "",
        "tcp_error": "",
    }

    try:
        socket.getaddrinfo(host, port)
    except Exception as e:
        diag["dns"] = "FAIL"
        diag["tcp"] = "SKIP"
        diag["dns_error"] = _short(str(e))
        return diag

    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except Exception as e:
        diag["tcp"] = "FAIL"
        diag["tcp_error"] = _short(str(e))

    return diag


def classify_http_failure(status_code, body_snippet):
    if status_code == 401:
        return "Unauthorized - PAT invalid, expired, or wrong auth mode"
    if status_code == 403:
        low = (body_snippet or "").lower()
        if "urlblocked" in low or "blocked" in low:
            return "Access blocked by corporate proxy/WAF policy (not PAT scope)"
        return "Forbidden - PAT lacks required permissions or endpoint blocked by policy"
    if status_code == 404:
        return "Endpoint not found - likely wrong base URL/context path"
    if status_code in (301, 302, 307, 308):
        return "Redirected - URL likely missing context path or requires SSO gateway"
    if status_code >= 500:
        return "Server-side failure - target service/proxy error"
    return f"HTTP {status_code}"


def _is_proxy_related(result):
    err = (result.get("error") or "").lower()
    return "proxy" in err or "urlblocked" in err


async def test_endpoint(client, base_url, token, test_case):
    """Test a single API endpoint with PAT auth."""
    url = f"{base_url}{test_case['path']}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        resp = await client.request(test_case["method"], url, headers=headers, timeout=15.0)
        if resp.status_code == 200:
            return {"status": "PASS", "code": 200, "url": url}

        body = _short(resp.text)
        return {
            "status": "FAIL",
            "code": resp.status_code,
            "url": url,
            "error": classify_http_failure(resp.status_code, body),
            "body": body,
            "server": resp.headers.get("server", ""),
            "via": resp.headers.get("via", ""),
        }
    except httpx.ConnectError:
        return {
            "status": "FAIL",
            "url": url,
            "error": "Connection refused - check URL, VPN, proxy, and firewall",
        }
    except httpx.ConnectTimeout:
        return {
            "status": "FAIL",
            "url": url,
            "error": "Connection timeout - firewall/proxy block or unreachable host",
        }
    except httpx.ProxyError:
        return {
            "status": "FAIL",
            "url": url,
            "error": "Proxy error - check HTTPS_PROXY/NO_PROXY settings",
        }
    except Exception as e:
        return {"status": "FAIL", "url": url, "error": _short(str(e))}


async def main():
    print(f"\n{'=' * 70}")
    print(f"  Atlassian Connectivity Verification - {datetime.now().isoformat()}")
    print(f"{'=' * 70}")

    use_env_proxy = os.getenv("USE_ENV_PROXY", "true").lower() != "false"
    print(
        f"  Proxy mode: {'env proxies enabled' if use_env_proxy else 'direct (env proxies disabled)'}"
    )

    results = {}
    async with httpx.AsyncClient(
        verify=os.getenv("SSL_VERIFY", "true").lower() != "false",
        trust_env=use_env_proxy,
    ) as client:
        for product, cfg in ATLASSIAN_TARGETS.items():
            print(f"\n--- {product.upper()} ({cfg['base_url'] or 'NOT CONFIGURED'}) ---")
            if not cfg["base_url"] or not cfg["token"]:
                missing = []
                if not cfg["base_url"]:
                    missing.append(cfg.get("env_base_url", "<base_url_var>"))
                if not cfg["token"]:
                    missing.append(cfg.get("env_token", "<token_var>"))
                print(f"  [SKIP] Missing env var(s): {', '.join(missing)}")
                results[product] = "SKIP"
                continue

            net = preflight_network(cfg["base_url"])
            dns_icon = "✓" if net["dns"] == "PASS" else "✗"
            tcp_icon = "✓" if net["tcp"] == "PASS" else ("-" if net["tcp"] == "SKIP" else "✗")
            print(f"  {dns_icon} DNS resolve ({net['host']}): {net['dns']}")
            if net["dns_error"]:
                print(f"    Detail: {net['dns_error']}")
            print(f"  {tcp_icon} TCP connect ({net['host']}:{net['port']}): {net['tcp']}")
            if net["tcp_error"]:
                print(f"    Detail: {net['tcp_error']}")

            all_pass = True
            required_total = 0
            required_proxy_failures = 0
            for test in cfg["tests"]:
                result = await test_endpoint(client, cfg["base_url"], cfg["token"], test)
                required = test.get("required", True)
                if required:
                    required_total += 1
                if result["status"] == "PASS":
                    status_icon = "✓"
                    status_text = "PASS"
                elif not required:
                    status_icon = "!"
                    status_text = "WARN"
                else:
                    status_icon = "✗"
                    status_text = "FAIL"
                required_label = "" if required else " (optional)"
                print(f"  {status_icon} {test['name']}{required_label}: {status_text}")
                if result["status"] != "PASS":
                    print(f"    URL: {result.get('url', 'N/A')}")
                    print(f"    Error: {result.get('error', 'Unknown')}")
                    if result.get("code"):
                        print(f"    HTTP: {result['code']}")
                    if result.get("body"):
                        print(f"    Body: {result['body']}")
                    if result.get("server") or result.get("via"):
                        print(
                            f"    Server/Via: {result.get('server', '')} {result.get('via', '')}".strip()
                        )
                    if required:
                        all_pass = False
                        if _is_proxy_related(result):
                            required_proxy_failures += 1
            results[product] = "PASS" if all_pass else "FAIL"

            # If every required failure looks proxy-related, try one direct pass (no env proxy).
            if (
                results[product] == "FAIL"
                and use_env_proxy
                and required_total > 0
                and required_proxy_failures == required_total
            ):
                print(
                    "  Proxy-only failure signature detected. Retrying direct (trust_env=False)..."
                )
                direct_pass = True
                async with httpx.AsyncClient(
                    verify=os.getenv("SSL_VERIFY", "true").lower() != "false",
                    trust_env=False,
                ) as direct_client:
                    for test in cfg["tests"]:
                        required = test.get("required", True)
                        result = await test_endpoint(
                            direct_client, cfg["base_url"], cfg["token"], test
                        )
                        if result["status"] != "PASS" and required:
                            direct_pass = False
                if direct_pass:
                    results[product] = "PASS_DIRECT_ONLY"
                    print(
                        "  ✓ Direct retry succeeded. Root cause is proxy path/policy, not PAT/API."
                    )
                    print(
                        "    Action: Fix corporate proxy routing/allowlist for this host and REST paths."
                    )
                else:
                    print(
                        "  ✗ Direct retry also failed. Investigate URL context path, PAT scopes, or service policy."
                    )

            if results[product] != "PASS":
                print("  Troubleshooting hints:")
                print(
                    "    - If you see 403 URLBlocked: ask network/security team to allowlist Atlassian REST paths."
                )
                print("    - If DNS/TCP fails: verify VPN, proxy, and internal DNS resolution.")
                print(
                    "    - If 404/redirect: your Data Center base URL may need a context path (e.g., /jira, /confluence)."
                )
                print(
                    "    - If 401/403 without URLBlocked: verify PAT scopes and account permissions."
                )

    print("\nEnvironment hints:")
    print(f"  HTTPS_PROXY={'set' if os.getenv('HTTPS_PROXY') else 'not set'}")
    print(f"  HTTP_PROXY={'set' if os.getenv('HTTP_PROXY') else 'not set'}")
    print(f"  NO_PROXY={'set' if os.getenv('NO_PROXY') else 'not set'}")
    print(f"  SSL_VERIFY={os.getenv('SSL_VERIFY', 'true')}")

    # Summary
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    all_live = all(v in ("PASS", "PASS_DIRECT_ONLY") for v in results.values())
    for product, status in results.items():
        print(f"  {product}: {status}")

    if all_live:
        print("\n  → DECISION: Use LIVE Atlassian Data Center connections")
        if any(v == "PASS_DIRECT_ONLY" for v in results.values()):
            print(
                "    Note: One or more products only work in direct mode. Proxy config still needs fixing."
            )
        print("    Set DATA_SOURCE=live in .env")
    else:
        failed = [p for p, s in results.items() if s != "PASS"]
        print(f"\n  → DECISION: Use MOCK servers (failed: {', '.join(failed)})")
        print("    Set DATA_SOURCE=mock in .env")
        print("    Deploy mock server: cd mock_server && uvicorn app:app --port 8080")
        print("\n  Note: This is not a hard architectural blocker.")
        print("  You can still move to LIVE once network/policy/PAT issues are resolved.")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    asyncio.run(main())
