"""Probe the deployed Streamlit app without following redirects.

A public app answers the health endpoint with the body ``ok``. A private
Streamlit Community Cloud app instead redirects an unauthenticated probe to
the Streamlit sign in flow before the app process is reached. That redirect
proves the deployment is registered and its access gate is answering, but it
cannot prove the app process itself is healthy, so it is reported as a
warning rather than as a healthy result. Any other response is a failure.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlparse

AUTH_HOST = "share.streamlit.io"
AUTH_PATH = "/-/auth/app"


class ProbeResult(Enum):
    HEALTHY = "healthy"
    PRIVATE = "private"
    FAILED = "failed"


@dataclass(frozen=True)
class ProbeOutcome:
    result: ProbeResult
    detail: str


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def classify(status: int, body: str, location: str | None) -> ProbeOutcome:
    """Classify one probe response."""
    if status == 200 and body.strip() == "ok":
        return ProbeOutcome(ProbeResult.HEALTHY, "health endpoint returned ok")
    if 300 <= status < 400 and location:
        target = urlparse(location)
        if target.scheme == "https" and target.netloc == AUTH_HOST and target.path == AUTH_PATH:
            return ProbeOutcome(
                ProbeResult.PRIVATE,
                "app is private and redirected the probe to Streamlit sign in",
            )
    return ProbeOutcome(
        ProbeResult.FAILED,
        f"unexpected response with status {status}",
    )


def probe_once(url: str, timeout: float = 30.0) -> ProbeOutcome:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "streamlit-health-check"},
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(1024).decode("utf-8", errors="replace")
            return classify(response.status, body, response.headers.get("Location"))
    except urllib.error.HTTPError as error:
        body = error.read(1024).decode("utf-8", errors="replace")
        return classify(error.code, body, error.headers.get("Location"))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return ProbeOutcome(ProbeResult.FAILED, f"request failed: {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app_url", help="Base URL of the deployed Streamlit app")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--delay", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    health_url = args.app_url.rstrip("/") + "/_stcore/health"
    outcome = ProbeOutcome(ProbeResult.FAILED, "no attempt was made")
    for attempt in range(1, args.attempts + 1):
        outcome = probe_once(health_url, timeout=args.timeout)
        print(f"Attempt {attempt}: {outcome.detail}")
        if outcome.result is ProbeResult.HEALTHY:
            print("Streamlit app is healthy.")
            return 0
        if outcome.result is ProbeResult.PRIVATE:
            print(
                "::warning::The deployed app is private, so an unauthenticated "
                "probe cannot verify app health. The deployment and its sign "
                "in gate are reachable. Sign in to the app to verify it."
            )
            return 0
        if attempt < args.attempts:
            time.sleep(args.delay)
    print(f"Streamlit health check failed after {args.attempts} attempts.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
