"""Record the live Streamlit journey and capture README screenshots.

The script is read only for the hosted app. It clicks starter questions,
checks abstention, export state, clear chat confirmation, undo, keyboard
focus, labels, and contrast. It never uploads a file or enters a credential.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://shashanks1011-advanced-hybrid-rag-app-sofcpx.streamlit.app/"


def _wait_for_text(page, text: str, timeout: int = 120_000) -> None:
    page.get_by_text(text, exact=False).first.wait_for(state="visible", timeout=timeout)


def _wake_app(page) -> None:
    for _ in range(15):
        if page.get_by_text("Ask a question").count():
            return
        for label in ("Yes, get this app back up", "Wake up", "Get this app back up"):
                    button = page.get_by_role("button", name=re.compile(re.escape(label), re.IGNORECASE))
                    if button.count():
                        try:
                            button.first.click(timeout=5_000)
                            page.wait_for_timeout(5_000)
                                return
                    except Exception:
                        pass
               page.wait_for_timeout(2_000)                             


def _click_button(page, label: str) -> None:
    page.get_by_role("button", name=re.compile(re.escape(label), re.IGNORECASE)).first.click()


def _screenshot(page, output_dir: Path, name: str, full_page: bool = False) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    page.screenshot(path=str(path), full_page=full_page)
    return str(path)


def _keyboard_accessibility(page) -> dict[str, object]:
    page.keyboard.press("Tab")
    focused = []
    for _ in range(12):
        page.keyboard.press("Tab")
        focused.append(
            page.evaluate(
                """() => {
                    const el = document.activeElement;
                    if (!el) return {tag: null, label: null, outline: null};
                    const style = window.getComputedStyle(el);
                    return {
                        tag: el.tagName,
                        label: el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || '',
                        outline: style.outlineStyle,
                        outlineWidth: style.outlineWidth,
                        color: style.color,
                        background: style.backgroundColor
                    };
                }"""
            )
        )
    labels = page.evaluate(
        """() => Array.from(document.querySelectorAll('button, input, select, textarea'))
            .map(el => el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || '')
            .filter(Boolean)
            .slice(0, 80)"""
    )
    contrast = page.evaluate(
        """() => {
            const body = window.getComputedStyle(document.body);
            return {color: body.color, background: body.backgroundColor};
        }"""
    )
    return {
        "focus_path": focused,
        "focus_visible": any(item.get("outline") not in {None, "none"} for item in focused),
        "labels": labels,
        "label_count": len(labels),
        "contrast": contrast,
    }


def run(url: str, output_dir: Path, report_path: Path, record_video: bool = False) -> dict[str, object]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit("Install Playwright first: pip install playwright && playwright install chromium") from exc

    screenshots: list[str] = []
    checks: dict[str, object] = {}
    with sync_playwright() as playwright:
        proxy_url = (
            os.getenv("HTTPS_PROXY") or os.getenv("https_proxy") or os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        )
        launch_kwargs = {"headless": True}
        if proxy_url:
            parsed = urlparse(proxy_url)
            proxy = {"server": f"{parsed.scheme}://{parsed.hostname}:{parsed.port}"}
            if parsed.username:
                proxy["username"] = unquote(parsed.username)
            if parsed.password:
                proxy["password"] = unquote(parsed.password)
            launch_kwargs["proxy"] = proxy
        browser = playwright.chromium.launch(**launch_kwargs)
        context_kwargs = {"viewport": {"width": 1440, "height": 1000}, "device_scale_factor": 1}
        if record_video:
            video_dir = output_dir / "video"
            video_dir.mkdir(parents=True, exist_ok=True)
            context_kwargs["record_video_dir"] = str(video_dir)
        context = browser.new_context(**context_kwargs)
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        _wake_app(page)
        _wait_for_text(page, "Ask a question in plain words", timeout=180_000)
        _wait_for_text(page, "Service promise and speed")
        checks["guided_home"] = True
        screenshots.append(_screenshot(page, output_dir, "01-guided-home.png"))

        # Sidebar and settings view.
        sidebar_button = page.get_by_role("button", name=re.compile("sidebar|menu", re.IGNORECASE))
        if sidebar_button.count():
            try:
                sidebar_button.first.click(timeout=3_000)
                page.wait_for_timeout(800)
            except Exception:
                pass
        screenshots.append(_screenshot(page, output_dir, "02-sidebar-settings.png"))

        _click_button(page, "Service promise and speed")
        _wait_for_text(page, "99.95%")
        _wait_for_text(page, "180 ms")
        checks["sla_evidence"] = True
        screenshots.append(_screenshot(page, output_dir, "03-sla-evidence.png"))

        grounding = page.get_by_text("See it in the PDF", exact=False)
        if grounding.count():
            grounding.first.click()
            page.wait_for_timeout(1_500)
            checks["pdf_grounding_opened"] = True
            screenshots.append(_screenshot(page, output_dir, "04-pdf-grounding.png"))
        else:
            checks["pdf_grounding_opened"] = False

        _click_button(page, "Question with no answer")
        _wait_for_text(page, "could not find a clear answer")
        checks["abstention"] = True
        screenshots.append(_screenshot(page, output_dir, "05-abstention.png"))

        body_text = page.locator("body").inner_text(timeout=30_000)
        checks["export_enabled"] = "Export (.md)" in body_text
        checks["session_usage_visible"] = bool(re.search(r"\d+\s*/\s*25", body_text))
        checks["honest_provider_status"] = "Source search only" in body_text or "Connected" in body_text

        _click_button(page, "Clear Chat")
        _wait_for_text(page, "Confirm clear")
        checks["clear_confirmation"] = True
        _click_button(page, "Confirm clear")
        _wait_for_text(page, "Undo clear chat")
        checks["undo_available"] = True
        _click_button(page, "Undo clear chat")
        _wait_for_text(page, "99.95%")
        checks["undo_restored"] = True

        checks["keyboard_accessibility"] = _keyboard_accessibility(page)

        mobile = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile_page = mobile.new_page()
        mobile_page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        _wake_app(mobile_page)
        _wait_for_text(mobile_page, "Ask a question in plain words", timeout=180_000)
        _wait_for_text(mobile_page, "Service promise and speed")
        screenshots.append(_screenshot(mobile_page, output_dir, "06-mobile-home.png"))
        _click_button(mobile_page, "Service promise and speed")
        _wait_for_text(mobile_page, "99.95%")
        screenshots.append(_screenshot(mobile_page, output_dir, "07-mobile-evidence.png"))
        checks["mobile_journey"] = True
        mobile.close()
        context.close()
        browser.close()

    report = {
        "url": url,
        "checks": checks,
        "screenshots": screenshots,
        "passed": all(
            checks.get(key) is True
            for key in (
                "guided_home",
                "sla_evidence",
                "abstention",
                "export_enabled",
                "clear_confirmation",
                "undo_available",
                "undo_restored",
                "mobile_journey",
            )
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "assets" / "screenshots")
    parser.add_argument("--report", type=Path, default=ROOT / "automation" / "live_journey_report.json")
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    report = run(args.url, args.output_dir, args.report, record_video=args.record_video)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
