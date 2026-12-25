"""Verify curated Nuvio plugin repository manifests and live upstream scraper JS URLs."""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PLUGINS_DIR = REPO_ROOT / "plugins"
MIN_JS_BYTES = 1000
GLOBAL_FORBIDDEN = ("videasy",)
LOW_BW_FORBIDDEN = ("uhdmovies", "4khdhub")


def fetch_url(url: str) -> tuple[int, int]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "nuvio-assets-plugin-checker/1.0",
            "Cache-Control": "no-cache",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        body = resp.read()
        return int(resp.status), len(body)


def main() -> int:
    manifests = sorted(PLUGINS_DIR.glob("*/manifest.json"))
    if not manifests:
        print(f"ERROR: No plugin manifests found under {PLUGINS_DIR}", file=sys.stderr)
        return 1

    errors: list[str] = []
    checked_urls: dict[str, tuple[int, int]] = {}

    for mpath in manifests:
        rel = mpath.relative_to(REPO_ROOT).as_posix()
        tier_name = mpath.parent.name
        raw_text = mpath.read_text(encoding="utf-8")
        lower_text = raw_text.lower()

        for banned in GLOBAL_FORBIDDEN:
            if banned in lower_text:
                errors.append(f"{rel}: contains forbidden term '{banned}'")

        if tier_name == "adult_25mbps":
            for banned in LOW_BW_FORBIDDEN:
                if banned in lower_text:
                    errors.append(f"{rel}: contains bandwidth-unsafe scraper '{banned}'")

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue

        scrapers = data.get("scrapers")
        if not isinstance(scrapers, list) or not scrapers:
            errors.append(f"{rel}: missing or empty 'scrapers' list")
            continue

        print(f"=== {rel} ({data.get('name', '?')} v{data.get('version', '?')}, {len(scrapers)} scrapers) ===")
        for scraper in scrapers:
            sid = str(scraper.get("id", "<missing>"))
            fname = str(scraper.get("filename", ""))
            enabled = scraper.get("enabled")

            if enabled is not True:
                errors.append(f"{rel} [{sid}]: enabled is {enabled!r}, expected True")
            if not fname.startswith("https://"):
                errors.append(f"{rel} [{sid}]: filename must be an absolute https:// URL, got {fname!r}")
                continue

            if fname in checked_urls:
                status, nbytes = checked_urls[fname]
            else:
                try:
                    status, nbytes = fetch_url(fname)
                except urllib.error.HTTPError as exc:
                    status, nbytes = exc.code, 0
                except Exception as exc:
                    errors.append(f"{rel} [{sid}]: request failed for {fname} ({exc})")
                    print(f"  FAIL {sid:12s} | ERROR {exc}")
                    continue
                checked_urls[fname] = (status, nbytes)

            ok = status == 200 and nbytes > MIN_JS_BYTES
            tag = "PASS" if ok else "FAIL"
            print(f"  {tag} {sid:12s} | HTTP {status} | {nbytes:7d} bytes | {fname}")
            if not ok:
                errors.append(f"{rel} [{sid}]: expected HTTP 200 and > {MIN_JS_BYTES} bytes, got HTTP {status} ({nbytes} bytes)")

    if errors:
        print("\nPLUGIN CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"\nALL PLUGIN CHECKS PASSED ({len(manifests)} manifests, {len(checked_urls)} unique upstream JS URLs, 0 forbidden scrapers).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
