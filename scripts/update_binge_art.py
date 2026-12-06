"""Automatically refresh Binge AU dynamic_billboard cover, backdrop, and focus GIF."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import requests
from PIL import Image, ImageChops, ImageEnhance, ImageFilter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "binge_state.json"
LOGO_PATH = REPO_ROOT / "binge.logo.png"
COVER_OUT = REPO_ROOT / "binge.cover.webp"
BACKDROP_OUT = REPO_ROOT / "binge.backdrop.webp"
GIF_OUT = REPO_ROOT / "binge.focus.gif"

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_ORIG = "https://image.tmdb.org/t/p/original"
BINGE_AU_PROVIDER_ID = "385"
EXCLUDED_GENRES = "99,10763,10767,10764,10766"  # Doc, News, Talk, Reality, Soap
MAX_RECENT_IDS = 6
MAX_GIF_BYTES = 800 * 1024  # Strictly <= 800 KB

# Match Xperience dynamic_billboard resting geometry (1920x1080 + crisp bottom-left white logo)
OUT_W = 1920
OUT_H = 1080
LOGO_X = 116
LOGO_BOT_MARGIN = 118
LOGO_TARGET_W = 600


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh Binge AU dynamic_billboard artwork.")
    parser.add_argument(
        "--force-id",
        default="",
        help="Optional TMDB override e.g. 'movie:550' or 'tv:1399'. Empty string is ignored.",
    )
    return parser.parse_args()


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("recent_ids", [])
                return data
        except Exception:
            pass
    return {"recent_ids": []}


def save_state(primary: dict, featured: list[dict], recent_ids: list[str]) -> None:
    payload = {
        "last_updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_title": {
            "id": primary["key"],
            "media_type": primary["media_type"],
            "title": primary["title"],
            "year": primary["year"],
        },
        "gif_titles": [
            {
                "id": item["key"],
                "media_type": item["media_type"],
                "title": item["title"],
                "year": item["year"],
            }
            for item in featured
        ],
        "recent_ids": recent_ids[-MAX_RECENT_IDS:],
    }
    STATE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tmdb_get(session: requests.Session, api_key: str, path: str, **params) -> dict:
    query = {"api_key": api_key, **params}
    resp = session.get(f"{TMDB_API_BASE}{path}", params=query, timeout=25)
    resp.raise_for_status()
    return resp.json()


def normalize_candidate(media_type: str, item: dict) -> dict:
    mid = int(item["id"])
    title = (item.get("title") or item.get("name") or f"{media_type}-{mid}").strip()
    date_str = item.get("release_date") or item.get("first_air_date") or ""
    year = date_str[:4] if len(date_str) >= 4 else ""
    return {
        "key": f"{media_type}:{mid}",
        "media_type": media_type,
        "tmdb_id": mid,
        "title": title,
        "year": year,
        "popularity": float(item.get("popularity") or 0.0),
        "fallback_backdrop": item.get("backdrop_path"),
    }


def fetch_discover_candidates(session: requests.Session, api_key: str) -> list[dict]:
    """Query top Binge AU Movies and TV series and interleave cleanly by popularity."""
    movies: list[dict] = []
    tv_shows: list[dict] = []
    for media_type, bucket in [("movie", movies), ("tv", tv_shows)]:
        for page in (1, 2):
            data = tmdb_get(
                session,
                api_key,
                f"/discover/{media_type}",
                watch_region="AU",
                with_watch_providers=BINGE_AU_PROVIDER_ID,
                with_original_language="en",
                sort_by="popularity.desc",
                include_adult="false",
                **{"vote_count.gte": 150, "without_genres": EXCLUDED_GENRES, "page": page},
            )
            for raw in data.get("results", []):
                bucket.append(normalize_candidate(media_type, raw))

    # Interleave Movie #1, TV #1, Movie #2, TV #2 so high TV popularity never crowds out flagship Movies
    interleaved: list[dict] = []
    seen: set[str] = set()
    for i in range(max(len(movies), len(tv_shows))):
        for bucket in (movies, tv_shows):
            if i < len(bucket):
                c = bucket[i]
                if c["key"] not in seen:
                    seen.add(c["key"])
                    interleaved.append(c)
    return interleaved


def resolve_forced_candidate(session: requests.Session, api_key: str, force_id: str) -> dict:
    raw = force_id.strip().lower()
    if ":" not in raw:
        raise ValueError(f"--force-id must look like 'movie:12345' or 'tv:67890', got {force_id!r}")
    media_type, id_str = raw.split(":", 1)
    if media_type not in ("movie", "tv") or not id_str.isdigit():
        raise ValueError(f"--force-id must use movie:<digits> or tv:<digits>, got {force_id!r}")
    details = tmdb_get(session, api_key, f"/{media_type}/{int(id_str)}")
    return normalize_candidate(media_type, details)


def fetch_best_still(session: requests.Session, api_key: str, cand: dict) -> Image.Image | None:
    """Download the best moody text-free 16:9 backdrop image for a candidate."""
    imgs = tmdb_get(
        session,
        api_key,
        f"/{cand['media_type']}/{cand['tmdb_id']}/images",
        include_image_language="null",
    )
    backdrops = imgs.get("backdrops", [])

    # Tier 1: pure text-free (iso_639_1 is None), >= 1920px wide, 16:9 (1.70..1.85)
    tier1 = [
        b for b in backdrops
        if b.get("iso_639_1") is None
        and b.get("width", 0) >= 1920
        and 1.70 <= (b.get("width", 0) / max(b.get("height", 1), 1)) <= 1.85
    ]
    # Tier 2: text-free, >= 1280px wide, widescreen
    tier2 = [
        b for b in backdrops
        if b.get("iso_639_1") is None
        and b.get("width", 0) >= 1280
        and 1.70 <= (b.get("width", 0) / max(b.get("height", 1), 1)) <= 1.85
    ]
    chosen_list = tier1 or tier2
    chosen_list.sort(
        key=lambda b: (b.get("vote_average", 0.0), b.get("vote_count", 0), b.get("width", 0)),
        reverse=True,
    )

    candidate_paths = [b["file_path"] for b in chosen_list[:5] if b.get("file_path")]
    if not candidate_paths and cand.get("fallback_backdrop"):
        candidate_paths = [cand["fallback_backdrop"]]

    best_dark: Image.Image | None = None
    best_fallback: Image.Image | None = None
    for fpath in candidate_paths:
        resp = session.get(f"{TMDB_IMG_ORIG}{fpath}", timeout=30)
        if resp.status_code != 200:
            continue
        im = Image.open(io.BytesIO(resp.content)).convert("RGB")
        if im.width < 1280 or im.height < 720:
            continue
        # Measure overall luminance so bright white studio promo sheets don't clash with dark billboard tiles
        thumb = im.resize((64, 36)).convert("L")
        mean_luma = sum(thumb.getdata()) / (64.0 * 36.0)
        if mean_luma <= 140.0:
            best_dark = im
            break
        if best_fallback is None:
            best_fallback = im
    return best_dark or best_fallback


def fit_16x9(im: Image.Image, w: int, h: int) -> Image.Image:
    iw, ih = im.size
    target_r = w / h
    cur_r = iw / ih
    if abs(cur_r - target_r) > 0.01:
        if cur_r > target_r:
            nw = int(round(ih * target_r))
            x0 = (iw - nw) // 2
            im = im.crop((x0, 0, x0 + nw, ih))
        else:
            nh = int(round(iw / target_r))
            y0 = (ih - nh) // 2
            im = im.crop((0, y0, iw, y0 + nh))
    return im.resize((w, h), Image.Resampling.LANCZOS)


def make_vignette_overlays(w: int, h: int) -> tuple[Image.Image, Image.Image]:
    """Build smooth billboard darkness mask and subtle bottom-left Binge plum-rose edge tint."""
    mw, mh = 160, 90
    dark_bytes = bytearray(mw * mh)
    tint_bytes = bytearray(mw * mh)
    for y in range(mh):
        yn = y / (mh - 1)
        bot_fade = max(0.0, min(1.0, (yn - 0.45) / 0.55)) ** 1.6
        for x in range(mw):
            xn = x / (mw - 1)
            left_fade = max(0.0, min(1.0, (0.55 - xn) / 0.55)) ** 1.5
            cx = (xn - 0.58) / 0.65
            cy = (yn - 0.46) / 0.62
            rad = max(0.0, min(1.0, math.sqrt(cx * cx + cy * cy) - 0.55)) ** 1.4

            alpha_dark = min(0.94, 0.86 * bot_fade + 0.70 * left_fade * (0.38 + 0.62 * bot_fade) + 0.60 * rad)
            dark_bytes[y * mw + x] = int(round(alpha_dark * 255))

            glow = math.exp(-(((xn - 0.12) ** 2) / 0.06 + ((yn - 0.88) ** 2) / 0.05)) * 0.22
            tint_bytes[y * mw + x] = int(round(min(1.0, glow) * 255))

    dark_alpha = Image.frombytes("L", (mw, mh), bytes(dark_bytes)).resize((w, h), Image.Resampling.BICUBIC)
    dark_layer = Image.merge("RGBA", (
        Image.new("L", (w, h), 0),
        Image.new("L", (w, h), 0),
        Image.new("L", (w, h), 0),
        dark_alpha,
    ))

    tint_alpha = Image.frombytes("L", (mw, mh), bytes(tint_bytes)).resize((w, h), Image.Resampling.BICUBIC)
    tint_layer = Image.merge("RGBA", (
        Image.new("L", (w, h), 44),
        Image.new("L", (w, h), 12),
        Image.new("L", (w, h), 32),
        tint_alpha,
    ))
    return dark_layer, tint_layer


def apply_billboard_look(
    rgb_im: Image.Image,
    overlays: tuple[Image.Image, Image.Image],
    contrast: float = 1.07,
) -> Image.Image:
    dark_layer, tint_layer = overlays
    base = rgb_im.convert("RGBA")
    base = Image.alpha_composite(base, dark_layer)
    base = Image.alpha_composite(base, tint_layer)
    return ImageEnhance.Contrast(base.convert("RGB")).enhance(contrast)


def composite_white_logo(
    base_rgb: Image.Image,
    logo_rgba: Image.Image,
    target_w: int = LOGO_TARGET_W,
    x_pos: int = LOGO_X,
    bot_margin: int = LOGO_BOT_MARGIN,
) -> Image.Image:
    w, h = base_rgb.size
    bbox = logo_rgba.getbbox()
    trimmed = logo_rgba.crop(bbox) if bbox else logo_rgba
    tw, th = trimmed.size
    new_w = int(round(target_w * (w / float(OUT_W))))
    new_h = int(round(th * (new_w / float(tw))))
    scaled = trimmed.resize((new_w, new_h), Image.Resampling.LANCZOS)
    _, _, _, alpha = scaled.split()

    white_logo = Image.merge("RGBA", (
        Image.new("L", (new_w, new_h), 255),
        Image.new("L", (new_w, new_h), 255),
        Image.new("L", (new_w, new_h), 255),
        alpha,
    ))
    blur_r = max(2, int(round(12 * w / float(OUT_W))))
    shadow_alpha = alpha.filter(ImageFilter.GaussianBlur(radius=blur_r)).point(lambda p: int(p * 0.88))
    shadow = Image.merge("RGBA", (
        Image.new("L", (new_w, new_h), 0),
        Image.new("L", (new_w, new_h), 0),
        Image.new("L", (new_w, new_h), 0),
        shadow_alpha,
    ))

    px = int(round(x_pos * (w / float(OUT_W))))
    py = h - int(round(bot_margin * (h / float(OUT_H)))) - new_h

    canvas = base_rgb.convert("RGBA")
    canvas.alpha_composite(shadow, (px, py + max(1, int(round(4 * h / float(OUT_H))))))
    canvas.alpha_composite(white_logo, (px, py))
    return canvas.convert("RGB")


def make_rose_pulse_layer(w: int, h: int, strength: float) -> Image.Image:
    mw, mh = 128, 72
    alpha_bytes = bytearray(mw * mh)
    for y in range(mh):
        yn = y / (mh - 1)
        for x in range(mw):
            xn = x / (mw - 1)
            corner = math.exp(-(((xn - 0.12) ** 2) / 0.02 + ((yn - 0.88) ** 2) / 0.015))
            alpha_bytes[y * mw + x] = int(round(min(1.0, corner * strength) * 255))
    alpha = Image.frombytes("L", (mw, mh), bytes(alpha_bytes)).resize((w, h), Image.Resampling.BICUBIC)
    return Image.merge("RGBA", (
        Image.new("L", (w, h), 175),
        Image.new("L", (w, h), 24),
        Image.new("L", (w, h), 96),
        alpha,
    ))


def encode_focus_gif(stills: list[Image.Image], logo_rgba: Image.Image) -> tuple[int, int, int, int]:
    """Generate 3-still animated GIF with automatic quality-preset fallback to guarantee <= 800 KB."""
    # Presets step down cleanly only if ffmpeg output exceeds MAX_GIF_BYTES
    presets = [
        # (w, h, fps, hold_frames, fade_frames, zoom_amp, max_colors, dither_expr)
        (512, 288, 16, 12, 5, 0.025, 96, "none"),
        (512, 288, 16, 13, 4, 0.0, 112, "none"),
        (512, 288, 16, 13, 4, 0.0, 96, "none"),
        (480, 270, 16, 13, 4, 0.0, 96, "none"),
        (480, 270, 16, 13, 4, 0.0, 80, "none"),
        (448, 252, 16, 13, 4, 0.0, 80, "none"),
        (416, 234, 14, 11, 3, 0.0, 72, "none"),
    ]

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        for gw, gh, fps, hold_n, fade_n, zoom_amp, max_colors, dither in presets:
            for old in tmp_dir.glob("*.png"):
                old.unlink()

            overlays = make_vignette_overlays(gw, gh)
            hi_w, hi_h = int(round(gw * 1.15)), int(round(gh * 1.15))
            hi_overlays = make_vignette_overlays(hi_w, hi_h)

            if zoom_amp > 0:
                hi_stills = [apply_billboard_look(fit_16x9(s, hi_w, hi_h), hi_overlays, 1.08) for s in stills]
                lo_stills = [im.resize((gw, gh), Image.Resampling.LANCZOS) for im in hi_stills]
            else:
                hi_stills = []
                lo_stills = [apply_billboard_look(fit_16x9(s, gw, gh), overlays, 1.08) for s in stills]

            # Build 4 quantized rose-glow corner overlays (subtle smooth focus pulse)
            pulse_steps = 4
            pulse_layers = [make_rose_pulse_layer(gw, gh, 0.24 * (i / pulse_steps)) for i in range(pulse_steps + 1)]

            seg_frames = hold_n + fade_n
            n_stills = len(lo_stills)
            total_frames = seg_frames * n_stills

            for f in range(total_frames):
                seg_idx = f // seg_frames
                local_f = f % seg_frames
                next_idx = (seg_idx + 1) % n_stills

                if zoom_amp > 0 and local_f < hold_n:
                    scale = 1.0 + zoom_amp * (local_f / max(hold_n - 1, 1))
                    src = hi_stills[seg_idx]
                    cw = int(round(src.width / scale))
                    ch = int(round(src.height / scale))
                    x0 = int(round((src.width - cw) * 0.56))
                    y0 = int(round((src.height - ch) * 0.46))
                    base = src.crop((x0, y0, x0 + cw, y0 + ch)).resize((gw, gh), Image.Resampling.BILINEAR)
                elif local_f < hold_n:
                    base = lo_stills[seg_idx]
                else:
                    t = (local_f - hold_n + 1) / float(fade_n + 1)
                    alpha = 0.5 - 0.5 * math.cos(math.pi * t)
                    src_a = lo_stills[seg_idx]
                    if zoom_amp > 0:
                        src = hi_stills[seg_idx]
                        cw = int(round(src.width / (1.0 + zoom_amp)))
                        ch = int(round(src.height / (1.0 + zoom_amp)))
                        x0 = int(round((src.width - cw) * 0.56))
                        y0 = int(round((src.height - ch) * 0.46))
                        src_a = src.crop((x0, y0, x0 + cw, y0 + ch)).resize((gw, gh), Image.Resampling.BILINEAR)
                    base = Image.blend(src_a, lo_stills[next_idx], alpha)

                # Quantized subtle pulse behind bottom-left BINGE wordmark
                raw_p = 0.5 - 0.5 * math.cos(2.0 * math.pi * (f / float(total_frames)))
                step_idx = min(pulse_steps, int(round(raw_p * pulse_steps)))
                if step_idx > 0:
                    base = Image.alpha_composite(base.convert("RGBA"), pulse_layers[step_idx]).convert("RGB")

                framed = composite_white_logo(base, logo_rgba)
                framed.save(tmp_dir / f"f_{f:03d}.png")

            pal_path = tmp_dir / "palette.png"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%03d.png"),
                    "-vf", f"palettegen=max_colors={max_colors}:stats_mode=diff",
                    str(pal_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%03d.png"),
                    "-i", str(pal_path),
                    "-lavfi", f"paletteuse=dither={dither}:diff_mode=rectangle",
                    "-loop", "0",
                    str(GIF_OUT),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            size_bytes = GIF_OUT.stat().st_size
            print(f"GIF attempt {gw}x{gh} @ {fps}fps colors={max_colors} dither={dither}: {size_bytes} bytes")
            if size_bytes <= MAX_GIF_BYTES:
                return gw, gh, fps, size_bytes

    raise RuntimeError(f"Could not compress {GIF_OUT.name} under {MAX_GIF_BYTES} bytes")


def validate_outputs() -> None:
    assert LOGO_PATH.exists() and LOGO_PATH.stat().st_size > 0, "Missing or empty binge.logo.png"
    for path, expected_size in [(COVER_OUT, (OUT_W, OUT_H)), (BACKDROP_OUT, (OUT_W, OUT_H))]:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty {path.name}"
        with Image.open(path) as im:
            im.load()
            assert im.size == expected_size, f"{path.name} expected {expected_size}, got {im.size}"

    assert GIF_OUT.exists(), "Missing binge.focus.gif"
    gif_bytes = GIF_OUT.stat().st_size
    assert 0 < gif_bytes <= MAX_GIF_BYTES, f"binge.focus.gif size {gif_bytes} exceeds {MAX_GIF_BYTES}"
    with Image.open(GIF_OUT) as gm:
        gm.seek(0)
        assert getattr(gm, "n_frames", 1) >= 20, "binge.focus.gif expected >= 20 animation frames"


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("TMDB_API_KEY", "").strip()
    if not api_key:
        print("ERROR: TMDB_API_KEY environment variable is required.", file=sys.stderr)
        return 1
    if not LOGO_PATH.exists():
        print(f"ERROR: Required logo asset not found at {LOGO_PATH}", file=sys.stderr)
        return 1

    state = load_state()
    recent_ids: list[str] = [str(x) for x in state.get("recent_ids", [])]
    recent_set = set(recent_ids[-MAX_RECENT_IDS:])

    session = requests.Session()
    discover_list = fetch_discover_candidates(session, api_key)

    fresh = [c for c in discover_list if c["key"] not in recent_set]
    stale_fallback = [c for c in discover_list if c["key"] in recent_set]
    # Preserve oldest-used order on fallback if fresh candidates < 3
    recent_rank = {rid: idx for idx, rid in enumerate(recent_ids[-MAX_RECENT_IDS:])}
    stale_fallback.sort(key=lambda c: recent_rank.get(c["key"], 999))
    ordered_pool = fresh + stale_fallback

    if args.force_id.strip():
        forced = resolve_forced_candidate(session, api_key, args.force_id)
        ordered_pool = [forced] + [c for c in ordered_pool if c["key"] != forced["key"]]

    featured: list[dict] = []
    stills: list[Image.Image] = []
    for cand in ordered_pool:
        img = fetch_best_still(session, api_key, cand)
        if img is None:
            continue
        featured.append(cand)
        stills.append(img)
        if len(stills) == 3:
            break

    if len(stills) < 3:
        raise RuntimeError(f"Expected 3 high-res stills for Binge AU, only retrieved {len(stills)}")

    primary = featured[0]
    hero_1920 = fit_16x9(stills[0], OUT_W, OUT_H)
    overlays_1920 = make_vignette_overlays(OUT_W, OUT_H)
    logo_rgba = Image.open(LOGO_PATH).convert("RGBA")

    # 1. binge.backdrop.webp (text-free 1920x1080 hero backdrop)
    backdrop_rgb = apply_billboard_look(hero_1920, overlays_1920, contrast=1.06)
    backdrop_rgb.save(BACKDROP_OUT, format="WEBP", quality=85, method=6)

    # 2. binge.cover.webp (dynamic_billboard 1920x1080 + crisp bottom-left white BINGE logo)
    cover_rgb = composite_white_logo(apply_billboard_look(hero_1920, overlays_1920, contrast=1.08), logo_rgba)
    cover_rgb.save(COVER_OUT, format="WEBP", quality=85, method=6)

    # 3. binge.focus.gif (smooth 3-still reel <= 800 KB)
    gw, gh, fps, gif_bytes = encode_focus_gif(stills, logo_rgba)

    validate_outputs()

    new_recent = [x for x in recent_ids if x != primary["key"]] + [primary["key"]]
    save_state(primary, featured, new_recent[-MAX_RECENT_IDS:])

    print(
        f"SUCCESS: Primary='{primary['title']} ({primary['year']})' [{primary['key']}] | "
        f"GIF Stills={[c['title'] for c in featured]} | "
        f"cover={COVER_OUT.stat().st_size}B backdrop={BACKDROP_OUT.stat().st_size}B "
        f"gif={gif_bytes}B ({gw}x{gh}@{fps}fps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
