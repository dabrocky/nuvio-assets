#!/usr/bin/env python3
"""
Refresh Australian Free-to-Air (5 Adult + 4 Kids) and Spotlight Trending (Movies + TV)
dynamic_billboard artwork in-place for dabrocky/nuvio-assets.

Preserves all existing *.logo.png and binge.* assets untouched.
Reads TMDB_API_KEY exclusively from environment variables (never hardcoded).
"""

import argparse
import datetime
import io
import json
import os
import pathlib
import sys
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_FILE = REPO_ROOT / "au_fta_state.json"

TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "").strip()
if not TMDB_API_KEY:
    print("ERROR: TMDB_API_KEY environment variable is required.", file=sys.stderr)
    sys.exit(1)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "nuvio-assets-bot/2.0"})

EXCLUDE_GENRES_ADULT = "99,10763,10767,10764,10766,16"  # Doc, News, Talk, Reality, Soap, Animation

# Adult AU Free-to-Air TMDB watch providers (region AU)
ADULT_FTA_SPECS = [
    ("abc_iview",     135, "abc_iview.logo.png",     (18, 86, 84),  540, 175, [(79243, "Mystery Road"), (130842, "The Newsreader"), (121040, "Fisk")]),
    ("sbs_on_demand", 132, "sbs_on_demand.logo.png", (90, 74, 16),  470, 185, [(69478, "The Handmaid's Tale"), (63639, "The Expanse"), (60585, "Bosch")]),
    ("7plus",         246, "7plus.logo.png",         (98, 16, 22),  360, 195, [(79744, "The Rookie"), (2734, "Law & Order: SVU"), (1431, "CSI")]),
    ("9now",          378, "9now.logo.png",          (14, 72, 108), 540, 160, [(44006, "Chicago Fire"), (688, "The West Wing"), (18165, "The Vampire Diaries")]),
    ("10",             82, "10.logo.png",            (18, 46, 118), 340, 200, [(157950, "NCIS: Sydney"), (4614, "NCIS"), (80748, "FBI")]),
]

# Kids AU Free-to-Air specs (PG/family/animated headliners on each AU provider)
KIDS_FTA_SPECS = [
    ("abc_iview_kids", 135, "abc_kids.logo.png", (98, 28, 32),  370, 210, [("tv", 82728, "Bluey"), ("tv", 60572, "Pokemon")]),
    ("7plus_kids",     246, "7plus.logo.png",    (98, 16, 22),  360, 195, [("movie", 10191, "How to Train Your Dragon"), ("movie", 808, "Shrek")]),
    ("9now_kids",      378, "9now.logo.png",     (14, 72, 108), 540, 160, [("movie", 116149, "Paddington"), ("movie", 346648, "Paddington 2")]),
    ("10_kids",         82, "10.logo.png",       (18, 46, 118), 340, 200, [("tv", 246, "Avatar: The Last Airbender"), ("tv", 57532, "PAW Patrol")]),
]


def tmdb_get(path, params=None):
    q = {"api_key": TMDB_API_KEY}
    if params:
        q.update(params)
    r = SESSION.get(f"https://api.themoviedb.org/3{path}", params=q, timeout=20)
    r.raise_for_status()
    return r.json()


def best_textfree_backdrop(media_type, tmdb_id):
    imgs = tmdb_get(f"/{media_type}/{tmdb_id}/images", {"include_image_language": "null"})
    bds = [b for b in imgs.get("backdrops", []) if b.get("iso_639_1") is None and b.get("width", 0) >= 1920]
    bds.sort(key=lambda b: (b.get("vote_average", 0) * min(b.get("vote_count", 1), 20), b.get("width", 0)), reverse=True)
    if bds:
        return bds[0]["file_path"]
    return None


def download_image(file_path):
    r = SESSION.get(f"https://image.tmdb.org/t/p/original{file_path}", timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def fit_16x9(im, w=1920, h=1080):
    iw, ih = im.size
    tr, cr = w / h, iw / ih
    if abs(cr - tr) > 0.008:
        if cr > tr:
            nw = int(round(ih * tr))
            im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = int(round(iw / tr))
            im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
    return im.resize((w, h), Image.Resampling.LANCZOS)


def apply_billboard_vignette(rgb_im, tint_rgb, tint_strength=0.22):
    w, h = rgb_im.size
    arr = np.array(rgb_im, dtype=np.float32)
    y_norm, x_norm = np.mgrid[0:h, 0:w].astype(np.float32)
    x_norm /= w
    y_norm /= h
    bot_fade = np.clip((y_norm - 0.42) / 0.58, 0.0, 1.0) ** 1.55
    left_fade = np.clip((0.56 - x_norm) / 0.56, 0.0, 1.0) ** 1.55
    cx = (x_norm - 0.58) / 0.65
    cy = (y_norm - 0.44) / 0.62
    rad = np.clip(np.sqrt(cx * cx + cy * cy) - 0.56, 0.0, 1.0) ** 1.45
    darkness = 1.0 - np.clip(0.88 * bot_fade + 0.68 * left_fade * (0.35 + 0.65 * bot_fade) + 0.52 * rad, 0.0, 0.94)
    arr *= darkness[:, :, None]
    t = np.array(tint_rgb, dtype=np.float32)
    g = np.exp(-((x_norm - 0.12) ** 2 / 0.065 + (y_norm - 0.88) ** 2 / 0.055)) * tint_strength
    arr = np.clip(arr + g[:, :, None] * t[None, None, :], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def composite_white_logo(base_rgb, logo_path, max_w, max_h):
    w, h = base_rgb.size
    logo = Image.open(logo_path).convert("RGBA")
    bbox = logo.getbbox()
    trimmed = logo.crop(bbox) if bbox else logo
    tw, th = trimmed.size
    scale = min(max_w / tw, max_h / th)
    nw, nh = max(1, int(round(tw * scale))), max(1, int(round(th * scale)))
    scaled = trimmed.resize((nw, nh), Image.Resampling.LANCZOS)
    _, _, _, a = scaled.split()
    white = Image.merge("RGBA", (Image.new("L", (nw, nh), 255), Image.new("L", (nw, nh), 255), Image.new("L", (nw, nh), 255), a))
    sh_a = a.filter(ImageFilter.GaussianBlur(radius=14)).point(lambda p: int(p * 0.90))
    sh = Image.merge("RGBA", (Image.new("L", (nw, nh), 0), Image.new("L", (nw, nh), 0), Image.new("L", (nw, nh), 0), sh_a))
    px, py = 112, h - 112 - nh
    canvas = base_rgb.convert("RGBA")
    canvas.alpha_composite(sh, (px, py + 5))
    canvas.alpha_composite(white, (px, py))
    return canvas.convert("RGB")


def find_font(candidates, size):
    for fp in candidates:
        if pathlib.Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def composite_bold_title(base_rgb, lines, eyebrow):
    w, h = base_rgb.size
    font_main = find_font([
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ], 104)
    font_eye = find_font([
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        r"C:\Windows\Fonts\Inter-SemiBold.ttf",
    ], 34)
    txt_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(txt_layer)
    lhs = [draw.textbbox((0, 0), ln, font=font_main)[3] - draw.textbbox((0, 0), ln, font=font_main)[1] for ln in lines]
    gap = 18
    total_h = sum(lhs) + gap * (len(lines) - 1)
    y_cur = h - 108 - total_h
    ey_bb = draw.textbbox((0, 0), eyebrow, font=font_eye)
    draw.text((115, y_cur - (ey_bb[3] - ey_bb[1]) - 24), eyebrow, font=font_eye, fill=(215, 222, 232, 225))
    for ln, lh in zip(lines, lhs):
        bb = draw.textbbox((0, 0), ln, font=font_main)
        draw.text((112 - bb[0], y_cur - bb[1]), ln, font=font_main, fill=(255, 255, 255, 255))
        y_cur += lh + gap
    _, _, _, a = txt_layer.split()
    sh_a = a.filter(ImageFilter.GaussianBlur(radius=16)).point(lambda p: int(p * 0.92))
    sh = Image.merge("RGBA", (Image.new("L", (w, h), 0), Image.new("L", (w, h), 0), Image.new("L", (w, h), 0), sh_a))
    canvas = base_rgb.convert("RGBA")
    canvas.alpha_composite(sh, (0, 6))
    canvas.alpha_composite(txt_layer, (0, 0))
    return canvas.convert("RGB")


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"recent_by_slug": {}, "current": {}}


def pick_fta_candidate(slug, prov_id, fallbacks, recent_ids, kids=False):
    cands = []
    if kids:
        for mtype, genres in [("tv", "10762"), ("movie", "16,10751")]:
            res = tmdb_get(f"/discover/{mtype}", {
                "watch_region": "AU",
                "with_watch_providers": str(prov_id),
                "with_original_language": "en",
                "with_genres": genres,
                "include_adult": "false",
                "sort_by": "popularity.desc",
                "vote_count.gte": "80",
            }).get("results", [])
            for r in res[:8]:
                cands.append((mtype, r["id"], r.get("name") or r.get("title")))
        cands.extend(fallbacks)
    else:
        res = tmdb_get("/discover/tv", {
            "watch_region": "AU",
            "with_watch_providers": str(prov_id),
            "with_original_language": "en",
            "without_genres": EXCLUDE_GENRES_ADULT,
            "include_adult": "false",
            "sort_by": "popularity.desc",
            "vote_count.gte": "80",
        }).get("results", [])
        for r in res[:12]:
            cands.append(("tv", r["id"], r.get("name")))
        for tid, nm in fallbacks:
            cands.append(("tv", tid, nm))

    # Prefer fresh candidates not in recent_ids; fall back to full list if exhausted
    ordered = [c for c in cands if f"{c[0]}:{c[1]}" not in recent_ids] + [c for c in cands if f"{c[0]}:{c[1]}" in recent_ids]
    for mtype, tid, nm in ordered:
        fp = best_textfree_backdrop(mtype, tid)
        if fp:
            return mtype, tid, nm, fp
    raise RuntimeError(f"No valid 1920x1080 text-free still found for {slug}")


def pick_trending_candidate(media_type, recent_ids):
    items = tmdb_get(f"/trending/{media_type}/week").get("results", [])
    cands = [(media_type, it["id"], it.get("title") or it.get("name")) for it in items if it.get("original_language") == "en" and 16 not in (it.get("genre_ids") or [])]
    ordered = [c for c in cands if f"{c[0]}:{c[1]}" not in recent_ids] + [c for c in cands if f"{c[0]}:{c[1]}" in recent_ids]
    for mtype, tid, nm in ordered:
        fp = best_textfree_backdrop(mtype, tid)
        if fp:
            return mtype, tid, nm, fp
    raise RuntimeError(f"No valid trending {media_type} still found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Select and validate without overwriting repo files")
    args = parser.parse_args()

    state = load_state()
    recent_map = state.setdefault("recent_by_slug", {})
    current_map = state.setdefault("current", {})

    # 1. Adult + Kids AU FTA tiles
    for is_kids, specs in [(False, ADULT_FTA_SPECS), (True, KIDS_FTA_SPECS)]:
        for slug, prov_id, logo_name, tint, mw, mh, fallbacks in specs:
            logo_path = REPO_ROOT / logo_name
            if not logo_path.exists():
                print(f"SKIP {slug}: missing logo {logo_name}")
                continue
            recent = recent_map.get(slug, [])
            mtype, tid, title, fp = pick_fta_candidate(slug, prov_id, fallbacks, recent, kids=is_kids)
            print(f"SELECT {slug:16s} -> {title} ({mtype}:{tid})")
            if not args.dry_run:
                still = fit_16x9(download_image(fp))
                bg = ImageEnhance.Contrast(apply_billboard_vignette(still, tint, 0.22)).enhance(1.06)
                cov = composite_white_logo(ImageEnhance.Contrast(apply_billboard_vignette(still, tint, 0.24)).enhance(1.08), logo_path, mw, mh)
                cov.save(REPO_ROOT / f"{slug}.cover.webp", format="WEBP", quality=86, method=6)
                bg.save(REPO_ROOT / f"{slug}.backdrop.webp", format="WEBP", quality=85, method=6)
                key = f"{mtype}:{tid}"
                recent_map[slug] = ([k for k in recent if k != key] + [key])[-4:]
                current_map[slug] = {"id": key, "title": title}

    # 2. Spotlight Trending Movies & Trending TV
    for slug, mtype, lines, tint in [
        ("trending_movies", "movie", ["TRENDING", "MOVIES"], (105, 38, 28)),
        ("trending_tv",     "tv",    ["TRENDING", "TV"],     (24, 68, 108)),
    ]:
        recent = recent_map.get(slug, [])
        mt, tid, title, fp = pick_trending_candidate(mtype, recent)
        print(f"SELECT {slug:16s} -> {title} ({mt}:{tid})")
        if not args.dry_run:
            still = fit_16x9(download_image(fp))
            bg = ImageEnhance.Contrast(apply_billboard_vignette(still, tint, 0.20)).enhance(1.06)
            cov = composite_bold_title(ImageEnhance.Contrast(apply_billboard_vignette(still, tint, 0.22)).enhance(1.08), lines, "SPOTLIGHT")
            cov.save(REPO_ROOT / f"{slug}.cover.webp", format="WEBP", quality=86, method=6)
            bg.save(REPO_ROOT / f"{slug}.backdrop.webp", format="WEBP", quality=85, method=6)
            key = f"{mt}:{tid}"
            recent_map[slug] = ([k for k in recent if k != key] + [key])[-4:]
            current_map[slug] = {"id": key, "title": title}

    if not args.dry_run:
        state["last_updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        STATE_FILE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print("UPDATED au_fta_state.json and all 11 dynamic_billboard tile pairs cleanly!")
    else:
        print("DRY RUN PASSED!")


if __name__ == "__main__":
    main()
