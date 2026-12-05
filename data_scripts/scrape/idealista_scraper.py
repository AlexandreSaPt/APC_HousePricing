#!/usr/bin/env python3
"""
Idealista.pt HTML-only scraper - Porto Metropolitan Area / District (Portugal)

Setup:
    pip install playwright beautifulsoup4 lxml python-dotenv
    playwright install chromium

Usage (from the data_scripts folder):
    python idealista_scraper.py --max-listings 10 --output ../data/test_porto.csv
    python idealista_scraper.py --municipalities porto vila-nova-de-gaia maia gondomar
    python idealista_scraper.py --municipalities all --output ../data/porto_district_all.csv
    python idealista_scraper.py --operation arrendar
    python idealista_scraper.py --municipalities porto --by-municipality
    python idealista_scraper.py --force-rescan
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import signal
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

# --------------------------------------------------------------------------- #
# Machine & Discord Configuration
# --------------------------------------------------------------------------- #
PC_NAME = "ALEX_DESKTOP"

# Output folder for CSV and progress files (relative to this script) ./../raw_scrape_data
OUTPUT_DIR = Path(__file__).parent.parent / "raw_scrape_data"

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

DISCORD_PROGRESS_WEBHOOK = os.getenv("DISCORD_PROGRESS_WEBHOOK", "")
DISCORD_CAPTCHA_WEBHOOK = os.getenv("DISCORD_CAPTCHA_WEBHOOK", "")

# --------------------------------------------------------------------------- #
# Scraper Constants
# --------------------------------------------------------------------------- #
BASE = "https://www.idealista.pt"
SEP = "|"  # separator used inside the *_raw columns

DETAILS_SELECTOR = ".details-property"
FEATURE_COLUMNS_SELECTOR = (
    ".details-property-feature-one, "
    ".details-property-feature-two, "
    ".details-property-feature-three"
)

PORTO_MUNICIPALITIES = {
    # "porto": "Porto",
    # "vila-nova-de-gaia": "Vila Nova de Gaia",
    "matosinhos": "Matosinhos",
    "gondomar": "Gondomar",
    "maia": "Maia",
    "valongo": "Valongo",
    "vila-do-conde": "Vila do Conde",
    "povoa-de-varzim": "Póvoa de Varzim",
    "santo-tirso": "Santo Tirso",
    "trofa": "Trofa",
    "paredes": "Paredes",
    "penafiel": "Penafiel",
    "pacos-de-ferreira": "Paços de Ferreira",
    "lousada": "Lousada",
    "felgueiras": "Felgueiras",
    "amarante": "Amarante",
    "marco-de-canaveses": "Marco de Canaveses",
    "baiao": "Baião",
}

DEFAULT_METRO_SLUGS = list(PORTO_MUNICIPALITIES.keys())

# Seeded sub-divisions (freguesias) inside Porto municipality; used as fallback
# and merged with dynamically discovered sub-division URLs from Idealista.
PORTO_CITY_SUBDIVISIONS = {
    "aldoar-foz-do-douro-nevogilde": "Aldoar - Foz do Douro - Nevogilde",
    "bonfim": "Bonfim",
    "campanha": "Campanhã",
    "cedofeita-santo-ildefonso-se-miragaia-sao-nicolau-vitoria": (
        "Cedofeita - Santo Ildefonso - Sé - Miragaia - São Nicolau - Vitória"
    ),
    "lordelo-do-ouro-e-massarelos": "Lordelo do Ouro e Massarelos",
    "paranhos": "Paranhos",
    "ramalde": "Ramalde",
}

CSV_FIELDS = [
    "id",
    "url",
    "operation",
    "scraped_at",
    "title",
    "price_eur",
    "municipality",
    "location",
    "address_visibility",
    "specific_features_raw",
    "equipment_raw",
    "energy_class",
    "advertiser_comment",
]

BLOCKED_RESOURCE_TYPES = {"stylesheet", "image", "font", "media"}

BLOCKED_DOMAINS = (
    "google-analytics.com",
    "googletagmanager.com",
    "doubleclick.net",
    "facebook.net",
    "criteo.com",
    "hotjar.com",
    "tiktok.com",
)

log = logging.getLogger("idealista")


# --------------------------------------------------------------------------- #
# Completed Targets Tracking (.json)
# --------------------------------------------------------------------------- #
def canonical_target_key(operation: str, url: str) -> str:
    """Normalize (operation, url) into a deterministic key for completion tracking."""
    clean_url = url.rstrip("/") + "/"
    return f"{operation}:{clean_url}"


def load_completed_targets(path: Path) -> dict[str, dict]:
    """Load dictionary of targets that were already scraped until the last page."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("completed"), dict):
            return data["completed"]
    except Exception as e:
        log.warning("Could not read progress file %s (%s); starting fresh.", path, e)
    return {}


def save_completed_targets(path: Path, completed: dict[str, dict]):
    """Persist completed targets atomically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "completed_count": len(completed),
        "completed": completed,
    }
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def mark_target_completed(
    path: Path,
    completed: dict[str, dict],
    operation: str,
    muni_name: str,
    target_label: str,
    start_url: str,
    pages_scraped: int,
):
    key = canonical_target_key(operation, start_url)
    completed[key] = {
        "operation": operation,
        "municipality": muni_name,
        "target_label": target_label,
        "url": start_url.rstrip("/") + "/",
        "pages_scraped": pages_scraped,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_completed_targets(path, completed)


# --------------------------------------------------------------------------- #
# Persistent Timing & State (.txt)
# --------------------------------------------------------------------------- #
def default_state() -> dict:
    return {
        "runs": 0,
        "elapsed_s": 0.0,
        "pages": 0,
        "found": 0,
        "saved": 0,
        "skipped": 0,
        "failed": 0,
        "sleep_s": 0.0,
        "detail_fetch_s": 0.0,
        "search_fetch_s": 0.0,
        "parse_s": 0.0,
        "csv_s": 0.0,
    }


def load_timing_state(path: Path) -> dict:
    """Load previous cumulative timing/stats from the .txt file if present."""
    state = default_state()
    if not path.exists():
        return state

    text = path.read_text(encoding="utf-8")
    patterns = {
        "runs": (r"Total runs\s*:\s*(\d+)", int),
        "elapsed_s": (r"Total elapsed\s*:\s*([\d.]+)s", float),
        "pages": (r"Pages visited\s*:\s*(\d+)", int),
        "found": (r"Listings seen\s*:\s*(\d+)", int),
        "saved": (r"Saved \(new\)\s*:\s*(\d+)", int),
        "skipped": (r"Skipped \(dup\)\s*:\s*(\d+)", int),
        "failed": (r"Failed\s*:\s*(\d+)", int),
        "sleep_s": (r"1\.\s*Intentional sleep\s*:\s*([\d.]+)s", float),
        "detail_fetch_s": (r"2\.\s*Detail page fetch\s*:\s*([\d.]+)s", float),
        "search_fetch_s": (r"3\.\s*Search page fetch\s*:\s*([\d.]+)s", float),
        "parse_s": (r"4\.\s*BeautifulSoup\s*:\s*([\d.]+)s", float),
        "csv_s": (r"5\.\s*CSV disk write\s*:\s*([\d.]+)s", float),
    }
    for key, (pat, cast) in patterns.items():
        m = re.search(pat, text)
        if m:
            state[key] = cast(m.group(1))
    return state


def combine_state(
    base_state: dict,
    session_stats: dict,
    session_timers: dict,
    session_elapsed_s: float,
) -> dict:
    """Combine loaded historical state with the active session without mutating base_state."""
    return {
        "runs": base_state["runs"] + 1,
        "elapsed_s": base_state["elapsed_s"] + session_elapsed_s,
        "pages": base_state["pages"] + session_stats["pages"],
        "found": base_state["found"] + session_stats["found"],
        "saved": base_state["saved"] + session_stats["saved"],
        "skipped": base_state["skipped"] + session_stats["skipped"],
        "failed": base_state["failed"] + session_stats["failed"],
        "sleep_s": base_state["sleep_s"] + session_timers["sleep_s"],
        "detail_fetch_s": base_state["detail_fetch_s"] + session_timers["detail_fetch_s"],
        "search_fetch_s": base_state["search_fetch_s"] + session_timers["search_fetch_s"],
        "parse_s": base_state["parse_s"] + session_timers["parse_s"],
        "csv_s": base_state["csv_s"] + session_timers["csv_s"],
    }


def format_timing_report(cum: dict, csv_path: Path) -> str:
    total_s = cum["elapsed_s"]
    denom = max(total_s, 1e-6)
    tracked_s = (
        cum["sleep_s"]
        + cum["detail_fetch_s"]
        + cum["search_fetch_s"]
        + cum["parse_s"]
        + cum["csv_s"]
    )
    other_s = max(0.0, total_s - tracked_s)

    lines = [
        "=" * 72,
        f"IDEALISTA SCRAPER TIMING & PROGRESS STATE ({PC_NAME})",
        f"Last updated  : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"CSV file      : {csv_path.resolve()}",
        "=" * 72,
        f"Total runs    : {cum['runs']}",
        f"Total elapsed : {total_s:.1f}s ({total_s / 60:.2f} min)",
        f"Pages visited : {cum['pages']}",
        f"Listings seen : {cum['found']}",
        f"Saved (new)   : {cum['saved']}",
        f"Skipped (dup) : {cum['skipped']}",
        f"Failed        : {cum['failed']}",
        "TIMING BREAKDOWN:",
        f"  1. Intentional sleep : {cum['sleep_s']:7.1f}s ({100 * cum['sleep_s'] / denom:4.1f}%)",
        f"  2. Detail page fetch : {cum['detail_fetch_s']:7.1f}s ({100 * cum['detail_fetch_s'] / denom:4.1f}%)",
        f"  3. Search page fetch : {cum['search_fetch_s']:7.1f}s ({100 * cum['search_fetch_s'] / denom:4.1f}%)",
        f"  4. BeautifulSoup     : {cum['parse_s']:7.2f}s ({100 * cum['parse_s'] / denom:4.1f}%)",
        f"  5. CSV disk write    : {cum['csv_s']:7.2f}s ({100 * cum['csv_s'] / denom:4.1f}%)",
        f"  6. Browser/overhead  : {other_s:7.2f}s ({100 * other_s / denom:4.1f}%)",
        "=" * 72,
    ]
    return "\n".join(lines) + "\n"


def format_city_progress_block(
    city_progress: dict[str, dict],
    active_city: str | None = None,
    include_updated: bool = False,
) -> str:
    """
    Format per-city progress for Discord embeds, marking finished cities with a
    green checkmark (`✅`), the active city with `🔄`, and pending ones with `⬜`.
    """
    if not city_progress:
        return ""
    lines = []
    for city, info in city_progress.items():
        done = info.get("done", 0)
        total = info.get("total")
        if total is None:
            cached = info.get("cached", 0)
            detail = f"`{cached} cached`" if cached else "`pending`"
            icon = "🔄" if city == active_city else "⬜"
            is_done = False
        else:
            is_done = total == 0 or done >= total
            icon = "✅" if is_done else ("🔄" if city == active_city else "⬜")
            detail = f"`{done}/{total}`"
            if include_updated and "updated" in info:
                detail = f"`{done}/{total}` (updated `{info['updated']}`)"

        if city == active_city and not is_done:
            lines.append(f"{icon} **{city}** ({detail})")
        else:
            lines.append(f"{icon} {city} ({detail})")
    return "\n".join(lines)


def format_discord_timing_block(cum: dict) -> str:
    total_s = cum["elapsed_s"]
    denom = max(total_s, 1e-6)
    tracked_s = (
        cum["sleep_s"]
        + cum["detail_fetch_s"]
        + cum["search_fetch_s"]
        + cum["parse_s"]
        + cum["csv_s"]
    )
    other_s = max(0.0, total_s - tracked_s)
    return (
        "```text\n"
        f"Runs: {cum['runs']} | Elapsed: {total_s / 60:.2f} min ({total_s:.1f}s)\n"
        f"Saved: {cum['saved']} | Skipped: {cum['skipped']} | Failed: {cum['failed']} | Pages: {cum['pages']}\n"
        f"1. Sleep        : {cum['sleep_s']:7.1f}s ({100 * cum['sleep_s'] / denom:4.1f}%)\n"
        f"2. Detail fetch : {cum['detail_fetch_s']:7.1f}s ({100 * cum['detail_fetch_s'] / denom:4.1f}%)\n"
        f"3. Search fetch : {cum['search_fetch_s']:7.1f}s ({100 * cum['search_fetch_s'] / denom:4.1f}%)\n"
        f"4. Parse (BS4)  : {cum['parse_s']:7.2f}s ({100 * cum['parse_s'] / denom:4.1f}%)\n"
        f"5. CSV write    : {cum['csv_s']:7.2f}s ({100 * cum['csv_s'] / denom:4.1f}%)\n"
        f"6. Browser/misc : {other_s:7.2f}s ({100 * other_s / denom:4.1f}%)\n"
        "```"
    )


def save_timing_state(timing_path: Path, cum: dict, csv_path: Path):
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    report_txt = format_timing_report(cum, csv_path)
    timing_path.write_text(report_txt, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Discord Notifications
# --------------------------------------------------------------------------- #
def send_discord(
    webhook_url: str,
    title: str,
    description: str,
    color: int = 0x3498DB,
    ping_here: bool = False,
):
    """Send an embed notification to a Discord webhook without crashing on network errors."""
    if not webhook_url or not webhook_url.startswith("http"):
        return

    payload = {
        "username": f"Idealista Scraper ({PC_NAME})",
        "embeds": [
            {
                "title": f"[{PC_NAME}] {title}",
                "description": description[:4000],
                "color": color,
                "footer": {"text": f"Host: {PC_NAME} • {time.strftime('%Y-%m-%d %H:%M:%S')}"},
            }
        ],
    }
    if ping_here:
        payload["content"] = f"@here Action required on **{PC_NAME}**!"

    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "IdealistaScraper/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as e:
        log.warning("Failed to send Discord notification: %s", e)


def notify_progress(title: str, description: str, color: int = 0x2ECC71):
    send_discord(DISCORD_PROGRESS_WEBHOOK, title, description, color=color, ping_here=False)


def notify_captcha(title: str, description: str, color: int = 0xE74C3C, ping_here: bool = True):
    send_discord(DISCORD_CAPTCHA_WEBHOOK, title, description, color=color, ping_here=ping_here)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def setup_logging(logfile: str):
    fmt = "%(asctime)s | %(levelname)-7s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(logfile, encoding="utf-8"),
        ],
    )


def pause(lo: float, hi: float, why: str = "", timers: dict | None = None) -> float:
    t = random.uniform(lo, hi)
    log.debug("sleeping %.2fs %s", t, why)
    time.sleep(t)
    if timers is not None:
        timers["sleep_s"] += t
    return t


def norm(text: str | None) -> str:
    """Lowercase, no accents, single spaces."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip().lower()


def is_blocked(html: str, status: int | None = None) -> bool:
    if status in (403, 429, 503):
        return True
    if len(html) < 4000:
        return True

    soup = BeautifulSoup(html, "lxml")

    if (
        soup.select_one("article.item")
        or soup.select_one(DETAILS_SELECTOR)
        or soup.select_one(FEATURE_COLUMNS_SELECTOR)
    ):
        return False

    if soup.select_one('iframe[src*="captcha-delivery.com"], iframe[src*="datadome"]'):
        return True

    for tag in soup(["script", "style"]):
        tag.decompose()

    visible_text = norm(soup.get_text(" ", strip=True))
    return any(
        k in visible_text
        for k in (
            "access denied",
            "unusual activity",
            "pedido bloqueado",
            "demasiados pedidos",
            "acesso negado",
            "nao a um robot",
            "nos estamos a dirigir a si",
            "comportamento do navegador",
            "just a moment",
        )
    )


def safe_goto(
    page,
    url: str,
    asset_state: dict,
    wait_selector: str,
    retries: int = 3,
    click_next_selector: str | None = None,
) -> tuple[str | None, dict]:
    step_times = {"goto_s": 0.0, "dom_s": 0.0, "html_s": 0.0, "total_s": 0.0}
    t_start = time.perf_counter()

    for attempt in range(1, retries + 1):
        try:
            t0 = time.perf_counter()
            status = None
            clicked = False

            if click_next_selector and attempt == 1:
                next_loc = page.locator(click_next_selector).first
                if next_loc.count() > 0:
                    with page.expect_navigation(
                        wait_until="domcontentloaded", timeout=45000
                    ) as nav_info:
                        next_loc.click()
                    resp = nav_info.value
                    status = resp.status if resp else None
                    clicked = True

            if not clicked:
                resp = page.goto(url, wait_until="domcontentloaded", timeout=45000)
                status = resp.status if resp else None

            step_times["goto_s"] = time.perf_counter() - t0

            t1 = time.perf_counter()
            if status in (403, 429, 503):
                # Give silent JS challenge time to set cookies without waiting the full 10s
                page.wait_for_timeout(2000)
            else:
                try:
                    page.wait_for_selector(wait_selector, state="attached", timeout=10000)
                    page.wait_for_timeout(800)
                except PWTimeout:
                    pass
            step_times["dom_s"] = time.perf_counter() - t1

            t2 = time.perf_counter()
            html = page.content()
            step_times["html_s"] = time.perf_counter() - t2

            if is_blocked(html, status):
                log.info(
                    "Challenge/block at %s (status=%s, len=%d) — retrying with assets blocked...",
                    url,
                    status,
                    len(html),
                )
                resp_retry = page.goto(url, wait_until="domcontentloaded", timeout=45000)
                status_retry = resp_retry.status if resp_retry else None
                if status_retry in (403, 429, 503):
                    page.wait_for_timeout(2000)
                else:
                    try:
                        page.wait_for_selector(wait_selector, state="attached", timeout=8000)
                        page.wait_for_timeout(800)
                    except PWTimeout:
                        pass
                html = page.content()

                if not is_blocked(html, status_retry):
                    log.info("Silent JS challenge passed with assets blocked.")
                else:
                    log.info(
                        "Still blocked at %s (status=%s, len=%d) — enabling assets to test full page / CAPTCHA...",
                        url,
                        status_retry,
                        len(html),
                    )
                    try:
                        asset_state["block"] = False
                        resp_retry = page.goto(url, wait_until="domcontentloaded", timeout=60000)
                        status_retry = resp_retry.status if resp_retry else None
                        try:
                            page.wait_for_selector(wait_selector, state="attached", timeout=8000)
                            page.wait_for_timeout(800)
                        except PWTimeout:
                            pass
                        html = page.content()

                        if is_blocked(html, status_retry):
                            log.warning(
                                "Interactive CAPTCHA required at %s (status=%s, len=%d)",
                                url,
                                status_retry,
                                len(html),
                            )
                            notify_captcha(
                                "CAPTCHA / Block Detected",
                                (
                                    f"Scraper paused waiting for manual CAPTCHA resolution.\n"
                                    f"**URL:** {url}\n"
                                    f"**Status:** `{status_retry}` | **Attempt:** `{attempt}/{retries}`"
                                ),
                                color=0xE74C3C,
                                ping_here=True,
                            )
                            input(
                                ">>> Solve the challenge in the browser window, then press ENTER "
                                "(or Ctrl+C to stop and keep what was saved)... "
                            )
                            page.wait_for_timeout(1500)
                            html = page.content()
                            if is_blocked(html):
                                log.error("Still blocked, attempt %d/%d", attempt, retries)
                                pause(30, 60, "(cool-down)")
                                continue
                            notify_captcha(
                                "CAPTCHA Solved — Resuming",
                                f"Challenge cleared on **{PC_NAME}**. Resuming scraping.",
                                color=0x2ECC71,
                                ping_here=False,
                            )
                        else:
                            log.info("Silent JS challenge passed automatically.")
                    finally:
                        asset_state["block"] = True

            step_times["total_s"] = time.perf_counter() - t_start
            return html, step_times

        except PWTimeout:
            log.warning("Timeout loading %s (attempt %d/%d)", url, attempt, retries)
            pause(5, 10)

    step_times["total_s"] = time.perf_counter() - t_start
    return None, step_times


def accept_cookies(page):
    for sel in ("#didomi-notice-agree-button", "button:has-text('Aceitar')"):
        try:
            page.click(sel, timeout=3000)
            log.info("Cookie banner accepted")
            return
        except Exception:
            continue


# --------------------------------------------------------------------------- #
# Sub-division (Freguesia / Zona) Discovery
# --------------------------------------------------------------------------- #
def _extract_subdivision_urls(html: str, operation: str, muni_slug: str) -> list[tuple[str, str]]:
    """Extract sub-division URLs belonging to a municipality from an Idealista directory/index page."""
    soup = BeautifulSoup(html, "lxml")
    prefix = f"/{operation}-casas/"
    seen_urls: set[str] = set()
    results: list[tuple[str, str]] = []

    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        full_url = urljoin(BASE, href)
        parsed = urlparse(full_url)
        if parsed.netloc and "idealista.pt" not in parsed.netloc:
            continue

        path = parsed.path.rstrip("/")
        if not path.startswith(prefix):
            continue

        parts = [p for p in path[len(prefix):].split("/") if p]
        # Skip non-listing directory pages or filter suffixes like com-moradias
        if not parts or parts[-1] in {"concelhos", "concelhos-freguesias", "mapa"}:
            continue
        if any(p.startswith("com-") or p.startswith("pagina-") for p in parts):
            continue

        # Match either /<op>-casas/<muni>/<zone> or /<op>-casas/porto-distrito/<muni>/<zone>
        matched_zone: str | None = None
        if len(parts) >= 2 and parts[0] == muni_slug:
            matched_zone = "/".join(parts[1:])
        elif len(parts) >= 3 and parts[0] == "porto-distrito" and parts[1] == muni_slug:
            matched_zone = "/".join(parts[2:])

        if not matched_zone:
            continue

        canon_url = f"{BASE}/{operation}-casas/{muni_slug}/{matched_zone}/"
        if canon_url in seen_urls:
            continue
        seen_urls.add(canon_url)

        raw_label = " ".join(a.stripped_strings)
        clean_label = re.sub(r"\s*\(\d[\d.]*\)\s*$", "", raw_label).strip()
        if not clean_label or len(clean_label) > 90:
            last_seg = matched_zone.split("/")[-1]
            clean_label = (
                PORTO_CITY_SUBDIVISIONS.get(last_seg)
                or last_seg.replace("-", " ").title()
            )
        results.append((clean_label, canon_url))

    return results


def discover_subdivisions_for_municipality(
    page,
    asset_state: dict,
    operation: str,
    muni_slug: str,
    muni_name: str,
    timers: dict,
) -> list[tuple[str, str]]:
    """
    Discover smaller sub-divisions (freguesias/zonas) inside a Porto district municipality.
    Falls back to seeded Porto city subdivisions or the municipality URL if none are found.
    """
    discovered: dict[str, str] = {}

    candidate_pages = [
        f"{BASE}/{operation}-casas/porto-distrito/concelhos-freguesias",
        f"{BASE}/{operation}-casas/{muni_slug}/",
    ]
    for idx, dir_url in enumerate(candidate_pages):
        html, t_fetch = safe_goto(
            page,
            dir_url,
            asset_state,
            wait_selector="a[href*='-casas/']",
        )
        timers["search_fetch_s"] += t_fetch["total_s"]
        if html:
            for label, zurl in _extract_subdivision_urls(html, operation, muni_slug):
                discovered.setdefault(zurl, f"{muni_name} - {label}")
        if idx < len(candidate_pages) - 1:
            pause(1.5, 3.0, "(between directory pages)", timers)

    if muni_slug == "porto":
        for zslug, zlabel in PORTO_CITY_SUBDIVISIONS.items():
            zurl = f"{BASE}/{operation}-casas/porto/{zslug}/"
            discovered.setdefault(zurl, f"{muni_name} - {zlabel}")

    if not discovered:
        log.warning(
            "No sub-divisions discovered for %s (%s); falling back to municipality URL.",
            muni_name,
            muni_slug,
        )
        return [(muni_name, f"{BASE}/{operation}-casas/{muni_slug}/")]

    targets = [(label, zurl) for zurl, label in discovered.items()]
    log.info(
        "Discovered %d sub-divisions for %s: %s",
        len(targets),
        muni_name,
        ", ".join(lbl for lbl, _ in targets[:8]) + ("..." if len(targets) > 8 else ""),
    )
    return targets


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _extract_property_details(
    roots: list[Tag],
) -> tuple[list[str], list[str], str | None]:
    """
    Walk `.details-property` containers in document order so `Equipamento` and
    `Certificado energético` go to their columns while `Características específicas`,
    `Prédio`, and any other headings or stray text all land in `specific_features_raw`.
    """
    specific: list[str] = []
    equipment: list[str] = []
    energy: str | None = None
    ignored_tags = {"script", "style", "noscript", "svg"}
    leaf_block_tags = {"div", "p", "span", "dt", "dd", "td", "th"}
    nested_container_tags = ["h2", "li", "ul", "ol", "div", "section", "p"]

    for block in roots:
        section: str | None = None
        heading: str | None = None

        def add_item(raw_text: str):
            text = raw_text.replace(SEP, "/").strip()
            if not text:
                return
            if section == "equipamento":
                equipment.append(text)
            elif section == "caracteristicas especificas" or not heading:
                specific.append(text)
            else:
                specific.append(f"{heading}: {text}")

        def walk(node):
            nonlocal section, heading, energy
            if isinstance(node, Comment):
                return
            if isinstance(node, NavigableString):
                text = " ".join(str(node).split())
                if text:
                    add_item(text)
                return
            if not isinstance(node, Tag) or node.name in ignored_tags:
                return

            classes = node.get("class") or []
            if any(c.startswith("details-property-feature-") for c in classes):
                section = None
                heading = None

            if node.name == "h2":
                h_text = " ".join(node.stripped_strings)
                if h_text:
                    heading = h_text.replace(SEP, "/")
                    section = norm(h_text)
                else:
                    heading = None
                    section = None
                return

            if node.name == "li" and not node.find("h2"):
                if section and section.startswith("certificado energetico"):
                    icon = node.find(attrs={"title": True})
                    if icon is not None and icon.get("title", "").strip():
                        energy = icon["title"].strip()
                        return
                add_item(" ".join(node.stripped_strings))
                return

            if node.name in leaf_block_tags and not node.find(nested_container_tags):
                add_item(" ".join(node.stripped_strings))
                return

            for child in node.children:
                walk(child)

        walk(block)

    return specific, equipment, energy


def parse_listing(html: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")

    h1 = soup.select_one("h1")
    detail_blocks = soup.select(DETAILS_SELECTOR) or soup.select(FEATURE_COLUMNS_SELECTOR)
    if h1 is None or not detail_blocks:
        return None

    p = soup.select_one(".info-data-price, .price-container .txt-bold")
    digits = re.sub(r"[^\d]", "", p.get_text()) if p else ""
    price = int(digits) if digits else None

    loc = [li.get_text(" ", strip=True) for li in soup.select("#headerMap li")]
    m = re.search(r'"addressVisibility"\s*:\s*"(\w+)"', html)

    specific, equipment, energy = _extract_property_details(detail_blocks)

    c = soup.select_one(".commentsContainer .comment") or soup.select_one(".comment")
    comment = " ".join(c.stripped_strings) if c else None

    if not specific:
        return None

    return {
        "title": h1.get_text(" ", strip=True),
        "price_eur": price,
        "location": ", ".join(loc) if loc else None,
        "address_visibility": m.group(1) if m else None,
        "specific_features_raw": SEP.join(specific) or None,
        "equipment_raw": SEP.join(equipment) or None,
        "energy_class": energy,
        "advertiser_comment": comment,
    }


def parse_result_links(html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "lxml")
    seen, out = set(), []
    for a in soup.select("article.item a.item-link"):
        m = re.search(r"/imovel/(\d+)", a.get("href", ""))
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append((m.group(1), f"{BASE}/imovel/{m.group(1)}/"))
    return out


def has_next_page(html: str) -> bool:
    soup = BeautifulSoup(html, "lxml")
    return soup.select_one(".pagination li.next a") is not None


# --------------------------------------------------------------------------- #
# Main scraping logic
# --------------------------------------------------------------------------- #
def load_existing_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def should_skip_predio_backfill(specific_features_raw: str | None) -> bool:
    """
    Return True when a saved row already has Prédio info or represents a house
    (`moradia` or floor-count `andar`/`andares`) that does not have a Prédio section.
    """
    norm_sf = norm(specific_features_raw)
    if not norm_sf:
        return False
    if "moradia" in norm_sf or "predio" in norm_sf:
        return True
    if re.search(r"\bandar(?:es)?\b", norm_sf):
        return True
    return False


def prompt_yes_no(prompt_text: str) -> bool:
    """Ask a yes/no question on stdin, defaulting safely to False on empty/EOF."""
    try:
        answer = input(prompt_text).strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes", "s", "sim"}


def save_csv_rows_atomic(csv_path: Path, rows: list[dict]):
    """Rewrite the CSV atomically using CSV_FIELDS."""
    tmp_path = csv_path.with_suffix(".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(csv_path)


def backfill_predio_in_csv(
    detail_page,
    csv_path: Path,
    asset_state: dict,
    detail_wait_selector: str,
    args,
    timers: dict,
    cookies_accepted: bool,
) -> tuple[dict, bool]:
    """
    Re-visit saved listings that do not already contain `moradia`, `andar`, or
    `Prédio` in `specific_features_raw`, update the CSV atomically, and notify Discord.
    """
    t_bf0 = time.perf_counter()
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    candidate_indices = [
        idx
        for idx, row in enumerate(rows)
        if row.get("url") and not should_skip_predio_backfill(row.get("specific_features_raw"))
    ]
    bf_city_progress: dict[str, dict] = {}
    for row in rows:
        city = (row.get("municipality") or "Unknown").strip() or "Unknown"
        if city not in bf_city_progress:
            bf_city_progress[city] = {"done": 0, "total": 0, "updated": 0}
    for idx in candidate_indices:
        city = (rows[idx].get("municipality") or "Unknown").strip() or "Unknown"
        bf_city_progress[city]["total"] += 1

    total_rows = len(rows)
    skipped_rows = total_rows - len(candidate_indices)
    bf = {
        "total": total_rows,
        "skipped": skipped_rows,
        "checked": 0,
        "updated": 0,
        "predio_found": 0,
        "unchanged": 0,
        "failed": 0,
        "unavailable": 0,
    }

    log.info(
        "Prédio backfill: %d total rows | %d skipped (moradia/andar/Prédio) | %d to check",
        total_rows,
        skipped_rows,
        len(candidate_indices),
    )

    if not candidate_indices:
        city_block = format_city_progress_block(bf_city_progress, include_updated=True)
        notify_progress(
            "Prédio Backfill Completed",
            (
                f"**CSV:** `{csv_path.name}`\n"
                f"All `{total_rows}` saved rows were skipped (`moradia` / `andar` / `Prédio`). "
                "Continuing with normal scraping."
                + (f"\n**City Progress:**\n{city_block}" if city_block else "")
            ),
            color=0x2ECC71,
        )
        return bf, cookies_accepted

    dirty = False
    try:
        for pos, idx in enumerate(candidate_indices, 1):
            row = rows[idx]
            city = (row.get("municipality") or "Unknown").strip() or "Unknown"
            lid = row.get("id") or f"row#{idx + 1}"
            lurl = row["url"]

            slept = pause(args.min_delay, args.max_delay, "(Prédio backfill)", timers)
            detail_html, t_det = safe_goto(
                detail_page,
                lurl,
                asset_state,
                wait_selector=detail_wait_selector,
            )
            timers["detail_fetch_s"] += t_det["total_s"]
            bf["checked"] += 1
            bf_city_progress[city]["done"] += 1

            if not cookies_accepted:
                accept_cookies(detail_page)
                cookies_accepted = True

            if not detail_html:
                bf["failed"] += 1
                log.warning(
                    "  [Prédio %d/%d] %s FAILED to load after %.2fs",
                    pos,
                    len(candidate_indices),
                    lid,
                    t_det["total_s"],
                )
            else:
                t_parse0 = time.perf_counter()
                rec = None
                try:
                    rec = parse_listing(detail_html)
                except Exception as e:
                    bf["failed"] += 1
                    log.exception("  [Prédio %d/%d] parse error on %s: %s", pos, len(candidate_indices), lid, e)
                else:
                    parse_dt = time.perf_counter() - t_parse0
                    timers["parse_s"] += parse_dt

                    if rec is None:
                        bf["unavailable"] += 1
                        log.warning(
                            "  [Prédio %d/%d] %s unavailable/incomplete (fetch=%.2fs) -> keeping existing row",
                            pos,
                            len(candidate_indices),
                            lid,
                            t_det["total_s"],
                        )
                    else:
                        old_sf = row.get("specific_features_raw") or ""
                        new_sf = rec["specific_features_raw"] or ""
                        changed = (
                            new_sf != old_sf
                            or (bool(rec["equipment_raw"]) and not row.get("equipment_raw"))
                            or (bool(rec["energy_class"]) and not row.get("energy_class"))
                        )
                        if changed:
                            row["specific_features_raw"] = new_sf
                            if rec["equipment_raw"]:
                                row["equipment_raw"] = rec["equipment_raw"]
                            if rec["energy_class"]:
                                row["energy_class"] = rec["energy_class"]
                            row["scraped_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                            dirty = True
                            bf["updated"] += 1
                            bf_city_progress[city]["updated"] += 1
                            has_predio = "predio" in norm(new_sf)
                            if has_predio:
                                bf["predio_found"] += 1
                            log.info(
                                "  [Prédio %d/%d] updated %s (has_predio=%s) | sleep=%.1fs fetch=%.2fs parse=%.3fs",
                                pos,
                                len(candidate_indices),
                                lid,
                                has_predio,
                                slept,
                                t_det["total_s"],
                                parse_dt,
                            )
                            if bf["updated"] % 25 == 0:
                                t_csv0 = time.perf_counter()
                                save_csv_rows_atomic(csv_path, rows)
                                timers["csv_s"] += time.perf_counter() - t_csv0
                                dirty = False
                        else:
                            bf["unchanged"] += 1
                            log.info(
                                "  [Prédio %d/%d] unchanged %s | sleep=%.1fs fetch=%.2fs",
                                pos,
                                len(candidate_indices),
                                lid,
                                slept,
                                t_det["total_s"],
                            )

            if args.batch_size and pos % args.batch_size == 0:
                rest = random.uniform(args.batch_pause * 0.7, args.batch_pause * 1.3)
                log.info("Prédio backfill batch of %d done - resting %.0fs", args.batch_size, rest)
                city_block = format_city_progress_block(
                    bf_city_progress, active_city=city, include_updated=True
                )
                notify_progress(
                    f"Prédio Backfill Checkpoint ({pos}/{len(candidate_indices)})",
                    (
                        f"**CSV:** `{csv_path.name}`\n"
                        f"**Checked:** `{bf['checked']}/{len(candidate_indices)}` | **Updated:** `{bf['updated']}` (`{bf['predio_found']}` with Prédio)\n"
                        f"**Resting:** `{rest:.0f}s`\n"
                        + (f"**City Progress:**\n{city_block}" if city_block else "")
                    ),
                    color=0x2ECC71,
                )
                time.sleep(rest)
                timers["sleep_s"] += rest
    finally:
        if dirty:
            t_csv0 = time.perf_counter()
            save_csv_rows_atomic(csv_path, rows)
            timers["csv_s"] += time.perf_counter() - t_csv0

    elapsed_bf_s = time.perf_counter() - t_bf0
    log.info(
        "Prédio backfill finished in %.2f min | updated=%d (with Prédio=%d) | unchanged=%d | unavailable=%d | failed=%d",
        elapsed_bf_s / 60,
        bf["updated"],
        bf["predio_found"],
        bf["unchanged"],
        bf["unavailable"],
        bf["failed"],
    )
    city_block = format_city_progress_block(bf_city_progress, include_updated=True)
    notify_progress(
        "Prédio Backfill Completed",
        (
            f"**CSV:** `{csv_path.name}`\n"
            f"**Total rows:** `{bf['total']}` | **Skipped:** `{bf['skipped']}` | **Checked:** `{bf['checked']}`\n"
            f"**Updated:** `{bf['updated']}` (`{bf['predio_found']}` with Prédio) | **Unchanged:** `{bf['unchanged']}`\n"
            f"**Unavailable:** `{bf['unavailable']}` | **Failed:** `{bf['failed']}`\n"
            f"**Elapsed:** `{elapsed_bf_s / 60:.2f} min`\n"
            + (f"**City Progress:**\n{city_block}\n" if city_block else "")
            + "Proceeding with normal scraping."
        ),
        color=0x2ECC71,
    )
    return bf, cookies_accepted


def resolve_selected_municipalities(args) -> list[tuple[str, str]]:
    if args.url:
        clean_url = args.url.rstrip("/") + "/"
        slug = clean_url.rstrip("/").split("/")[-1]
        name = PORTO_MUNICIPALITIES.get(slug, slug)
        return [(slug, name)] if args.by_zone else [(name, clean_url)]

    if args.municipalities == ["all"]:
        slugs = list(PORTO_MUNICIPALITIES.keys())
    else:
        slugs = []
        for s in args.municipalities:
            s_clean = s.strip().lower()
            if s_clean not in PORTO_MUNICIPALITIES:
                sys.exit(
                    f"Unknown municipality slug '{s}'. Valid options:\n  "
                    + ", ".join(PORTO_MUNICIPALITIES.keys())
                )
            slugs.append(s_clean)

    if args.by_zone:
        return [(s, PORTO_MUNICIPALITIES[s]) for s in slugs]
    return [
        (PORTO_MUNICIPALITIES[s], f"{BASE}/{args.operation}-casas/{s}/")
        for s in slugs
    ]


def main():
    print(f"PC Name: {PC_NAME}", flush=True)

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)

    ap = argparse.ArgumentParser(
        description="Idealista.pt HTML-only scraper (Porto district sub-divisions)"
    )
    ap.add_argument("--operation", choices=["comprar", "arrendar"], default="comprar")
    ap.add_argument(
        "--municipalities",
        nargs="+",
        default=DEFAULT_METRO_SLUGS,
        help="Municipality slugs (e.g. porto vila-nova-de-gaia maia gondomar) or 'all'",
    )
    ap.add_argument(
        "--by-municipality",
        action="store_true",
        help="Scrape at municipality level instead of sub-divisions (freguesias/zonas)",
    )
    ap.add_argument("--url", help="Override with a single custom Idealista URL")
    ap.add_argument(
        "--max-pages",
        type=int,
        default=1000,
        help="Idealista caps at ~60 pages per search",
    )
    ap.add_argument("--max-listings", type=int, default=0, help="0 = no limit")
    ap.add_argument("--output", default="./../../data/raw_idealista.csv")
    ap.add_argument(
        "--timing-file",
        default="./aux_files/porto_metro_timing.txt",
        help="Path to cumulative timing .txt file (defaults to <output_stem>_timing.txt)",
    )
    ap.add_argument(
        "--progress-file",
        default="./aux_files/porto_metro_completed.json",
        help="Path to JSON file tracking completed municipalities/sub-divisions (defaults to <output_stem>_completed.json)",
    )
    ap.add_argument(
        "--force-rescan",
        action="store_true",
        help="Ignore previously completed municipalities/sub-divisions and scrape them again",
    )
    ap.add_argument("--min-delay", type=float, default=10.0)
    ap.add_argument("--max-delay", type=float, default=20.0)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Take a long rest after this many saved listings (0 = off)",
    )
    ap.add_argument(
        "--batch-pause",
        type=float,
        default=20.0,
        help="Average rest in seconds between batches",
    )
    ap.add_argument(
        "--headless",
        action="store_true",
        help="Not recommended: more likely to be blocked",
    )
    args = ap.parse_args()
    args.by_zone = not args.by_municipality

    setup_logging("../aux_files/idealista_scraper.log")
    selected_munis = resolve_selected_municipalities(args)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path = (
        Path(args.timing_file)
        if args.timing_file
        else out_path.with_name(f"{out_path.stem}_timing.txt")
    )
    progress_path = (
        Path(args.progress_file)
        if args.progress_file
        else out_path.with_name(f"{out_path.stem}_completed.json")
    )

    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header and header != CSV_FIELDS:
            sys.exit(
                f"'{out_path}' was created with different columns. Choose a new file "
                f"with --output (e.g. {out_path.stem}_v2.csv)."
            )

    seen = load_existing_ids(out_path)
    new_file = not out_path.exists()
    base_state = load_timing_state(timing_path)
    completed_targets = {} if args.force_rescan else load_completed_targets(progress_path)

    run_predio_backfill = False
    if out_path.exists() and seen:
        run_predio_backfill = prompt_yes_no(
            f"Find 'Prédio' info in existing dataset '{out_path}' ({len(seen)} rows)? [y/N]: "
        )

    completed_by_city: dict[str, int] = {}
    for entry in completed_targets.values():
        c_name = entry.get("municipality")
        if c_name:
            completed_by_city[c_name] = completed_by_city.get(c_name, 0) + 1

    city_progress: dict[str, dict] = {}
    for item in selected_munis:
        city_name = item[1] if args.by_zone else item[0]
        city_progress[city_name] = {
            "done": 0,
            "total": None,
            "cached": completed_by_city.get(city_name, 0),
        }

    # Pre-filter whole municipalities if scraping at municipality level
    if not args.by_zone and completed_targets:
        remaining_munis = []
        for muni_name, start_url in selected_munis:
            tkey = canonical_target_key(args.operation, start_url)
            if tkey in completed_targets:
                city_progress[muni_name] = {"done": 1, "total": 1}
                log.info(
                    "Skipping already completed municipality: %s (%s)",
                    muni_name,
                    start_url,
                )
            else:
                remaining_munis.append((muni_name, start_url))
        selected_munis = remaining_munis

    # Pre-filter Porto city subdivisions early if only seeded subdivisions apply and all are done
    if args.by_zone and completed_targets:
        remaining_zone_munis = []
        for muni_slug, muni_name in selected_munis:
            muni_root_key = canonical_target_key(
                args.operation, f"{BASE}/{args.operation}-casas/{muni_slug}/"
            )
            if muni_root_key in completed_targets:
                city_progress[muni_name] = {"done": 1, "total": 1}
                log.info(
                    "Skipping %s (municipality already marked completed).",
                    muni_name,
                )
                continue
            if muni_slug == "porto":
                all_seeded_done = all(
                    canonical_target_key(
                        args.operation, f"{BASE}/{args.operation}-casas/porto/{zslug}/"
                    )
                    in completed_targets
                    for zslug in PORTO_CITY_SUBDIVISIONS
                )
                if all_seeded_done:
                    n_porto = len(PORTO_CITY_SUBDIVISIONS)
                    city_progress[muni_name] = {"done": n_porto, "total": n_porto}
                    log.info(
                        "Skipping %s (all %d PORTO_CITY_SUBDIVISIONS already completed).",
                        muni_name,
                        len(PORTO_CITY_SUBDIVISIONS),
                    )
                    continue
            remaining_zone_munis.append((muni_slug, muni_name))
        selected_munis = remaining_zone_munis

    if not selected_munis and not run_predio_backfill:
        log.info("All selected targets have already been scraped to the end. Nothing to do!")
        return

    muni_list_str = ", ".join(
        name for _, name in (selected_munis if args.by_zone else [(None, n) for n, _ in selected_munis])
    )
    log.info("=" * 72)
    log.info("PC Name        : %s", PC_NAME)
    log.info("Municipalities : %s", muni_list_str)
    log.info("Granularity    : %s", "sub-divisions (freguesias/zonas)" if args.by_zone else "municipality")
    log.info("Operation      : %s", args.operation)
    log.info(
        "Delays         : %.1f–%.1fs per listing | batch=%d (%.0fs rest)",
        args.min_delay,
        args.max_delay,
        args.batch_size,
        args.batch_pause,
    )
    log.info(
        "Output file    : %s (%d listings already saved, will be skipped)",
        out_path,
        len(seen),
    )
    log.info(
        "Timing file    : %s (loaded %d prior runs, %.1fs prior elapsed)",
        timing_path,
        base_state["runs"],
        base_state["elapsed_s"],
    )
    log.info(
        "Progress file  : %s (%d targets already completed%s)",
        progress_path,
        len(completed_targets),
        " [IGNORED via --force-rescan]" if args.force_rescan else "",
    )
    log.info("=" * 72)

    started_city_block = format_city_progress_block(city_progress)
    notify_progress(
        "Scraper Started",
        (
            f"**Operation:** `{args.operation}`\n"
            f"**Granularity:** `{'sub-divisions' if args.by_zone else 'municipality'}`\n"
            f"**Municipalities:** {muni_list_str or 'All pre-completed'}\n"
            f"**Output:** `{out_path.name}` ({len(seen)} already saved)\n"
            f"**Completed Targets Cached:** `{len(completed_targets)}`\n"
            f"**Prior Runs Loaded:** `{base_state['runs']}` ({base_state['elapsed_s'] / 60:.2f} min)"
            + (f"\n**City Progress:**\n{started_city_block}" if started_city_block else "")
        ),
        color=0x3498DB,
    )

    bad_streak = 0
    stats = {"pages": 0, "found": 0, "saved": 0, "skipped": 0, "failed": 0}
    timers = {
        "sleep_s": 0.0,
        "search_fetch_s": 0.0,
        "detail_fetch_s": 0.0,
        "parse_s": 0.0,
        "csv_s": 0.0,
    }
    t0 = time.perf_counter()
    cookies_accepted = False
    asset_state = {"block": True}
    exit_reason = "finished"

    detail_wait_selector = (
        f"{DETAILS_SELECTOR} li, "
        ".details-property-feature-one li, "
        ".details-property-feature-two li, "
        ".details-property-feature-three li"
    )

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=args.headless,
            args=["--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(
            locale="pt-PT",
            viewport={"width": 1366, "height": 850},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        )

        def handle_route(route):
            if asset_state["block"]:
                req = route.request
                if req.resource_type in BLOCKED_RESOURCE_TYPES or any(
                    d in req.url for d in BLOCKED_DOMAINS
                ):
                    route.abort()
                    return
            route.continue_()

        ctx.route("**/*", handle_route)
        search_page = ctx.new_page()
        detail_page = ctx.new_page()

        try:
            if run_predio_backfill:
                _, cookies_accepted = backfill_predio_in_csv(
                    detail_page,
                    out_path,
                    asset_state,
                    detail_wait_selector,
                    args,
                    timers,
                    cookies_accepted,
                )

            if not selected_munis:
                log.info("All selected targets have already been scraped to the end. Exiting cleanly.")
            else:
                with out_path.open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
                    if new_file:
                        writer.writeheader()

                    targets: list[tuple[str, str, str]] = []
                    if args.by_zone:
                        for muni_slug, muni_name in selected_munis:
                            sub_targets = discover_subdivisions_for_municipality(
                                search_page,
                                asset_state,
                                args.operation,
                                muni_slug,
                                muni_name,
                                timers,
                            )
                            if not cookies_accepted:
                                accept_cookies(search_page)
                                cookies_accepted = True

                            pending_sub_targets = []
                            skipped_sub_count = 0
                            for zone_label, zurl in sub_targets:
                                tkey = canonical_target_key(args.operation, zurl)
                                if tkey in completed_targets:
                                    skipped_sub_count += 1
                                    log.info(
                                        "Skipping already completed sub-division: %s (%s)",
                                        zone_label,
                                        zurl,
                                    )
                                else:
                                    pending_sub_targets.append((muni_name, zone_label, zurl))

                            city_progress[muni_name] = {
                                "done": skipped_sub_count,
                                "total": len(sub_targets),
                            }
                            if skipped_sub_count and not pending_sub_targets:
                                log.info(
                                    "All %d sub-divisions in %s are already completed; skipping municipality.",
                                    skipped_sub_count,
                                    muni_name,
                                )
                            targets.extend(pending_sub_targets)
                    else:
                        for muni_name, start_url in selected_munis:
                            tkey = canonical_target_key(args.operation, start_url)
                            if tkey in completed_targets:
                                city_progress[muni_name] = {"done": 1, "total": 1}
                                log.info(
                                    "Skipping already completed municipality: %s (%s)",
                                    muni_name,
                                    start_url,
                                )
                                continue
                            city_progress[muni_name] = {"done": 0, "total": 1}
                            targets.append((muni_name, muni_name, start_url))

                    if not targets:
                        log.info("No uncompleted targets remaining after discovery. Exiting cleanly.")

                    for muni_name, target_label, start_url in targets:
                        log.info(">>> Starting target: %s (%s)", target_label, start_url)
                        city_block = format_city_progress_block(city_progress, active_city=muni_name)
                        notify_progress(
                            f"Starting Target: {target_label}",
                            (
                                f"Fetching `{start_url}`\n"
                                f"Session saved: **{stats['saved']}** | Total saved: **{base_state['saved'] + stats['saved']}**"
                                + (f"\n**City Progress:**\n{city_block}" if city_block else "")
                            ),
                            color=0x3498DB,
                        )
                        prev_page_had_next = False
                        pages_done_for_target = 0
                        target_reached_end = False

                        for page_no in range(1, args.max_pages + 1):
                            url = (
                                start_url
                                if page_no == 1
                                else f"{start_url.rstrip('/')}/pagina-{page_no}.htm"
                            )
                            next_sel = (
                                ".pagination li.next a"
                                if (page_no > 1 and prev_page_had_next)
                                else None
                            )
                            html, t_fetch = safe_goto(
                                search_page,
                                url,
                                asset_state,
                                wait_selector="article.item",
                                click_next_selector=next_sel,
                            )
                            timers["search_fetch_s"] += t_fetch["total_s"]
                            log.info(
                                "--- [%s] Results page %d fetched in %.2fs (commit=%.2fs, dom=%.2fs, html=%.2fs)",
                                target_label,
                                page_no,
                                t_fetch["total_s"],
                                t_fetch["goto_s"],
                                t_fetch["dom_s"],
                                t_fetch["html_s"],
                            )
                            if not html:
                                log.error(
                                    "Could not load results page %d for %s, moving on (not marking completed).",
                                    page_no,
                                    target_label,
                                )
                                break

                            if not cookies_accepted:
                                accept_cookies(search_page)
                                cookies_accepted = True

                            t_p0 = time.perf_counter()
                            links = parse_result_links(html)
                            timers["parse_s"] += time.perf_counter() - t_p0

                            if not links and prev_page_had_next:
                                soup_dbg = BeautifulSoup(html, "lxml")
                                title_dbg = (
                                    soup_dbg.title.get_text(strip=True)
                                    if soup_dbg.title
                                    else "NO_TITLE"
                                )
                                Path("debug_empty_search.html").write_text(
                                    html, encoding="utf-8"
                                )
                                log.warning(
                                    "Page %d for %s returned 0 listings despite 'Next' link "
                                    "(url=%s, title=%r). Cooling down 90s and retrying...",
                                    page_no,
                                    target_label,
                                    search_page.url,
                                    title_dbg,
                                )
                                notify_captcha(
                                    "Unexpected Empty Search Page",
                                    (
                                        f"Page `{page_no}` for **{target_label}** returned 0 listings despite a Next link.\n"
                                        f"**Title:** `{title_dbg}`\n"
                                        f"Cooling down ~90s before retry."
                                    ),
                                    color=0xF39C12,
                                    ping_here=False,
                                )
                                pause(75, 105, "(cool-down on empty search page)", timers)
                                html, t_retry = safe_goto(
                                    search_page, url, asset_state, wait_selector="article.item"
                                )
                                timers["search_fetch_s"] += t_retry["total_s"]
                                links = parse_result_links(html) if html else []

                            stats["pages"] += 1
                            pages_done_for_target += 1
                            if not links:
                                log.info(
                                    "No listings on page %d for %s -> finished target.",
                                    page_no,
                                    target_label,
                                )
                                target_reached_end = True
                                break

                            prev_page_had_next = has_next_page(html)
                            log.info(
                                "Found %d listings on page %d (%s) | next_page=%s",
                                len(links),
                                page_no,
                                target_label,
                                prev_page_had_next,
                            )
                            stats["found"] += len(links)

                            for i, (lid, lurl) in enumerate(links, 1):
                                if lid in seen:
                                    stats["skipped"] += 1
                                    log.info(
                                        "  [%d/%d] %s already saved, skipping", i, len(links), lid
                                    )
                                    continue

                                slept = pause(
                                    args.min_delay, args.max_delay, "(between listings)", timers
                                )
                                detail_html, t_det = safe_goto(
                                    detail_page,
                                    lurl,
                                    asset_state,
                                    wait_selector=detail_wait_selector,
                                )
                                timers["detail_fetch_s"] += t_det["total_s"]

                                if not detail_html:
                                    stats["failed"] += 1
                                    log.warning(
                                        "  [%d/%d] %s FAILED to load after %.2fs",
                                        i,
                                        len(links),
                                        lid,
                                        t_det["total_s"],
                                    )
                                    continue

                                t_parse0 = time.perf_counter()
                                try:
                                    rec = parse_listing(detail_html)
                                except Exception as e:
                                    stats["failed"] += 1
                                    log.exception("  parse error on %s: %s", lid, e)
                                    continue
                                parse_dt = time.perf_counter() - t_parse0
                                timers["parse_s"] += parse_dt

                                if rec is None:
                                    stats["failed"] += 1
                                    bad_streak += 1
                                    log.warning(
                                        "  [%d/%d] %s: not a complete listing page (fetch=%.2fs) -> "
                                        "not saved (retry next run)",
                                        i,
                                        len(links),
                                        lid,
                                        t_det["total_s"],
                                    )
                                    if bad_streak >= 3:
                                        log.error(
                                            "3 incomplete pages in a row: probably blocked. "
                                            "Stopping; try again later / another network."
                                        )
                                        notify_captcha(
                                            "Scraper Stopped — 3 Incomplete Pages",
                                            (
                                                f"Stopped due to 3 consecutive incomplete pages in **{target_label}** (page `{page_no}`).\n"
                                                f"**Session saved:** `{stats['saved']}`"
                                            ),
                                            color=0xE74C3C,
                                            ping_here=True,
                                        )
                                        exit_reason = "stopped_early"
                                        raise StopIteration
                                    pause(60, 120, "(cool-down after incomplete page)", timers)
                                    continue
                                bad_streak = 0

                                t_csv0 = time.perf_counter()
                                rec.update(
                                    {
                                        "id": lid,
                                        "url": lurl,
                                        "operation": args.operation,
                                        "municipality": muni_name,
                                        "scraped_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    }
                                )
                                writer.writerow(rec)
                                fh.flush()
                                timers["csv_s"] += time.perf_counter() - t_csv0

                                seen.add(lid)
                                stats["saved"] += 1

                                n_spec = (
                                    len(rec["specific_features_raw"].split(SEP))
                                    if rec["specific_features_raw"]
                                    else 0
                                )
                                n_equip = (
                                    len(rec["equipment_raw"].split(SEP))
                                    if rec["equipment_raw"]
                                    else 0
                                )
                                log.info(
                                    "  [%d/%d] saved %s (%s) | %s€ | energy=%s | %d specific, %d equip | "
                                    "sleep=%.1fs fetch=%.2fs (commit=%.2f dom=%.2f) parse=%.3fs",
                                    i,
                                    len(links),
                                    lid,
                                    target_label,
                                    rec["price_eur"],
                                    rec["energy_class"],
                                    n_spec,
                                    n_equip,
                                    slept,
                                    t_det["total_s"],
                                    t_det["goto_s"],
                                    t_det["dom_s"],
                                    parse_dt,
                                )

                                if args.batch_size and stats["saved"] % args.batch_size == 0:
                                    rest = random.uniform(
                                        args.batch_pause * 0.7, args.batch_pause * 1.3
                                    )
                                    log.info("Batch of %d done - resting %.0fs", args.batch_size, rest)

                                    cum_now = combine_state(
                                        base_state, stats, timers, time.perf_counter() - t0
                                    )
                                    save_timing_state(timing_path, cum_now, out_path)
                                    city_block = format_city_progress_block(
                                        city_progress, active_city=muni_name
                                    )
                                    notify_progress(
                                        f"Batch Checkpoint ({stats['saved']} session / {cum_now['saved']} total)",
                                        (
                                            f"**Target:** {target_label} (page `{page_no}`)\n"
                                            f"**Resting:** `{rest:.0f}s`\n"
                                            + (f"**City Progress:**\n{city_block}\n" if city_block else "")
                                            + f"**Cumulative Timing Breakdown:**\n"
                                            f"{format_discord_timing_block(cum_now)}"
                                        ),
                                        color=0x2ECC71,
                                    )

                                    time.sleep(rest)
                                    timers["sleep_s"] += rest

                                if args.max_listings and stats["saved"] >= args.max_listings:
                                    log.info(
                                        "Reached --max-listings=%d, stopping.", args.max_listings
                                    )
                                    exit_reason = "max_listings"
                                    raise StopIteration

                            if not prev_page_had_next:
                                log.info(
                                    "Reached final pagination page (%d) for %s.",
                                    page_no,
                                    target_label,
                                )
                                target_reached_end = True
                                break

                            pause(
                                args.min_delay * 1.5,
                                args.max_delay * 1.5,
                                "(between result pages)",
                                timers,
                            )

                        if target_reached_end:
                            mark_target_completed(
                                progress_path,
                                completed_targets,
                                args.operation,
                                muni_name,
                                target_label,
                                start_url,
                                pages_done_for_target,
                            )
                            if muni_name in city_progress and city_progress[muni_name]["total"] is not None:
                                city_progress[muni_name]["done"] = min(
                                    city_progress[muni_name]["done"] + 1,
                                    city_progress[muni_name]["total"],
                                )
                            log.info(
                                "Marked target as completed until end: %s (saved to %s)",
                                target_label,
                                progress_path.name,
                            )

                        city_block = format_city_progress_block(city_progress, active_city=muni_name)
                        notify_progress(
                            f"Finished Target: {target_label}",
                            (
                                f"**Session saved:** `{stats['saved']}` | **Total saved:** `{base_state['saved'] + stats['saved']}`\n"
                                f"(Skipped: `{stats['skipped']}`, Failed: `{stats['failed']}`)\n"
                                f"**Completed to end:** `{'Yes' if target_reached_end else 'No (partial)'}`"
                                + (f"\n**City Progress:**\n{city_block}" if city_block else "")
                            ),
                            color=0x2ECC71,
                        )

        except StopIteration:
            pass
        except KeyboardInterrupt:
            exit_reason = "closed_by_user"
            log.warning("Closed/interrupted by user - saving current state and timing breakdown.")
        finally:
            try:
                browser.close()
            except Exception:
                pass

    total_session_s = time.perf_counter() - t0
    cum_final = combine_state(base_state, stats, timers, total_session_s)
    save_timing_state(timing_path, cum_final, out_path)

    report_text = format_timing_report(cum_final, out_path)
    for line in report_text.strip().splitlines():
        log.info(line)
    log.info("Timing file   : %s", timing_path.resolve())
    log.info("Progress file : %s (%d completed targets)", progress_path.resolve(), len(completed_targets))

    if exit_reason == "closed_by_user":
        discord_title = "Scraper Closed by User"
        discord_color = 0xF39C12
    elif exit_reason == "stopped_early":
        discord_title = "Scraper Stopped Early"
        discord_color = 0xE74C3C
    elif exit_reason == "max_listings":
        discord_title = "Scraper Reached Max Listings"
        discord_color = 0x9B59B6
    else:
        discord_title = "Scraper Finished"
        discord_color = 0x9B59B6

    final_city_block = format_city_progress_block(city_progress)
    notify_progress(
        discord_title,
        (
            f"**CSV:** `{out_path.name}` | **Timing File:** `{timing_path.name}`\n"
            f"**This Session:** `{stats['saved']}` saved in `{total_session_s / 60:.2f} min`\n"
            f"**Completed Targets Cached:** `{len(completed_targets)}`\n"
            + (f"**City Progress:**\n{final_city_block}\n" if final_city_block else "")
            + f"**Cumulative Timing Breakdown:**\n"
            f"{format_discord_timing_block(cum_final)}"
        ),
        color=discord_color,
    )


if __name__ == "__main__":
    main()