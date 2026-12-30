import html
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import urllib.request
from google import genai
from google.genai import types

STATE_FILE = Path("seen_articles.json")
NOTES_DIR = Path("notes")
IST = timezone(timedelta(hours=5, minutes=30))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    )
}

PROMPT = """You are preparing daily current affairs cards for Indian competitive exam aspirants (SSC, Banking, Railways, State PCS, UPSC).
Using ONLY the verified facts in the provided pages (never add outside facts, dates, or numbers):
1. Deduplicate overlapping stories and extract **ALL exam-relevant current news items** for the day—do NOT cap at 10 or any fixed number.
2. Exclude static GK, quizzes, course/pass ads, and fluff.
3. Format EVERY item using this exact, scannable card layout (easy to read on mobile & turn into 9:16 carousel/Shorts slides):

NN | [Category] Short Punchy Headline
Core: One crisp sentence stating the exact takeaway.
Key facts: Only verified names, dates, places, figures, committees, or acts from the source (omit if none).
Exam angle: 3–6 words on what to revise (e.g., Polity / Art. 356, Banking / Repo, Schemes).
Source: <AffairsCloud | NEXT IAS | Insights IAS>

4. End with a short "Sources Used" list of the exact URLs fetched.
"""


def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def html_to_text(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if len(line) > 25]
    return "\n".join(lines)


def load_seen() -> set[str]:
    return set(json.loads(STATE_FILE.read_text(encoding="utf-8"))) if STATE_FILE.exists() else set()


def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(seen)[-300:], indent=2) + "\n", encoding="utf-8")


def find_affairscloud_url(now_ist: datetime) -> str | None:
    day_str = str(now_ist.day)
    month_year = now_ist.strftime("%B-%Y").lower()
    pattern = re.compile(
        r'https://affairscloud\.com/current-affairs-\d{1,2}(?:-\d{1,2})?-[a-z]+-20\d{2}/',
        re.I,
    )
    for index_url in ("https://affairscloud.com/news/", "https://affairscloud.com/"):
        try:
            page = fetch_html(index_url)
            for url in pattern.findall(page):
                low = url.lower()
                if "hindi" in low or "pdf" in low or "quiz" in low:
                    continue
                if f"-{month_year}" in low and f"-{day_str}-" in low:
                    return url
        except Exception as e:
            print(f"[WARN] AffairsCloud index failed ({index_url}): {e}", flush=True)
    return None


def find_nextias_url(now_ist: datetime) -> str | None:
    today_slug = now_ist.strftime("%d-%m-%Y")
    pattern = re.compile(
        rf'(?:https://www\.nextias\.com)?(/ca/headlines-of-the-day/{today_slug}/\d+/?)',
        re.I,
    )
    for index_url in (
        "https://www.nextias.com/ca/headlines-of-the-day",
        "https://www.nextias.com/ca/current-affairs",
    ):
        try:
            page = fetch_html(index_url)
            matches = pattern.findall(page)
            if matches:
                path = matches[0].rstrip("/") + "/"
                return f"https://www.nextias.com{path}"
        except Exception as e:
            print(f"[WARN] NEXT IAS index failed ({index_url}): {e}", flush=True)
    return None


def find_insights_url(now_ist: datetime) -> str | None:
    pattern = re.compile(
        r'https://www\.insightsonindia\.com/20\d{2}/\d{2}/\d{2}/upsc-current-affairs-[a-z0-9-]+/',
        re.I,
    )
    try:
        page = fetch_html("https://www.insightsonindia.com/current-affairs-upsc/")
        matches = pattern.findall(page)
        if matches:
            return matches[0]
    except Exception as e:
        print(f"[WARN] Insights IAS index failed: {e}", flush=True)
    return None


def build_digest(client: genai.Client, sources: list[dict], today: str) -> str:
    blocks = []
    urls = []
    for s in sources:
        urls.append(f"- {s['name']}: {s['url']}")
        blocks.append(f"=== {s['name']} ({s['url']}) ===\n{s['text'][:24000]}")

    combined_text = "\n\n".join(blocks)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[PROMPT, f"Date: {today}\n\n{combined_text}"],
        config=types.GenerateContentConfig(max_output_tokens=8192),
    )
    body = (response.text or "No summary returned.").strip()
    return f"📅 Daily Current Affairs — {today}\n\n{body}\n\nSources:\n" + "\n".join(urls)


def split_blocks(text: str, limit: int = 3800) -> list[str]:
    chunks = []
    current = ""
    for block in text.split("\n\n"):
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block[:limit]
    if current:
        chunks.append(current)
    return chunks


def send_telegram(token: str, chat_id: str, text: str) -> None:
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
    for part in split_blocks(text, limit=3800):
        payload = json.dumps({
            "chat_id": chat_id,
            "text": part,
            "disable_web_page_preview": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=25).read()


def main() -> None:
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    seen = load_seen()

    candidates = [
        ("AffairsCloud", find_affairscloud_url(now_ist)),
        ("NEXT IAS", find_nextias_url(now_ist)),
        ("Insights IAS", find_insights_url(now_ist)),
    ]

    sources = []
    new_urls = []
    for name, url in candidates:
        if not url:
            print(f"[WARN] No daily URL found for {name} ({today}).", flush=True)
            continue
        print(f"[INFO] {name}: {url}", flush=True)
        if url in seen:
            print(f"[INFO] Already sent {url}. Skipping.", flush=True)
            continue
        try:
            text = html_to_text(fetch_html(url))
            if len(text) < 300:
                print(f"[WARN] {name} extracted text too short ({len(text)} chars).", flush=True)
                continue
            sources.append({"name": name, "url": url, "text": text})
            new_urls.append(url)
        except Exception as e:
            print(f"[WARN] Failed fetching {name} ({url}): {e}", flush=True)

    if not sources:
        print("[INFO] No new daily current affairs pages to send.", flush=True)
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    digest = build_digest(client, sources, today)

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")

    send_telegram(
        os.environ["TELEGRAM_BOT_TOKEN"],
        os.environ["TELEGRAM_CHAT_ID"],
        digest,
    )

    seen.update(new_urls)
    save_seen(seen)
    print(f"[INFO] Sent digest from {len(sources)} source(s): {', '.join(s['name'] for s in sources)}", flush=True)


if __name__ == "__main__":
    main()
