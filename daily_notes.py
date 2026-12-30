import html
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import urllib.request
from google import genai
from google.genai import types

STATE_FILE = Path("seen_articles.json")
NOTES_DIR = Path("notes")
IST = timezone(timedelta(hours=5, minutes=30))

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

MAX_CHARS_PER_SOURCE = 28000
MAX_OUTPUT_TOKENS = 16384
TELEGRAM_CHUNK_LIMIT = 3800

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    )
}

SOURCE_EXTRACT_PROMPT = """Extract ALL exam-relevant current news items from this single source page.
Do NOT cap at 10 or any fixed count. Do NOT invent outside facts, dates, or numbers.
Exclude static GK, quizzes, course/pass ads, and fluff.

For each distinct item, output one block:
- Title: <short headline>
- Category: <National | Economy | Banking | Defence | Science & Tech | Appointments | Awards | Sports | International | Polity | Environment>
- Core: <one crisp sentence stating the takeaway>
- Facts: <verified names, dates, places, figures, committees, or acts from the text; or None>
- Angle: <3-6 words on what to revise>
"""

MERGE_FORMAT_PROMPT = """You are preparing daily current affairs cards for Indian competitive exam aspirants (SSC, Banking, Railways, State PCS, UPSC).
Using ONLY the extracted items below:
1. Deduplicate overlapping stories across sources while keeping EVERY distinct, exam-relevant item (do NOT cap at 10).
2. Preserve exact names, dates, places, and figures from the extracted items; never add outside facts.
3. Format EVERY item with this exact scannable card layout:

NN | [Category] Short Punchy Headline
Core: One crisp sentence stating the exact takeaway.
Key facts: Verified names, dates, places, figures, committees, or acts (omit line if none).
Exam angle: 3-6 words on what to revise.
Source: <exact source name(s)>

4. End with a short "Sources Used" section listing the exact URLs.
"""


def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def html_to_text(raw_html: str) -> str:
    cleaned = re.sub(
        r"<(script|style|noscript|nav|footer|header)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.S | re.I,
    )
    cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if len(line) > 25]
    return "\n".join(lines)


def slice_text_cleanly(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split_at = text.rfind("\n", start, end)
            if split_at > start + int(max_chars * 0.6):
                end = split_at
        parts.append(text[start:end].strip())
        start = end
    return [p for p in parts if p]


def load_seen() -> set[str]:
    if not STATE_FILE.exists():
        return set()
    return set(json.loads(STATE_FILE.read_text(encoding="utf-8")))


def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(
        json.dumps(sorted(seen)[-300:], indent=2) + "\n",
        encoding="utf-8",
    )


def find_affairscloud_url(now_ist: datetime) -> str | None:
    day_str = str(now_ist.day)
    month_year = now_ist.strftime("%B-%Y").lower()
    pattern = re.compile(
        r"https://affairscloud\.com/current-affairs-\d{1,2}(?:-\d{1,2})?-[a-z]+-20\d{2}/",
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
        rf"(?:https://www\.nextias\.com)?(/ca/headlines-of-the-day/{today_slug}/\d+/?)",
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


def find_insights_url() -> str | None:
    pattern = re.compile(
        r"https://www\.insightsonindia\.com/20\d{2}/\d{2}/\d{2}/upsc-current-affairs-[a-z0-9-]+/",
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


def call_gemini_with_retry(client: genai.Client, contents: list[str]) -> str:
    last_err = None
    for model_name in MODELS:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(max_output_tokens=MAX_OUTPUT_TOKENS),
                )
                text = (response.text or "").strip()
                if text:
                    return text
                raise RuntimeError("Empty response from Gemini.")
            except Exception as e:
                last_err = e
                msg = str(e)
                if any(tok in msg for tok in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                    sleep_s = 5 * (2 ** (attempt - 1))
                    print(
                        f"[WARN] {model_name} attempt {attempt} transient error: {msg[:90]}. "
                        f"Retrying in {sleep_s}s...",
                        flush=True,
                    )
                    time.sleep(sleep_s)
                else:
                    raise
    raise RuntimeError(f"All Gemini models failed after retries: {last_err}")


def build_digest(client: genai.Client, sources: list[dict], today: str) -> str:
    extracted_blocks = []
    source_lines = []

    for s in sources:
        source_lines.append(f"- {s['name']}: {s['url']}")
        chunks = slice_text_cleanly(s["text"], MAX_CHARS_PER_SOURCE)
        for idx, chunk in enumerate(chunks, 1):
            part_label = f" (part {idx}/{len(chunks)})" if len(chunks) > 1 else ""
            extracted = call_gemini_with_retry(
                client,
                [
                    SOURCE_EXTRACT_PROMPT,
                    f"Source: {s['name']}{part_label}\nURL: {s['url']}\n\n{chunk}",
                ],
            )
            extracted_blocks.append(f"### {s['name']}{part_label}\n{extracted}")

    merged_input = "\n\n".join(extracted_blocks)
    # Guard input size for the final merge pass while keeping high item density.
    if len(merged_input) > 120000:
        merged_input = "\n\n".join(slice_text_cleanly(merged_input, 120000)[:1])

    formatted_cards = call_gemini_with_retry(
        client,
        [
            MERGE_FORMAT_PROMPT,
            f"Date: {today}\nSources:\n" + "\n".join(source_lines) + f"\n\nExtracted Items:\n{merged_input}",
        ],
    )

    return (
        f"📅 Daily Current Affairs — {today}\n\n"
        f"{formatted_cards}\n\n"
        f"Sources Used:\n" + "\n".join(source_lines)
    )


def split_blocks(text: str, limit: int = TELEGRAM_CHUNK_LIMIT) -> list[str]:
    chunks = []
    current = ""
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(block) <= limit:
                current = block
            else:
                for line in block.splitlines():
                    line_cand = f"{current}\n{line}" if current else line
                    if len(line_cand) <= limit:
                        current = line_cand
                    else:
                        if current:
                            chunks.append(current)
                        current = line[:limit]
    if current:
        chunks.append(current)
    return chunks


def send_telegram(token: str, chat_id: str, text: str) -> None:
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
    parts = split_blocks(text, limit=TELEGRAM_CHUNK_LIMIT)
    total = len(parts)
    for idx, part in enumerate(parts, 1):
        payload_text = f"({idx}/{total})\n{part}" if total > 1 else part
        payload = json.dumps({
            "chat_id": chat_id,
            "text": payload_text[:4096],
            "disable_web_page_preview": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=25).read()
        if idx < total:
            time.sleep(0.5)


def main() -> None:
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    seen = load_seen()

    candidates = [
        ("AffairsCloud", find_affairscloud_url(now_ist)),
        ("NEXT IAS", find_nextias_url(now_ist)),
        ("Insights IAS", find_insights_url()),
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
    print(
        f"[INFO] Sent digest from {len(sources)} source(s): "
        f"{', '.join(s['name'] for s in sources)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
