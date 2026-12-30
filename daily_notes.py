import html
import json
import os
import re
import time
import traceback
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
import urllib.error
import urllib.request
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

STATE_FILE = Path("seen_articles.json")
NOTES_DIR = Path("notes")
DEBUG_IMG_DIR = Path("debug_images")
IST = timezone(timedelta(hours=5, minutes=30))

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

MAX_CHARS_PER_SOURCE = 28000
MAX_OUTPUT_TOKENS = 16384
TELEGRAM_CHUNK_LIMIT = 3800

NOTE_WIDTH = 1080
NOTE_HEIGHT = 1350  # 4:5 Instagram carousel; switch to 1920 for 9:16 Story/Reel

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
- Summary: <1-2 simple sentences with exact verified names, dates, places, and figures from the text>
"""

MERGE_FORMAT_PROMPT = """You are writing direct copy-paste current affairs posts for Indian competitive exam aspirants (SSC, Banking, Railways, State PCS, UPSC) to share on Instagram and YouTube Shorts.
Using ONLY the extracted items below (never add outside facts, dates, or numbers):
1. Deduplicate overlapping stories and include ALL distinct, exam-relevant items (do NOT cap at 10).
2. Write in very simple, clear English—easy for any aspirant to understand in 5 seconds.
3. Do NOT use labels like "Core:", "Key facts:", "Exam angle:", or "Source:".
4. Format EVERY item cleanly like this:

1. <Short, Clear Headline>
<1-2 simple sentences explaining what happened, with exact key numbers/dates/places.>
#<Category> #CurrentAffairs

5. Leave one blank line between items so each post is easy to copy individually.
6. Put all source URLs only once at the very end under "Sources:".
"""


def env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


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
    if len(merged_input) > 120000:
        merged_input = "\n\n".join(slice_text_cleanly(merged_input, 120000)[:1])

    formatted_posts = call_gemini_with_retry(
        client,
        [
            MERGE_FORMAT_PROMPT,
            f"Date: {today}\nSources:\n" + "\n".join(source_lines) + f"\n\nExtracted Items:\n{merged_input}",
        ],
    )

    return (
        f"Daily Current Affairs — {today}\n\n"
        f"{formatted_posts}\n\n"
        f"Sources:\n" + "\n".join(source_lines)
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
    for idx, part in enumerate(parts, 1):
        payload = json.dumps({
            "chat_id": chat_id,
            "text": part[:4096],
            "disable_web_page_preview": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=25).read()
        if idx < len(parts):
            time.sleep(0.5)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        p = Path(path)
        if p.exists():
            print(f"[DEBUG] Font loaded ({'bold' if bold else 'regular'}): {path}", flush=True)
            return ImageFont.truetype(path, size)
    print(f"[DEBUG] Falling back to Pillow default font (size={size})", flush=True)
    return ImageFont.load_default()


def wrap_line(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
) -> list[str]:
    if not text.strip():
        return [""]
    words = text.split()
    lines, current = [], ""
    for word in words:
        test = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        w = bbox[2] - bbox[0]
        if w <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_note_images(
    text: str,
    today: str,
    width: int = NOTE_WIDTH,
    height: int = NOTE_HEIGHT,
) -> list[bytes]:
    margin_x, top_y, bottom_y = 80, 130, 100
    max_width = width - (margin_x * 2)

    title_font = load_font(38, bold=True)
    headline_font = load_font(34, bold=True)
    body_font = load_font(31, bold=False)
    tag_font = load_font(27, bold=False)
    line_height = 46

    body_text = text.split("\n\nSources:\n")[0]
    raw_lines = [ln.strip() for ln in body_text.splitlines()]

    styled_lines: list[tuple[str, str]] = []
    headline_re = re.compile(r"^\d+\.\s+")
    dummy = Image.new("RGB", (width, height), "#FFFFFF")
    draw_dummy = ImageDraw.Draw(dummy)

    for ln in raw_lines:
        if not ln or ln.startswith("Daily Current Affairs"):
            if styled_lines and styled_lines[-1][1] != "gap":
                styled_lines.append(("", "gap"))
            continue
        if headline_re.match(ln):
            font, kind = headline_font, "headline"
        elif ln.startswith("#"):
            font, kind = tag_font, "tag"
        else:
            font, kind = body_font, "body"

        for wrapped in wrap_line(ln, font, max_width, draw_dummy):
            styled_lines.append((wrapped, kind))

    usable_h = height - top_y - bottom_y
    lines_per_page = max(1, usable_h // line_height)
    pages = [
        styled_lines[i:i + lines_per_page]
        for i in range(0, len(styled_lines), lines_per_page)
    ]
    print(
        f"[DEBUG] render_note_images: {len(styled_lines)} wrapped lines, "
        f"{lines_per_page} lines/page, {len(pages)} page(s)",
        flush=True,
    )

    images_bytes = []
    total_pages = len(pages)
    for idx, page_lines in enumerate(pages, 1):
        img = Image.new("RGB", (width, height), "#FFFFFF")
        draw = ImageDraw.Draw(img)

        header = f"Daily Current Affairs  •  {today}"
        if total_pages > 1:
            header += f"  ({idx}/{total_pages})"
        draw.text((margin_x, 54), header, fill="#111827", font=title_font)
        draw.line([(margin_x, 108), (width - margin_x, 108)], fill="#E5E7EB", width=2)

        y = top_y
        for line, kind in page_lines:
            if kind == "gap":
                y += int(line_height * 0.55)
                continue
            if kind == "headline":
                draw.text((margin_x, y), line, fill="#111827", font=headline_font)
            elif kind == "tag":
                draw.text((margin_x, y), line, fill="#4B5563", font=tag_font)
            else:
                draw.text((margin_x, y), line, fill="#1F2937", font=body_font)
            y += line_height

        buf = BytesIO()
        img.save(buf, format="PNG")
        png_data = buf.getvalue()
        images_bytes.append(png_data)
        print(f"[DEBUG] Page {idx}/{total_pages}: {len(png_data)} bytes", flush=True)

    return images_bytes


def send_telegram_photo(token: str, chat_id: str, png_bytes: bytes, caption: str = "", retries: int = 3) -> None:
    boundary = "----StudyMateBoundary7MA4YWxkTrZu0gW"
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{chat_id}\r\n'.encode("utf-8"),
    ]
    if caption:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="caption"\r\n\r\n{caption[:1024]}\r\n'.encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="photo"; filename="notes.png"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        + png_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body = b"".join(parts)
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendPhoto",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp.read()
                return
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"[ERROR] Telegram sendPhoto HTTP {e.code}: {err_body}", flush=True)
            raise
        except (urllib.error.URLError, ConnectionResetError, TimeoutError) as e:
            last_err = e
            wait_s = 2 * attempt
            print(f"[WARN] Telegram sendPhoto attempt {attempt} failed ({e}). Retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise last_err



def main() -> None:
    force_run = env_flag("FORCE_RUN", default=False)
    debug_images = env_flag("DEBUG_IMAGES", default=False)
    debug_skip_text = env_flag("DEBUG_SKIP_TEXT", default=False)

    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    seen = load_seen()
    print(f"[DEBUG] IST date={today}, force_run={force_run}, debug_images={debug_images}", flush=True)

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
        if url in seen and not force_run:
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

    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]

    if not debug_skip_text:
        send_telegram(token, chat_id, digest)
    else:
        print("[DEBUG] Skipping Telegram text chunks (DEBUG_SKIP_TEXT=true).", flush=True)

    try:
        note_images = render_note_images(digest, today)
        if debug_images:
            DEBUG_IMG_DIR.mkdir(parents=True, exist_ok=True)
        for idx, png in enumerate(note_images, 1):
            if debug_images:
                out_path = DEBUG_IMG_DIR / f"{today}_page_{idx}.png"
                out_path.write_bytes(png)
                print(f"[DEBUG] Saved artifact: {out_path}", flush=True)
            caption = (
                f"[DEBUG] Notes ({idx}/{len(note_images)}) — {today}"
                if len(note_images) > 1
                else f"[DEBUG] Notes — {today}"
            )
            send_telegram_photo(token, chat_id, png, caption=caption)
            if idx < len(note_images):
                time.sleep(0.5)
    except Exception:
        print("[ERROR] Image render/send failed:\n" + traceback.format_exc(), flush=True)
        raise

    if force_run:
        print("[DEBUG] FORCE_RUN active: skipping seen_articles.json and notes/ write.", flush=True)
    else:
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")
        seen.update(new_urls)
        save_seen(seen)

    print(
        f"[INFO] Completed debug run: {len(note_images)} image(s) from "
        f"{len(sources)} source(s): {', '.join(s['name'] for s in sources)}",
        flush=True,
    )


if __name__ == "__main__":
    main()