import html
import json
import os
import re
import subprocess
import tempfile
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
NOTE_HEIGHT = 1350  # 4:5 Instagram carousel
Q_COLOR = "#1D4ED8"  # Blue for questions; switch to "#B91C1C" for red
A_COLOR = "#111827"  # Black for answers

CATEGORY_TAG_MAP = {
    "science & tech": "#ScienceTech",
    "science and tech": "#ScienceTech",
    "current affairs": "#CurrentAffairs",
}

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
- Facts: <1 short factual sentence preserving exact verified names, dates, places, and figures from the text>
"""

MERGE_FORMAT_PROMPT = """You are writing direct copy-paste Telugu Q&A current affairs cards for AP/TS & Indian competitive exam aspirants (Groups, SSC, Banking, Railways, UPSC).
Use ONLY the extracted items below. Never invent outside facts, dates, or numbers.
If a number, date, or entity is not explicitly in the extracted items, omit that claim rather than guessing.

1. Deduplicate overlapping stories and include ALL distinct, exam-relevant items (do NOT cap at 10).
2. Keep every Question short and clear in Telugu (natural exam-style phrasing).
3. Keep every Answer minimal (1 crisp Telugu sentence with exact figures/dates/names from the source).
4. Format EVERY item using this exact structure:

Q1. <తెలుగులో చిన్న ప్రశ్న?>
A. <ఖచ్చితమైన గణాంకాలు/తేదీలతో 1 చిన్న వాక్యం.>
#<CategorySingleWord>

5. Leave one blank line between items.
6. Do NOT add extra labels on items.
7. Put all source URLs only once at the very end under "Sources:".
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


def normalize_tag_line(line: str) -> str:
    low = line.lstrip("#").strip().lower()
    if low in CATEGORY_TAG_MAP:
        return CATEGORY_TAG_MAP[low]
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", line.lstrip("#").title())
    return f"#{cleaned}" if cleaned else "#CurrentAffairs"


def renumber_qa_digest(text: str) -> str:
    q_counter = 0
    out_lines = []
    q_pattern = re.compile(r"^\s*Q\d*[\.:]\s*(.+)$", re.I)
    for line in text.splitlines():
        m = q_pattern.match(line)
        if m:
            q_counter += 1
            out_lines.append(f"Q{q_counter}. {m.group(1).strip()}")
        elif line.strip().startswith("#"):
            tag = normalize_tag_line(line)
            if tag != "#CurrentAffairs":
                out_lines.append(tag)
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def build_digest(client: genai.Client, sources: list[dict], today: str) -> tuple[str, str]:
    extracted_blocks = []
    source_lines = []

    for s in sources:
        source_lines.append(f"- {s['name']}: {s['url']}")
        chunks = slice_text_cleanly(s["text"], MAX_CHARS_PER_SOURCE)
        print(f"[DEBUG] {s['name']} split into {len(chunks)} chunk(s).", flush=True)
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

    raw_audit = "\n\n".join(extracted_blocks)
    # Keep full multi-chunk coverage for merge instead of hard-slicing at 120k.
    merge_chunks = slice_text_cleanly(raw_audit, 90000)
    merged_outputs = []
    for idx, m_chunk in enumerate(merge_chunks, 1):
        part_note = f"\n(Batch {idx}/{len(merge_chunks)} — keep numbering starting at 1; script will renumber.)" if len(merge_chunks) > 1 else ""
        formatted = call_gemini_with_retry(
            client,
            [
                MERGE_FORMAT_PROMPT + part_note,
                f"Date: {today}\nSources:\n" + "\n".join(source_lines) + f"\n\nExtracted Items:\n{m_chunk}",
            ],
        )
        merged_outputs.append(formatted)

    formatted_posts = renumber_qa_digest("\n\n".join(merged_outputs))
    digest = (
        f"డైలీ కరెంట్ అఫైర్స్ Q&A — {today}\n\n"
        f"{formatted_posts}\n\n"
        f"Sources:\n" + "\n".join(source_lines)
    )
    return digest, raw_audit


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


def parse_qa_cards(body_text: str) -> list[list[tuple[str, str]]]:
    q_re = re.compile(r"^Q\d+[\.:]\s*", re.I)
    cards: list[list[tuple[str, str]]] = []
    current_card: list[tuple[str, str]] = []

    for raw in body_text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith(("డైలీ కరెంట్ అఫైర్స్", "Daily Current Affairs")):
            continue
        if q_re.match(ln):
            if current_card:
                cards.append(current_card)
            current_card = [(ln, "question")]
        elif ln.startswith("#"):
            tag = normalize_tag_line(ln)
            if tag != "#CurrentAffairs":
                current_card.append((tag, "tag"))
        else:
            if not current_card:
                current_card = [(ln, "answer")]
            else:
                current_card.append((ln, "answer"))

    if current_card:
        cards.append(current_card)
    return cards


def has_pango_view() -> bool:
    return subprocess.run(["which", "pango-view"], capture_output=True).returncode == 0


def render_telugu_page_pango(
    header: str,
    page_cards: list[list[tuple[str, str]]],
    width: int = NOTE_WIDTH,
    height: int = NOTE_HEIGHT,
) -> bytes:
    """Render a crisp Telugu Q&A page via Pango markup, with stderr logging & safe fallback."""
    def sanitize_text(s: str) -> str:
        s = html.unescape(s)
        s = re.sub(r"<[^>]+>", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    esc = html.escape
    card_html_parts = []
    for card in page_cards:
        lines_html = []
        for ln, kind in card:
            clean = sanitize_text(ln)
            if not clean:
                continue
            if kind == "question":
                lines_html.append(
                    f'<span foreground="{Q_COLOR}" weight="bold" size="25000">{esc(clean)}</span>'
                )
            elif kind == "tag":
                lines_html.append(
                    f'<span foreground="#6B7280" size="19000">{esc(clean)}</span>'
                )
            else:
                lines_html.append(
                    f'<span foreground="{A_COLOR}" size="22500">{esc(clean)}</span>'
                )
        if lines_html:
            card_html_parts.append("<br/>".join(lines_html))

    body_markup = "<br/><br/>".join(card_html_parts)
    markup = (
        f'<span font_family="Noto Sans Telugu, Lohit Telugu, Sans">'
        f'<span weight="bold" size="28000" foreground="{A_COLOR}">{esc(sanitize_text(header))}</span>'
        f"<br/><br/>{body_markup}</span>"
    )

    with tempfile.NamedTemporaryFile("w", suffix=".markup", encoding="utf-8", delete=False) as tf:
        tf.write(markup)
        markup_path = Path(tf.name)
    out_path = markup_path.with_suffix(".png")

    try:
        cmd = [
            "pango-view",
            "--markup",
            "--background", "#FFFFFF",
            "--width", str(width - 128),
            "--margin", "56",
            "--output", str(out_path),
            str(markup_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[ERROR] pango-view failed (rc={res.returncode}): {res.stderr.strip()}", flush=True)
            print(f"[DEBUG] markup preview: {markup[:600]}", flush=True)
            # Fallback to plain-text pango-view without --markup
            plain_text = sanitize_text(header) + "\n\n" + "\n\n".join(
                "\n".join(sanitize_text(ln) for ln, _ in card) for card in page_cards
            )
            markup_path.write_text(plain_text, encoding="utf-8")
            res2 = subprocess.run(
                [
                    "pango-view",
                    "--background", "#FFFFFF",
                    "--width", str(width - 128),
                    "--margin", "56",
                    "--output", str(out_path),
                    str(markup_path),
                ],
                capture_output=True,
                text=True,
            )
            if res2.returncode != 0:
                print(f"[ERROR] plain pango-view also failed: {res2.stderr.strip()}", flush=True)
                img = Image.new("RGB", (width, height), "#FFFFFF")
                draw = ImageDraw.Draw(img)
                draw.text((64, 60), sanitize_text(header), fill=A_COLOR, font=ImageFont.load_default())
                buf = BytesIO()
                img.save(buf, format="PNG")
                return buf.getvalue()

        rendered = Image.open(out_path).convert("RGB")
        canvas = Image.new("RGB", (width, height), "#FFFFFF")
        x_off = max(0, (width - rendered.width) // 2)
        canvas.paste(
            rendered.crop((0, 0, min(width, rendered.width), min(height, rendered.height))),
            (x_off, 0),
        )
        buf = BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        markup_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)



def render_note_images(
    text: str,
    today: str,
    width: int = NOTE_WIDTH,
    height: int = NOTE_HEIGHT,
) -> list[bytes]:
    body_text = renumber_qa_digest(text.split("\n\nSources:\n")[0])
    cards = parse_qa_cards(body_text)

    # Approximate 6-7 cards per page for Pango; fallback Pillow uses exact line packing.
    cards_per_page = 6
    pages = [cards[i:i + cards_per_page] for i in range(0, len(cards), cards_per_page)] or [[[]]]
    use_pango = has_pango_view()
    print(f"[DEBUG] Renderer selected: {'pango-view' if use_pango else 'Pillow fallback'}", flush=True)

    images_bytes = []
    total_pages = len(pages)
    for idx, page_cards in enumerate(pages, 1):
        header = f"డైలీ కరెంట్ అఫైర్స్ Q&A • {today}"
        if total_pages > 1:
            header += f" ({idx}/{total_pages})"
        if use_pango:
            png = render_telugu_page_pango(header, page_cards, width=width, height=height)
        else:
            img = Image.new("RGB", (width, height), "#FFFFFF")
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default()
            y = 60
            draw.text((64, y), header, fill=A_COLOR, font=font)
            y += 40
            for card in page_cards:
                for ln, kind in card:
                    color = Q_COLOR if kind == "question" else ("#6B7280" if kind == "tag" else A_COLOR)
                    draw.text((64, y), ln, fill=color, font=font)
                    y += 26
                y += 18
            buf = BytesIO()
            img.save(buf, format="PNG")
            png = buf.getvalue()
        images_bytes.append(png)
        print(f"[DEBUG] Page {idx}/{total_pages}: {len(png)} bytes", flush=True)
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
    digest, raw_audit = build_digest(client, sources, today)

    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]

    if not debug_skip_text:
        send_telegram(token, chat_id, digest)

    try:
        note_images = render_note_images(digest, today)
        if debug_images:
            DEBUG_IMG_DIR.mkdir(parents=True, exist_ok=True)
        for idx, png in enumerate(note_images, 1):
            if debug_images:
                (DEBUG_IMG_DIR / f"{today}_te_page_{idx}.png").write_bytes(png)
            caption = (
                f"Telugu Q&A ({idx}/{len(note_images)}) — {today}"
                if len(note_images) > 1
                else f"Telugu Q&A — {today}"
            )
            send_telegram_photo(token, chat_id, png, caption=caption)
            if idx < len(note_images):
                time.sleep(1.0)
    except Exception:
        print("[ERROR] Image render/send failed:\n" + traceback.format_exc(), flush=True)
        raise

    if force_run:
        print("[DEBUG] FORCE_RUN active: skipping seen_articles.json and notes/ write.", flush=True)
    else:
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")
        (NOTES_DIR / f"{today}_raw.txt").write_text(raw_audit + "\n", encoding="utf-8")
        seen.update(new_urls)
        save_seen(seen)

    print(
        f"[INFO] Sent Telugu digest + {len(note_images)} image(s) from "
        f"{len(sources)} source(s): {', '.join(s['name'] for s in sources)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
