from base64 import b64encode
from datetime import datetime, timedelta, timezone
import html
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
import unicodedata
import urllib.error
import urllib.request
from google import genai
from google.genai import types
import weasyprint

STATE_FILE = Path("seen_articles.json")
NOTES_DIR = Path("notes")
HISTORY_FILE = NOTES_DIR / "recent_qa_history.json"
DEDUP_LOOKBACK_DAYS = 2
LOGO_CANDIDATES = [
    Path("assets/logo.png"),
    Path("assets/logo.jpg"),
    Path("assets/logo.jpeg"),
    Path("assets/logo.svg"),
    Path("logo.png"),
    Path("logo.svg"),
]
IST = timezone(timedelta(hours=5, minutes=30))

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

MAX_CHARS_PER_SOURCE = 28000
MAX_OUTPUT_TOKENS = 16384
TELEGRAM_CHUNK_LIMIT = 3800

Q_COLOR = "#1D4ED8"  # Bold blue for title and Q
A_COLOR = "#0F172A"  # Deep ink for A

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
Do NOT cap at 10 or any fixed count. Do NOT invent outside facts, dates, percentages, or names.
Exclude static GK, quizzes, course/pass ads, and fluff.

CRITICAL NAME RULE:
- Always preserve the FULL name of every person (especially judges, Chief Justices, committee chairpersons, appointees, winners, and leaders).
- NEVER replace a judge's or person's name with abbreviations or court initials (for example, never write "Justice S.C." or "Delimitation Commission" as a person's name). If the exact full name is missing from the source text, explicitly state "Name not specified in source" rather than guessing.

For each distinct item, output one block:
- Title: <short headline>
- Category: <National | Economy | Banking | Defence | Science & Tech | Appointments | Awards | Sports | International | Polity | Environment>
- Facts: <1 short factual sentence preserving ONLY exact verified names, dates, places, and figures from the text>
"""

MERGE_FORMAT_PROMPT = """You are writing direct copy-paste Telugu Q&A current affairs cards for AP/TS & Indian competitive exam aspirants (Groups, SSC, Banking, Railways, UPSC).
Strictly ground EVERY word in the extracted items below. Never invent or extrapolate dates, numbers, amounts, percentages, or entities. If a figure or date is uncertain or absent, omit it.

1. Deduplicate overlapping stories and include ALL distinct, exam-relevant items (do NOT cap at 10).
2. Use natural hybrid exam Telugu: keep standard English acronyms for institutions/terms (SEZ, EPF, MSME, NTH, RBI, NIA, MoU, LoI, GDP, CPI, WPI, FDI, AI, ISRO, DRDO) in English/Latin script instead of transliterating acronyms into Telugu letters.
3. NEVER abbreviate or replace people's names—always write the full name of judges, chairpersons, appointees, and awardees (and never turn a commission/court abbreviation into a person's name). If a person's full name is not present in the extracted text, omit the name claim instead of fabricating initials.
4. Keep every Question short and clear in Telugu (natural exam-style phrasing).
5. Keep every Answer minimal (1 crisp Telugu sentence with exact verified figures/dates/names from the source).
6. Format EVERY item using this exact structure:

Q1. <తెలుగులో చిన్న ప్రశ్న?>
A. <ఖచ్చితమైన గణాంకాలు/తేదీలతో 1 చిన్న వాక్యం.>
#<CategorySingleWord>

7. Leave one blank line between items.
8. Do NOT add extra labels on items.
9. Do NOT include a Sources section or source names anywhere.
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
    lines = [line for line in lines if len(line) > 10]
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


def _item_signature(item: dict) -> set[str]:
    blob = f"{item.get('q', '')} {item.get('a', '')}".lower()
    tokens = re.findall(r"[a-z0-9]{3,}|[\u0c00-\u0c7f]{3,}", blob)
    stopwords = {
        "ఏమిటి", "ఎవరు", "ఎక్కడ", "ఎప్పుడు", "కోసం",
        "మరియు", "గురించి", "ప్రకారం", "the", "and", "for",
    }
    return {t for t in tokens if t not in stopwords}


def load_recent_history(target_dt: datetime, lookback_days: int = DEDUP_LOOKBACK_DAYS) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    cutoff = (target_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    return [row for row in data if row.get("date", "") >= cutoff]


def save_recent_history(target_str: str, items: list[dict], existing: list[dict]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    kept = [r for r in existing if r.get("date") != target_str]
    for it in items:
        kept.append({
            "date": target_str,
            "q": it.get("q", ""),
            "a": it.get("a", ""),
            "sig": sorted(_item_signature(it)),
        })
    HISTORY_FILE.write_text(
        json.dumps(kept[-1500:], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def filter_cross_day_duplicates(digest: str, target_dt: datetime) -> tuple[str, list[dict]]:
    body_text = renumber_qa_digest(digest.split("\n\nSources:\n", maxsplit=1)[0])
    items = parse_qa_items(body_text)
    target_str = target_dt.strftime("%Y-%m-%d")
    history = load_recent_history(target_dt, lookback_days=DEDUP_LOOKBACK_DAYS)
    prev_sigs = [set(r.get("sig", [])) for r in history if r.get("date") != target_str]

    kept_items: list[dict] = []
    for it in items:
        cur_sig = _item_signature(it)
        if not cur_sig:
            kept_items.append(it)
            continue
        is_dup = False
        for prev in prev_sigs:
            if not prev:
                continue
            overlap = len(cur_sig & prev) / max(1, min(len(cur_sig), len(prev)))
            if overlap >= 0.75:
                print(f"[DEDUP SKIP] Cross-day overlap ({overlap:.2f}): {it['q'][:70]}", flush=True)
                is_dup = True
                break
        if not is_dup:
            kept_items.append(it)

    rebuilt = []
    for idx, it in enumerate(kept_items, 1):
        tag_line = f"\n{it['tag']}" if it.get("tag") else ""
        rebuilt.append(f"Q{idx}. {it['q']}\nA. {it['a']}{tag_line}")

    new_digest = f"Study Mate Telugu — Daily Current Affairs Q&A ({target_str})\n\n" + "\n\n".join(rebuilt)
    return new_digest, kept_items


def find_affairscloud_url(target_dt: datetime) -> str | None:
    day_str = str(target_dt.day)
    month_year = target_dt.strftime("%B-%Y").lower()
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


def find_nextias_url(target_dt: datetime) -> str | None:
    today_slug = target_dt.strftime("%d-%m-%Y")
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


def find_insights_url(target_dt: datetime) -> str | None:
    date_path = target_dt.strftime("%Y/%m/%d")
    pattern = re.compile(
        rf"https://www\.insightsonindia\.com/{date_path}/upsc-current-affairs-[a-z0-9-]+/",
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
                    config=types.GenerateContentConfig(
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                        temperature=0.1,
                    ),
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
        if re.match(r"^\s*Sources:\s*$", line, re.I):
            break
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


def audit_digest_against_sources(digest: str, raw_audit: str) -> list[str]:
    audit_norm = re.sub(r"\s+", " ", raw_audit).lower()
    warnings: list[str] = []

    body = digest.split("\n\n", 1)[1] if "\n\n" in digest else digest

    for m in re.finditer(r"(?:justice|జస్టిస్)\s+[a-z]\.[a-z]?\.?", body, re.I):
        warnings.append(f"Abbreviated judge reference: {m.group(0)}")

    for block in body.split("\n\n"):
        q_match = re.search(r"^(Q\d+\..*)", block, re.M)
        q_label = q_match.group(1)[:60] if q_match else "Item"
        for name in set(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b", block)):
            if name.lower() not in audit_norm:
                warnings.append(f"{q_label} -> ungrounded entity '{name}'")
    return warnings



def build_digest(client: genai.Client, sources: list[dict], date_str: str) -> tuple[str, str]:
    extracted_blocks = []

    for s in sources:
        chunks = slice_text_cleanly(s["text"], MAX_CHARS_PER_SOURCE)
        print(f"[INFO] {s['name']} split into {len(chunks)} chunk(s).", flush=True)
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
    merge_chunks = slice_text_cleanly(raw_audit, 90000)
    merged_outputs = []
    for idx, m_chunk in enumerate(merge_chunks, 1):
        part_note = (
            f"\n(Batch {idx}/{len(merge_chunks)} — keep numbering starting at 1; script will renumber.)"
            if len(merge_chunks) > 1
            else ""
        )
        formatted = call_gemini_with_retry(
            client,
            [
                MERGE_FORMAT_PROMPT + part_note,
                f"Date: {date_str}\n\nExtracted Items:\n{m_chunk}",
            ],
        )
        cleaned_batch = re.split(r"\n+Sources:\s*\n", formatted, maxsplit=1)[0].strip()
        merged_outputs.append(cleaned_batch)

    formatted_posts = renumber_qa_digest("\n\n".join(merged_outputs))
    digest = f"Study Mate Telugu — Daily Current Affairs Q&A ({date_str})\n\n{formatted_posts}"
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


def send_telegram_document(token: str, chat_id: str, pdf_path: Path, caption: str = "") -> None:
    boundary = "----StudyMatePdfBoundary9xLm2pQ"
    pdf_bytes = pdf_path.read_bytes()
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
        f'Content-Disposition: form-data; name="document"; filename="{pdf_path.name}"\r\n'
        f"Content-Type: application/pdf\r\n\r\n".encode("utf-8")
        + pdf_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body = b"".join(parts)

    last_err = None
    for attempt in range(1, 4):
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendDocument",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"[ERROR] Telegram sendDocument HTTP {e.code}: {err_body}", flush=True)
            raise
        except Exception as e:
            last_err = e
            if attempt < 3:
                sleep_s = 5 * attempt
                print(
                    f"[WARN] Telegram upload attempt {attempt} failed ({e}). Retrying in {sleep_s}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Telegram sendDocument failed after retries: {last_err}")


def clean_display_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b-\u200f\ufeff\ufffc\ufffd]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(
        r"[^\u0C00-\u0C7F\u0020-\u007E\u2010-\u2015\u2018-\u201F\u20B9%°–—]",
        "",
        text,
    )
    return re.sub(r"[ \t]+", " ", text).strip()


def parse_qa_items(body_text: str) -> list[dict]:
    q_re = re.compile(r"^(Q\d+)[\.:]\s*(.+)$", re.I)
    items: list[dict] = []
    cur: dict | None = None

    for raw in body_text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith(("Study Mate Telugu", "డైలీ కరెంట్ అఫైర్స్", "Daily Current Affairs")):
            continue
        m = q_re.match(ln)
        if m:
            if cur:
                items.append(cur)
            cur = {"q_num": m.group(1).upper(), "q": m.group(2).strip(), "a": "", "tag": ""}
        elif ln.startswith("#"):
            tag = normalize_tag_line(ln)
            if cur and tag != "#CurrentAffairs":
                cur["tag"] = tag
        else:
            clean_a = re.sub(r"^A[\.:]\s*", "", ln, flags=re.I).strip()
            if cur is None:
                cur = {"q_num": "", "q": "", "a": clean_a, "tag": ""}
            else:
                cur["a"] = f"{cur['a']} {clean_a}".strip()

    if cur:
        items.append(cur)
    return items


def detect_telugu_font_family() -> str:
    res = subprocess.run(["fc-list", ":lang=te", "family"], capture_output=True, text=True)
    families = []
    for raw in res.stdout.splitlines():
        name = raw.split(",")[0].strip()
        if name and name not in families:
            families.append(name)
    for preferred in ("Noto Sans Telugu", "Noto Serif Telugu", "Lohit Telugu"):
        if preferred in families:
            return preferred
    return families[0] if families else "Lohit Telugu"


def get_logo_data_uri() -> str | None:
    env_logo = os.environ.get("LOGO_PATH", "").strip()
    candidates = ([Path(env_logo)] if env_logo else []) + LOGO_CANDIDATES
    for path in candidates:
        if path.exists() and path.is_file():
            ext = path.suffix.lower()
            mime = {
                ".svg": "image/svg+xml",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
            }.get(ext, "image/png")
            encoded = b64encode(path.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
    return None


def _build_cards_html(items: list[dict], slide_mode: bool = False) -> str:
    cards_html = []
    for it in items:
        q_num = clean_display_text(it["q_num"])
        q_label = f"{html.escape(q_num)}. " if q_num else ""
        q_text = html.escape(clean_display_text(it["q"]))
        a_text = html.escape(clean_display_text(it["a"]))
        tag_clean = clean_display_text(it["tag"])
        tag_html = f'<span class="tag">{html.escape(tag_clean)}</span>' if tag_clean else ""
        if slide_mode:
            cards_html.append(
                f'<article class="card">'
                f'<div class="q-row"><span class="q">{q_label}{q_text}</span>{tag_html}</div>'
                f'<div class="a-row"><span class="a-prefix">A.</span> <span class="a-text">{a_text}</span></div>'
                f"</article>"
            )
        else:
            cards_html.append(
                f'<article class="card">'
                f'<div class="card-top"><span class="q">{q_label}{q_text}</span>{tag_html}</div>'
                f'<div class="a"><span class="a-prefix">A.</span> {a_text}</div>'
                f"</article>"
            )
    return "".join(cards_html)


def render_telugu_pdf(digest: str, date_str: str, out_pdf: Path) -> None:
    """Telegram-friendly A4 PDF."""
    body_text = renumber_qa_digest(digest.split("\n\nSources:\n", maxsplit=1)[0])
    items = parse_qa_items(body_text)
    font_family = detect_telugu_font_family()

    try:
        display_date = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d-%m-%Y")
    except ValueError:
        display_date = date_str

    logo_uri = get_logo_data_uri()
    if logo_uri:
        logo_html = f'<img class="logo-img" src="{logo_uri}" alt="Study Mate Telugu Logo" />'
    else:
        logo_html = '<div class="logo-badge">SM</div>'

    cards_html = _build_cards_html(items, slide_mode=False)
    esc_font = html.escape(font_family)
    esc_date = html.escape(display_date)

    html_doc = f"""<!DOCTYPE html>
<html lang="te">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: A4 portrait;
    margin: 30mm 14mm 18mm 14mm;
    @top-center {{
      content: element(pageHeader);
      width: 100%;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: sans-serif;
      font-size: 8.5pt;
      color: #64748B;
    }}
  }}
  body {{
    font-family: "{esc_font}", "Lohit Telugu", "Noto Sans Telugu", sans-serif;
    color: {A_COLOR};
    background: #FFFFFF;
    margin: 0;
    line-height: 1.5;
  }}
  .page-header {{
    position: running(pageHeader);
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    padding: 4px 0 8px 0;
    border-bottom: 2px solid #93C5FD;
  }}
  .logo-img {{
    width: 42px;
    height: 42px;
    object-fit: cover;
    border-radius: 50%;
    border: 1.5px solid #93C5FD;
    background: #FFFFFF;
    flex-shrink: 0;
  }}
  .logo-badge {{
    width: 42px;
    height: 42px;
    border-radius: 50%;
    background: {Q_COLOR};
    color: #FFFFFF;
    font-family: sans-serif;
    font-size: 12.5pt;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .title-banner {{
    flex: 1;
    background: #EFF6FF;
    border: 1px solid #93C5FD;
    border-radius: 8px;
    padding: 8px 14px;
    color: {Q_COLOR};
    font-size: 14pt;
    font-weight: 700;
    line-height: 1.25;
    text-align: center;
    white-space: nowrap;
  }}
  .card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid {Q_COLOR};
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 10px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .card-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 5px;
  }}
  .q {{
    font-size: 11.2pt;
    font-weight: 700;
    color: {Q_COLOR};
    flex: 1;
    line-height: 1.45;
  }}
  .tag {{
    font-size: 8pt;
    color: #334155;
    background: #E2E8F0;
    padding: 2px 7px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .a {{
    font-size: 10.2pt;
    color: {A_COLOR};
  }}
  .a-prefix {{
    font-weight: 700;
    color: #0F172A;
    margin-right: 3px;
  }}
</style>
</head>
<body>
  <div class="page-header">
    {logo_html}
    <div class="title-banner">Daily Current Affairs Q&amp;A - Date: {esc_date}</div>
  </div>
  {cards_html}
</body>
</html>
"""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=html_doc).write_pdf(str(out_pdf))


def render_slides_pdf(digest: str, date_str: str, out_pdf: Path, cards_per_slide: int = 5) -> None:
    """Instagram/image-friendly 4:5 slide PDF (5 cards/slide) with high-contrast Q & A."""
    body_text = renumber_qa_digest(digest.split("\n\nSources:\n", maxsplit=1)[0])
    items = parse_qa_items(body_text)
    font_family = detect_telugu_font_family()
    cards_per_slide = max(1, cards_per_slide)
    slides = [items[i:i + cards_per_slide] for i in range(0, len(items), cards_per_slide)] or [[]]

    try:
        display_date = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d-%m-%Y")
    except ValueError:
        display_date = date_str

    logo_uri = get_logo_data_uri()
    if logo_uri:
        logo_html = f'<img class="logo-img" src="{logo_uri}" alt="Study Mate Telugu Logo" />'
    else:
        logo_html = '<div class="logo-badge">SM</div>'

    esc_font = html.escape(font_family)
    esc_date = html.escape(display_date)

    slide_sections = []
    total_slides = len(slides)
    for idx, slide_items in enumerate(slides, 1):
        cards_html = _build_cards_html(slide_items, slide_mode=True)
        break_cls = " slide-break" if idx < total_slides else ""
        slide_sections.append(
            f'<section class="slide{break_cls}">'
            f'<header class="slide-header">'
            f"{logo_html}"
            f'<div class="title-banner">Daily Current Affairs Q&amp;A - Date: {esc_date}</div>'
            f"</header>"
            f'<div class="cards-wrap">{cards_html}</div>'
            f'<footer class="slide-footer">{idx} / {total_slides}</footer>'
            f"</section>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="te">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: 285mm 356.25mm;
    margin: 0;
  }}
  body {{
    font-family: "{esc_font}", "Lohit Telugu", "Noto Sans Telugu", sans-serif;
    color: {A_COLOR};
    background: #FFFFFF;
    margin: 0;
    padding: 0;
  }}
  .slide {{
    width: 285mm;
    height: 356.25mm;
    box-sizing: border-box;
    padding: 9mm 9mm 8mm 9mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: #FFFFFF;
  }}
  .slide-break {{
    break-after: page;
    page-break-after: always;
  }}
  .slide-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding-bottom: 10px;
    border-bottom: 3.5px solid #93C5FD;
  }}
  .logo-img {{
    width: 76px;
    height: 76px;
    object-fit: cover;
    border-radius: 50%;
    border: 2.5px solid #93C5FD;
    background: #FFFFFF;
    flex-shrink: 0;
  }}
  .logo-badge {{
    width: 76px;
    height: 76px;
    border-radius: 50%;
    background: {Q_COLOR};
    color: #FFFFFF;
    font-family: sans-serif;
    font-size: 22pt;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .title-banner {{
    flex: 1;
    background: #EFF6FF;
    border: 2px solid #93C5FD;
    border-radius: 12px;
    padding: 14px 18px;
    color: {Q_COLOR};
    font-size: 23pt;
    font-weight: 700;
    line-height: 1.25;
    text-align: center;
    white-space: nowrap;
  }}
  .cards-wrap {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 12px;
    padding: 12px 0 8px 0;
  }}
  .card {{
    display: flex;
    flex-direction: column;
    background: #FFFFFF;
    border: 2px solid #CBD5E1;
    border-left: 9px solid {Q_COLOR};
    border-radius: 12px;
    overflow: hidden;
    break-inside: avoid;
  }}
  .q-row {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    background: #EFF6FF;
    padding: 12px 16px;
    border-bottom: 1.5px solid #DBEAFE;
  }}
  .q {{
    font-size: 23pt;
    font-weight: 700;
    color: {Q_COLOR};
    line-height: 1.45;
    flex: 1;
  }}
  .tag {{
    font-size: 13.5pt;
    font-weight: 700;
    color: #1E3A8A;
    background: #DBEAFE;
    padding: 4px 12px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .a-row {{
    display: flex;
    align-items: flex-start;
    padding: 13px 16px;
    background: #F8FAFC;
    line-height: 1.48;
  }}
  .a-prefix {{
    font-size: 20.5pt;
    font-weight: 700;
    color: {Q_COLOR};
    margin-right: 6px;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .a-text {{
    font-size: 20pt;
    font-weight: 600;
    color: {A_COLOR};
  }}
  .slide-footer {{
    text-align: right;
    font-family: sans-serif;
    font-size: 12.5pt;
    font-weight: 700;
    color: #64748B;
    padding-top: 2px;
  }}
</style>
</head>
<body>
  {"".join(slide_sections)}
</body>
</html>
"""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=html_doc).write_pdf(str(out_pdf))


def main() -> None:
    for var in ("GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if not os.environ.get(var):
            raise RuntimeError(f"Missing required environment variable: {var}")

    force_run = env_flag("FORCE_RUN", default=False)
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    cards_per_slide = int(os.environ.get("CARDS_PER_SLIDE", "5").strip() or "5")

    seen = load_seen()
    prior_history = load_recent_history(now_ist, lookback_days=DEDUP_LOOKBACK_DAYS)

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
    digest, kept_items = filter_cross_day_duplicates(digest, now_ist)

    if not kept_items:
        print("[INFO] All extracted Q&A items were cross-day duplicates. Skipping send.", flush=True)
        seen.update(new_urls)
        save_seen(seen)
        return

    warnings = audit_digest_against_sources(digest, raw_audit)
    for w in warnings:
        print(f"[AUDIT WARN] {w}", flush=True)

    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]

    send_telegram(token, chat_id, digest)

    telegram_pdf = NOTES_DIR / f"{today}_Telugu_QA.pdf"
    slides_pdf = NOTES_DIR / f"{today}_Telugu_QA_Slides.pdf"

    try:
        render_telugu_pdf(digest=digest, date_str=today, out_pdf=telegram_pdf)
        send_telegram_document(
            token,
            chat_id,
            telegram_pdf,
            caption=f"Study Mate Telugu — Daily Current Affairs Q&A PDF ({today})",
        )

        render_slides_pdf(
            digest=digest,
            date_str=today,
            out_pdf=slides_pdf,
            cards_per_slide=cards_per_slide,
        )
        send_telegram_document(
            token,
            chat_id,
            slides_pdf,
            caption=f"Study Mate Telugu — Instagram Slide PDF ({today}, {cards_per_slide} Qs/slide)",
        )
    except Exception:
        print("[ERROR] PDF render/send failed:\n" + traceback.format_exc(), flush=True)
        raise

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")
    (NOTES_DIR / f"{today}_raw.txt").write_text(raw_audit + "\n", encoding="utf-8")
    save_recent_history(today, kept_items, prior_history)
    seen.update(new_urls)
    save_seen(seen)

    print(
        f"[INFO] Completed {today}: {len(kept_items)} unique Q&As, 2 PDFs "
        f"({telegram_pdf.name}, {slides_pdf.name}), {len(warnings)} audit warning(s), "
        f"from {len(sources)} source(s): {', '.join(s['name'] for s in sources)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
