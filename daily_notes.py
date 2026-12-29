import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
from google import genai

STATE_FILE = Path("seen_articles.json")
NOTES_DIR = Path("notes")
MAX_ARTICLES_PER_RUN = 15

# Reliable, exam-focused current affairs RSS feeds (no YouTube IP blocks)
RSS_FEEDS = [
    "https://affairscloud.com/feed/",            # AffairsCloud
    "https://www.nextias.com/blog/feed/",        # NEXT IAS Current Affairs
    "https://forumias.com/blog/feed/",           # ForumIAS Blog
]
PROMPT = """You are creating daily current affairs content for Indian competitive exam aspirants (SSC, Banking, Railways, State PCS, UPSC).
Using ONLY the verified news items provided below (do NOT add outside facts, dates, or numbers):
1. Select the **10 most exam-relevant current affairs items**.
2. Format them as clean Markdown ready to share on Instagram or YouTube Shorts:
   - **Numbered 1 to 10**
   - **Headline (bold)** + 1–2 concise, factual sentences including exact names, dates, and numbers from the source.
   - Add a short **[Category]** tag (e.g., Economy, Defence, Science & Tech, Sports, Appointments, Schemes).
3. Include the source name at the end of each point.
4. If fewer than 10 distinct exam-relevant items are provided, include only the verified ones—never invent filler items.
"""

def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()

def load_seen() -> set[str]:
    return set(json.loads(STATE_FILE.read_text(encoding="utf-8"))) if STATE_FILE.exists() else set()

def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(seen)[-500:], indent=2) + "\n", encoding="utf-8")

def fetch_new_articles(seen: set[str]) -> list[dict]:
    articles = []
    for feed_url in RSS_FEEDS:
        source_name = "GKToday" if "GeneralKnowledgeToday" in feed_url else "AffairsCloud"
        try:
            req = urllib.request.Request(feed_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                xml_data = resp.read()
        except Exception as e:
            print(f"[WARN] Failed feed {feed_url}: {e}", flush=True)
            continue

        try:
            root = ET.fromstring(xml_data.strip())
        except Exception as e:
            print(f"[WARN] XML parse error for {feed_url}: {e}", flush=True)
            continue

        for item in root.findall(".//item"):
            link = (item.findtext("link") or "").strip()
            title = strip_html(item.findtext("title") or "")
            desc = strip_html(item.findtext("description") or "")
            guid = (item.findtext("guid") or link).strip()

            # Skip empty items, already-seen items, or pure promo/offer/quiz links
            if not guid or not title or guid in seen:
                continue
            low_title = title.lower()
            if any(skip in low_title for skip in ["quiz", "pdf download", "offer", "course", "test series"]):
                continue

            articles.append({
                "id": guid,
                "source": source_name,
                "title": title,
                "summary": desc[:800],
                "url": link,
            })

    return articles[:MAX_ARTICLES_PER_RUN]

def build_digest(client: genai.Client, articles: list[dict], today: str) -> str:
    payload_lines = []
    for idx, a in enumerate(articles, 1):
        payload_lines.append(
            f"{idx}. [{a['source']}] {a['title']}\n   Details: {a['summary']}\n   URL: {a['url']}"
        )
    raw_block = "\n\n".join(payload_lines)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[PROMPT, f"Date: {today}\n\nVerified RSS Items:\n{raw_block}"],
    )
    body = (response.text or "No summary returned.").strip()
    return f"# Daily Current Affairs ({today})\n\n{body}"

def send_telegram(token: str, chat_id: str, text: str) -> None:
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
    chunk_size = 3800
    for i in range(0, len(text), chunk_size):
        payload = json.dumps({
            "chat_id": chat_id,
            "text": text[i:i + chunk_size],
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
    seen = load_seen()
    articles = fetch_new_articles(seen)
    if not articles:
        print("No new current affairs articles found.", flush=True)
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    digest = build_digest(client, articles, today)

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")

    send_telegram(
        os.environ["TELEGRAM_BOT_TOKEN"],
        os.environ["TELEGRAM_CHAT_ID"],
        digest,
    )

    seen.update(a["id"] for a in articles)
    save_seen(seen)
    print(f"Sent digest from {len(articles)} articles.", flush=True)

if __name__ == "__main__":
    main()
