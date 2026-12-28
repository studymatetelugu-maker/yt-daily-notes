import json
import os
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
from google import genai
from google.genai import types

STATE_FILE = Path("seen_videos.json")
NOTES_DIR = Path("notes")
MAX_VIDEOS_PER_RUN = 3

CHANNEL_FEEDS = [
    "https://www.youtube.com/feeds/videos.xml?channel_id=UCgM9qPLv7R-hTRQIGa4wgKA",  # @Testbook
    "https://www.youtube.com/feeds/videos.xml?channel_id=UCIl28Ab-H-3LYIPw4hhQexA",   # @CrazyGkTrick
]

PROMPT = """Summarize this YouTube video into clean Markdown notes:
- **TL;DR** (2-3 lines)
- **Key Takeaways** (bullet points)
- **Timestamps / Sections** (if clear)
- **Claims or Numbers to Verify**
"""

def load_seen() -> set[str]:
    return set(json.loads(STATE_FILE.read_text(encoding="utf-8"))) if STATE_FILE.exists() else set()

def save_seen(seen: set[str]) -> None:
    STATE_FILE.write_text(json.dumps(sorted(seen), indent=2) + "\n", encoding="utf-8")

def fetch_new_videos(seen: set[str]) -> list[dict]:
    ns = {"atom": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
    videos = []
    for url in CHANNEL_FEEDS:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        xml_data = urllib.request.urlopen(req, timeout=25).read()
        root = ET.fromstring(xml_data)
        for entry in root.findall("atom:entry", ns):
            vid = entry.findtext("yt:videoId", default="", namespaces=ns).strip()
            if vid and vid not in seen:
                videos.append({
                    "id": vid,
                    "title": (entry.findtext("atom:title", default="", namespaces=ns) or "Untitled").strip(),
                    "url": f"https://www.youtube.com/watch?v={vid}",
                })
    return videos[:MAX_VIDEOS_PER_RUN]

# REPLACE THIS ENTIRE FUNCTION in your original daily_notes.py:
def summarize_video(client: genai.Client, video: dict) -> str:
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                PROMPT,
                types.Part.from_uri(file_uri=video["url"], mime_type="video/mp4"),
            ],
        )
        body = (response.text or "No summary returned.").strip()
        return f"### {video['title']}\n{video['url']}\n\n{body}"
    except Exception as e:
        err = str(e)
        if "no supported video format is available" not in err and "INVALID_ARGUMENT" not in err:
            raise

        # Fallback 1: try transcript text if installed
        try:
            from youtube_transcript_api import YouTubeTranscriptApi

            transcript_items = YouTubeTranscriptApi.get_transcript(video["id"])
            transcript_text = " ".join(item["text"] for item in transcript_items).strip()
            if transcript_text:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=[
                        PROMPT,
                        f"Video title: {video['title']}\nTranscript:\n{transcript_text[:30000]}",
                    ],
                )
                body = (response.text or "No summary returned.").strip()
                return f"### {video['title']} *(transcript fallback)*\n{video['url']}\n\n{body}"
        except Exception:
            pass

        # Fallback 2: don't fail the whole run over one unplayable video
        return (
            f"### {video['title']}\n{video['url']}\n\n"
            f"- **Skipped:** Gemini could not process this video format (likely a Short, live stream, or restricted upload)."
        )


def send_telegram(token: str, chat_id: str, text: str) -> None:
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
    chunk_size = 3800  # Stay safely below Telegram's 4096-char message limit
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
    new_videos = fetch_new_videos(seen)
    if not new_videos:
        print("No new videos.")
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    notes = [summarize_video(client, v) for v in new_videos]

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    digest = f"# YouTube Notes ({today})\n\n" + "\n\n---\n\n".join(notes)
    (NOTES_DIR / f"{today}.md").write_text(digest + "\n", encoding="utf-8")

    send_telegram(
        os.environ["TELEGRAM_BOT_TOKEN"],
        os.environ["TELEGRAM_CHAT_ID"],
        digest,
    )

    seen.update(v["id"] for v in new_videos)
    save_seen(seen)

if __name__ == "__main__":
    main()
