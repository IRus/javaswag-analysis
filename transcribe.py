"""Transcribe JavaSwag from RSS with Python 3.10+ and ASSEMBLYAI_API_KEY.

python3 transcribe.py                 # count missing episodes
python3 transcribe.py --submit 77     # transcribe one episode
python3 transcribe.py --submit        # transcribe all missing episodes
"""
import argparse
import http.client
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.request import urlopen

FEED = "https://javaswag.github.io/index.xml"
MODEL = "assemblyai-stt-3-7"
ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
OUT = ROOT / "transcripts"


class RejectedRequest(RuntimeError):
    """The API explicitly declined a submission without creating a job."""


def episodes():
    with urlopen(FEED, timeout=30) as response:
        items = ET.parse(response).findall("./channel/item")
    result = {}
    for item in items:
        audio = item.find("enclosure")
        if audio is None:
            continue
        title = item.findtext("title").strip()
        number = int(title.split()[0].removeprefix("#"))
        if number in result:
            raise ValueError(f"Duplicate episode #{number}")
        result[number] = dict(title=title, page_url=item.findtext("link"),
                              audio_url=audio.attrib["url"], pub_date=item.findtext("pubDate"),
                              duration=item.findtext("{http://www.itunes.com/dtds/podcast-1.0.dtd}duration"))
    if not result:
        raise ValueError("Empty feed")
    return result


def request(path="", body=None):
    connection = http.client.HTTPSConnection("api.assemblyai.com", timeout=120)
    try:
        connection.request("POST" if body else "GET", "/v2/transcript" + path,
                           json.dumps(body) if body else None, headers={
                               "authorization": os.environ["ASSEMBLYAI_API_KEY"],
                               "content-type": "application/json",
                           })
        response = connection.getresponse()
        if response.status >= 400:
            message = f"HTTP {response.status}: {response.read(400).decode(errors='replace')}"
            if body and response.status in (400, 401, 402, 403, 422, 429):
                raise RejectedRequest(message)
            raise RuntimeError(message)
        return json.load(response)
    finally:
        connection.close()


def timestamp(ms):
    minutes, seconds = divmod(ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def output_path(number, ep):
    title = re.sub(r'[\\/:*?"<>|]', "–", ep["title"].split(" ", 1)[1])
    return OUT / f"{number:03} {title}.md"


def header(ep):
    date = parsedate_to_datetime(ep["pub_date"]).date()
    return [f"# №{ep['title'][1:]}", "",
            f"[JavaSwag]({ep['page_url']}) · {date} · "
            f"[Аудио]({ep['audio_url']}) · {ep['duration']}", ""]


def paragraphs(turn):
    """Split monologues near sentence boundaries using word-level timestamps."""
    words = turn.get("words") or []
    if " ".join(w["text"] for w in words) != turn["text"].strip():
        yield turn["start"], turn["text"].strip()
        return
    start = words[0]["start"]
    parts = []
    for word in words:
        elapsed = word["start"] - start
        if parts and (elapsed >= 60_000 or
                      (elapsed >= 30_000 and parts[-1].rstrip('»”"').endswith((".", "!", "?", "…")))):
            yield start, " ".join(parts)
            start = word["start"]
            parts = []
        parts.append(word["text"])
    yield start, " ".join(parts)


def render(ep, data):
    if data["audio_url"] != ep["audio_url"] or data["status"] != "completed":
        raise ValueError("Unexpected transcript source or status")
    turns = data.get("utterances")
    if not turns or not all(t.get("speaker") and t["text"].strip() for t in turns):
        raise ValueError("Missing speaker turns")
    if any("\ufffd" in turn["text"] for turn in turns):
        raise ValueError("Invalid character in transcript. Check the original audio before publishing.")
    lines = header(ep) + [f"Автоматическая расшифровка AssemblyAI ({data['speech_model_used']}).", ""]
    for turn in turns:
        for start, text in paragraphs(turn):
            lines.extend([f"**{timestamp(start)} · {turn['speaker']}** {text}", ""])
    return "\n".join(lines)


def save(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def process(item):
    number, ep = item
    job = WORK / f"{number}.id"
    output = output_path(number, ep)
    try:
        if output.exists():
            return True
        if not job.exists():
            # Never retry a paid submission automatically after a lost response.
            try:
                with job.open("x") as handle:
                    data = request(body={"audio_url": ep["audio_url"], "speech_models": [MODEL],
                                         "language_codes": ["ru", "en"], "speaker_labels": True})
                    handle.write(data["id"])
            except RejectedRequest:
                job.unlink()
                raise
            print(f"#{number} submitted", flush=True)
        job_id = job.read_text().strip()
        if not job_id:
            raise ValueError(f"Check AssemblyAI dashboard before retrying. Empty {job}")
        deadline = time.monotonic() + 4 * 3600
        while time.monotonic() < deadline:
            data = request("/" + job_id)
            if data["status"] == "completed":
                save(output, render(ep, data))
                job.unlink()
                print(f"#{number} completed, {len(data['utterances'])} turns", flush=True)
                return True
            if data["status"] == "error":
                # Terminal errors (including insufficient credit) need a new job on the next run.
                job.unlink()
                raise RuntimeError(data.get("error") or "Transcription failed")
            if data["status"] not in ("queued", "processing"):
                raise RuntimeError(data["status"])
            time.sleep(20)
        raise TimeoutError("Resume with the same command")
    except Exception as error:
        print(f"#{number} failed: {error}", flush=True)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="*", type=int, help="Episode numbers (default: all missing)")
    parser.add_argument("--submit", action="store_true", help="Allow paid transcription, resume previous jobs")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    feed = episodes()
    todo = [(n, feed[n]) for n in dict.fromkeys(args.numbers or feed)
            if not any(OUT.glob(f"{n:03} *.md"))]
    print(f"{len(todo)} missing episodes of {len(feed)}", flush=True)
    if todo:
        print("Missing:", ", ".join(str(n) for n, _ in todo), flush=True)
    if not todo or not args.submit:
        return
    if not os.getenv("ASSEMBLYAI_API_KEY"):
        parser.error("Set ASSEMBLYAI_API_KEY")
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, todo))
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
