"""Transcribe JavaSwag from RSS with Python 3.10+ and ASSEMBLYAI_API_KEY.

python3 transcribe.py                 # count missing episodes
python3 transcribe.py --stats         # count mentions in local transcripts, offline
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

ENDINGS = r"(?:а|у|е|ом|ы|ов|ах|ам|ами)?"
LANGUAGES = {
    "Java": r"java|джав(?:а|о|е|у|ой|ы|ом|ам|ов|ах|ами)?",
    "Kotlin": r"(?:kotlin|котлин)" + ENDINGS,
    "JavaScript": r"(?:javascript|джаваскрипт)" + ENDINGS,
    "Rust": r"(?:rust|раст)(?:а|у|е|ом)?",
    "Python": r"(?:python|питон|пайтон)" + ENDINGS,
}


def print_stats():
    """Count complete names in speech, excluding headings, links and speaker labels."""
    patterns = {name: re.compile(rf"\b(?:{forms})\b", re.I) for name, forms in LANGUAGES.items()}
    totals = dict.fromkeys(patterns, 0)
    latin = dict.fromkeys(patterns, 0)
    coverage = dict.fromkeys(patterns, 0)
    durations = {}
    for path in sorted(OUT.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        number = int(path.name.split()[0])
        if number in durations:
            raise ValueError(f"Duplicate episode #{number}")
        duration = re.search(r"^\[JavaSwag\].* · (\d+):(\d\d):(\d\d)$", text, re.M)
        if not duration:
            raise ValueError(f"Missing duration in {path.name}")
        hours, minutes, seconds = map(int, duration.groups())
        speech = "\n".join(re.findall(r"^\*\*\d\d:\d\d:\d\d · [A-Z]+\*\* (.+)$", text, re.M))
        if not speech:
            raise ValueError(f"Missing speech in {path.name}")
        durations[number] = hours * 3600 + minutes * 60 + seconds
        for name, pattern in patterns.items():
            hits = pattern.findall(speech)
            totals[name] += len(hits)
            latin[name] += sum(word.isascii() for word in hits)
            coverage[name] += bool(hits)
    if not durations:
        raise ValueError(f"No transcripts in {OUT}")
    total = sum(durations.values())
    print(f"Выпусков — {len(durations)}, длительность — {timestamp(total * 1000)}, "
          f"в среднем — {timestamp(round(total / len(durations)) * 1000)}.")
    print("\n| Язык | Всего упоминаний | Из них латиницей | В скольких выпусках |")
    print("| --- | ---: | ---: | ---: |")
    for name in sorted(totals, key=totals.get, reverse=True):
        print(f"| {name} | {totals[name]} | {latin[name]} | {coverage[name]} |")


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("numbers", nargs="*", type=int, help="Episode numbers (default: all missing)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="Allow paid transcription, resume previous jobs")
    mode.add_argument("--stats", action="store_true", help="Print statistics for all local transcripts offline")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stats:
        if args.numbers:
            parser.error("--stats counts all local transcripts and takes no episode numbers")
        print_stats()
        return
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
