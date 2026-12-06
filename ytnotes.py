#!/usr/bin/env python3
"""
yt2notes.py - Turn a YouTube video or playlist into study notes using a LOCAL Ollama model.

Per video it produces (in out/<video title>/):
  notes.md     - Markdown notes with timestamp links, Mermaid mind map + flowcharts
  viewer.html  - Interactive page: YouTube player + notes + diagrams. Click a
                 timestamp and the video jumps to that moment.
  data.json    - Raw structured output (re-usable)
For playlists an index.md linking all videos is also created.

Setup:
  pip install yt-dlp youtube-transcript-api requests
  # optional, only for videos with no captions:
  pip install faster-whisper
  ollama pull llama3.1:8b        # or qwen2.5:7b, mistral, gemma2 ...

Usage:
  python yt2notes.py "https://www.youtube.com/watch?v=VIDEO_ID"
  python yt2notes.py "https://www.youtube.com/playlist?list=PLAYLIST_ID" --model qwen2.5:7b
  python yt2notes.py URL --serve        # opens viewer via http://localhost:8000 (needed for the embedded player)
"""
import argparse
import html
import json
import os
import re
import sys
import tempfile
import time

import requests

import platform
import shutil
import subprocess
import sys
import time
import urllib.request


def is_ollama_installed() -> bool:
    return shutil.which("ollama") is not None


def install_ollama():
    system = platform.system()
    print(f"Detected OS: {system}. Installing Ollama...")

    if system == "Linux":
        subprocess.run(
            "curl -fsSL https://ollama.com | sh", shell=True, check=True
        )
    elif system == "Darwin":  # macOS
        if shutil.which("brew"):
            subprocess.run(["brew", "install", "ollama"], check=True)
        else:
            print("Homebrew not found. Downloading macOS installer...")
            installer_path = "Ollama-darwin.zip"
            urllib.request.urlretrieve(
                "https://ollama.com", installer_path
            )
            subprocess.run(["unzip", "-q", installer_path, "-d", "/Applications"], check=True)
    elif system == "Windows":
        if shutil.which("winget"):
            subprocess.run(
                ["winget", "install", "-e", "--id", "Ollama.Ollama"], check=True
            )
        else:
            print("Winget not found. Downloading Windows installer...")
            installer_path = "OllamaSetup.exe"
            urllib.request.urlretrieve(
                "https://ollama.com", installer_path
            )
            subprocess.run([installer_path, "/S"], check=True)
    else:
        raise RuntimeError(f"Unsupported operating system: {system}")


def pull_model(model: str = "llama3.1:8b"):
    # Start Ollama background server if not already running
    server_process = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(3)  # Give the server a moment to initialize

    try:
        print(f"Pulling {model} (this may take a few minutes)...")
        subprocess.run(["ollama", "pull", model], check=True)
        print(f"Successfully pulled {model}!")
    finally:
        # Leave server running or terminate depending on preference;
        # terminating here keeps it clean if it wasn't running before.
        server_process.terminate()




OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


# --------------------------------------------------------------------------- helpers
def fmt_time(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def slug(text, n=70):
    return re.sub(r"[^\w\-]+", "_", text).strip("_")[:n] or "video"


def mm(text, n=60):
    """Sanitise text for Mermaid labels (quotes/brackets break the syntax)."""
    text = re.sub(r"[^\w\s\-/.,&+%]", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()[:n] or "-"


def yt_link(vid, t):
    return f"https://www.youtube.com/watch?v={vid}&t={int(t)}s"


# --------------------------------------------------------------------------- YouTube
def list_videos(url):
    from yt_dlp import YoutubeDL

    opts = {"quiet": True, "extract_flat": "in_playlist", "skip_download": True}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") == "playlist":
        vids = [
            {"id": e["id"], "title": e.get("title") or e["id"]}
            for e in info["entries"] if e and e.get("id")
        ]
        return info.get("title", "playlist"), vids
    return None, [{"id": info["id"], "title": info.get("title", info["id"])}]


def transcript_from_captions(video_id, langs):
    from youtube_transcript_api import YouTubeTranscriptApi

    try:  # v1.x API
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=langs)
        return [{"text": s.text, "start": s.start} for s in fetched]
    except AttributeError:  # older versions
        raw = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
        return [{"text": r["text"], "start": r["start"]} for r in raw]


def transcript_from_whisper(video_id, whisper_model):
    from faster_whisper import WhisperModel
    from yt_dlp import YoutubeDL

    with tempfile.TemporaryDirectory() as tmp:
        opts = {
            "quiet": True,
            "format": "bestaudio/best",
            "outtmpl": os.path.join(tmp, "a.%(ext)s"),
        }
        with YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
        path = os.path.join(tmp, os.listdir(tmp)[0])
        model = WhisperModel(whisper_model, compute_type="int8")
        segments, _ = model.transcribe(path)
        return [{"text": s.text.strip(), "start": s.start} for s in segments]


def get_transcript(video_id, langs, whisper_model):
    try:
        return transcript_from_captions(video_id, langs)
    except Exception as e:
        print(f"   no captions ({type(e).__name__}); trying local Whisper...")
        try:
            return transcript_from_whisper(video_id, whisper_model)
        except ImportError:
            sys.exit("No captions and faster-whisper not installed: pip install faster-whisper")


def chunk_transcript(snips, chunk_seconds, max_chars=5000):
    chunks, cur, start, size = [], [], None, 0
    for s in snips:
        if start is None:
            start = s["start"]
        cur.append(s["text"].replace("\n", " "))
        size += len(cur[-1])
        if s["start"] - start >= chunk_seconds or size >= max_chars:
            chunks.append({"start": start, "text": " ".join(cur)})
            cur, start, size = [], None, 0
    if cur:
        chunks.append({"start": start, "text": " ".join(cur)})
    return chunks


# --------------------------------------------------------------------------- Ollama
def ask_json(model, system, prompt, retries=3):
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    for attempt in range(retries):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
            r.raise_for_status()
            return json.loads(r.json()["message"]["content"])
        except requests.ConnectionError:
            sys.exit(f"Cannot reach Ollama at {OLLAMA_URL}. Start it with: ollama serve")
        except Exception as e:
            print(f"   retry {attempt + 1} ({type(e).__name__})")
            time.sleep(2)
    return {}


CHUNK_SYSTEM = "You are a meticulous study-note assistant. Reply ONLY with valid JSON."

CHUNK_PROMPT = """Video: "{title}"
Transcript section (starts at {ts}):
\"\"\"{text}\"\"\"

Return JSON with exactly these keys:
{{
  "heading": "short section title (max 8 words)",
  "summary": "2-3 sentence explanation in simple language",
  "key_points": ["3-6 concise bullet points"],
  "concepts": [{{"term": "...", "explanation": "one simple sentence"}}],
  "flow": ["3-7 short steps (max 7 words each) showing the process/logic/ideas in order"],
  "mindmap_leaves": ["3-5 short keywords (1-3 words each)"],
  "attention": [{{"topic": "...", "why": "why this is hard, easy to get wrong, a warning, or worth revisiting"}}]
}}
Only include "attention" items if something is genuinely tricky, important or commonly misunderstood; otherwise use []."""

FINAL_SYSTEM = "You are a study coach. Reply ONLY with valid JSON."

FINAL_PROMPT = """Video: "{title}"
Section summaries:
{summaries}

Return JSON:
{{
  "tldr": "3-4 sentence overview",
  "prerequisites": ["things a learner should know first"],
  "top_takeaways": ["5-8 most important takeaways"],
  "needs_attention": [{{"topic": "...", "why": "..."}}],
  "review_questions": ["5 questions to test understanding"]
}}"""


def analyse_video(model, title, chunks):
    sections = []
    for i, c in enumerate(chunks, 1):
        print(f"   section {i}/{len(chunks)} @ {fmt_time(c['start'])}")
        d = ask_json(model, CHUNK_SYSTEM,
                     CHUNK_PROMPT.format(title=title, ts=fmt_time(c["start"]), text=c["text"]))
        d.setdefault("heading", f"Section {i}")
        for k in ("key_points", "concepts", "flow", "mindmap_leaves", "attention"):
            d.setdefault(k, [])
        d.setdefault("summary", "")
        d["start"] = c["start"]
        sections.append(d)

    summaries = "\n".join(f"- [{fmt_time(s['start'])}] {s['heading']}: {s['summary']}" for s in sections)
    final = ask_json(model, FINAL_SYSTEM, FINAL_PROMPT.format(title=title, summaries=summaries[:12000]))
    for k in ("prerequisites", "top_takeaways", "needs_attention", "review_questions"):
        final.setdefault(k, [])
    final.setdefault("tldr", "")
    return {"title": title, "sections": sections, "overview": final}


# --------------------------------------------------------------------------- diagrams
def build_mindmap(data):
    lines = ["mindmap", f"  root(({mm(data['title'], 40)}))"]
    for s in data["sections"]:
        lines.append(f"    {mm(s['heading'], 40)}")
        for leaf in s["mindmap_leaves"][:5]:
            lines.append(f"      {mm(leaf, 30)}")
    att = data["overview"]["needs_attention"]
    if att:
        lines.append("    Needs attention")
        for a in att[:6]:
            lines.append(f"      {mm(a.get('topic', ''), 30)}")
    return "\n".join(lines)


def build_flow(section):
    steps = [mm(s, 45) for s in section["flow"][:7]]
    if len(steps) < 2:
        return ""
    lines = ["flowchart TD"]
    for i, s in enumerate(steps):
        lines.append(f'  N{i}["{s}"]')
        if i:
            lines.append(f"  N{i - 1} --> N{i}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- output
def to_markdown(vid, data):
    o = data["overview"]
    md = [f"# {data['title']}", f"[Watch on YouTube](https://www.youtube.com/watch?v={vid})", "",
          "## TL;DR", o["tldr"], ""]
    if o["prerequisites"]:
        md += ["## Prerequisites"] + [f"- {p}" for p in o["prerequisites"]] + [""]
    md += ["## Mind map", "```mermaid", build_mindmap(data), "```", ""]
    md += ["## Key takeaways"] + [f"- {t}" for t in o["top_takeaways"]] + [""]
    if o["needs_attention"]:
        md += ["## Needs attention"] + [f"- **{a.get('topic')}** - {a.get('why')}" for a in o["needs_attention"]] + [""]
    md += ["## Detailed notes", ""]
    for s in data["sections"]:
        md += [f"### [{fmt_time(s['start'])}]({yt_link(vid, s['start'])}) {s['heading']}", s["summary"], ""]
        md += [f"- {p}" for p in s["key_points"]]
        flow = build_flow(s)
        if flow:
            md += ["", "```mermaid", flow, "```"]
        if s["concepts"]:
            md += ["", "**Concepts**"] + [f"- *{c.get('term')}*: {c.get('explanation')}" for c in s["concepts"]]
        if s["attention"]:
            md += ["", "**Pay attention**"] + [f"- {a.get('topic')} - {a.get('why')}" for a in s["attention"]]
        md.append("")
    md += ["## Review questions"] + [f"{i}. {q}" for i, q in enumerate(o["review_questions"], 1)]
    return "\n".join(md)


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fff;--fg:#1c1c1e;--card:#f4f5f7;--accent:#c0392b;--warn:#fff4e5;--border:#d9dce1}
@media(prefers-color-scheme:dark){:root{--bg:#16171a;--fg:#e8e8ea;--card:#222428;--warn:#3a2d1a;--border:#383b42}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}
.wrap{display:grid;grid-template-columns:minmax(320px,42%) 1fr;gap:20px;padding:16px;max-width:1500px;margin:auto}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
.left{position:sticky;top:12px;align-self:start}
.player{aspect-ratio:16/9;width:100%;border-radius:10px;overflow:hidden;background:#000}
.player iframe{width:100%;height:100%}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 16px;margin:12px 0}
.warn{background:var(--warn)}
.ts{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:2px 9px;cursor:pointer;font-weight:600;margin-right:8px}
h1{font-size:1.4rem;margin:.2em 0}h2{margin-top:1.4em}h3{margin:.2em 0}
.mermaid{background:#fff;border-radius:8px;padding:8px;overflow-x:auto;text-align:center}
.note{display:none;font-size:.9rem;opacity:.8}
</style></head><body><div class="wrap">
<div class="left"><h1>__TITLE__</h1><div class="player"><div id="player"></div></div>
<div class="card"><b>Mind map</b><pre class="mermaid">__MINDMAP__</pre></div>
<div class="card note" id="file-note">If the video shows an error, serve this folder over http: <code>python -m http.server</code></div></div>
<div class="right">__BODY__</div></div>
<script>
if(location.protocol==='file:')document.getElementById('file-note').style.display='block';
var player;
function onYouTubeIframeAPIReady(){player=new YT.Player('player',{videoId:'__VID__',width:'100%',height:'100%'});}
function seek(t){if(player&&player.seekTo){player.seekTo(t,true);player.playVideo();window.scrollTo({top:0,behavior:'smooth'});}}
</script>
<script src="https://www.youtube.com/iframe_api"></script>
<script type="module">
import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
mermaid.initialize({startOnLoad:true,theme:'default'});
</script></body></html>"""


def to_html(vid, data):
    e = html.escape
    o = data["overview"]
    b = [f'<div class="card"><b>TL;DR</b><p>{e(o["tldr"])}</p></div>']
    if o["prerequisites"]:
        b.append("<div class='card'><b>Prerequisites</b><ul>" +
                 "".join(f"<li>{e(str(p))}</li>" for p in o["prerequisites"]) + "</ul></div>")
    b.append("<h2>Key takeaways</h2><ul>" + "".join(f"<li>{e(str(t))}</li>" for t in o["top_takeaways"]) + "</ul>")
    if o["needs_attention"]:
        b.append("<div class='card warn'><b>Needs attention</b><ul>" + "".join(
            f"<li><b>{e(str(a.get('topic')))}</b> - {e(str(a.get('why')))}</li>" for a in o["needs_attention"]) + "</ul></div>")
    b.append("<h2>Detailed notes</h2>")
    for s in data["sections"]:
        t = int(s["start"])
        b.append(f'<div class="card"><h3><button class="ts" onclick="seek({t})">&#9654; {fmt_time(t)}</button>{e(s["heading"])}</h3>')
        b.append(f"<p>{e(s['summary'])}</p><ul>" + "".join(f"<li>{e(str(p))}</li>" for p in s["key_points"]) + "</ul>")
        flow = build_flow(s)
        if flow:
            b.append(f'<pre class="mermaid">{html.escape(flow)}</pre>')
        if s["concepts"]:
            b.append("<b>Concepts</b><ul>" + "".join(
                f"<li><i>{e(str(c.get('term')))}</i>: {e(str(c.get('explanation')))}</li>" for c in s["concepts"]) + "</ul>")
        if s["attention"]:
            b.append("<div class='card warn'><b>Pay attention</b><ul>" + "".join(
                f"<li>{e(str(a.get('topic')))} - {e(str(a.get('why')))}</li>" for a in s["attention"]) + "</ul></div>")
        b.append("</div>")
    b.append("<h2>Review questions</h2><ol>" + "".join(f"<li>{e(str(q))}</li>" for q in o["review_questions"]) + "</ol>")
    return (HTML_TEMPLATE.replace("__TITLE__", e(data["title"]))
            .replace("__VID__", vid)
            .replace("__MINDMAP__", html.escape(build_mindmap(data)))
            .replace("__BODY__", "\n".join(b)))


# --------------------------------------------------------------------------- main
def process(vid, title, args, out_root):
    folder = os.path.join(out_root, slug(title))
    if os.path.exists(os.path.join(folder, "data.json")) and not args.force:
        print(f" - skipping (already done): {title}")
        return folder
    os.makedirs(folder, exist_ok=True)
    print(f" - {title}")
    snips = get_transcript(vid, args.lang.split(","), args.whisper_model)
    chunks = chunk_transcript(snips, args.chunk_minutes * 60)
    data = analyse_video(args.model, title, chunks)
    data["video_id"] = vid
    with open(os.path.join(folder, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    with open(os.path.join(folder, "notes.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(vid, data))
    with open(os.path.join(folder, "viewer.html"), "w", encoding="utf-8") as f:
        f.write(to_html(vid, data))
    return folder


def main():
    ap = argparse.ArgumentParser(description="YouTube video/playlist -> notes, diagrams, mind map (local Ollama)")
    ap.add_argument("url")
    ap.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    ap.add_argument("--out", default="notes_out")
    ap.add_argument("--lang", default="en,hi", help="Caption language preference, comma separated")
    ap.add_argument("--chunk-minutes", type=int, default=5, help="Approx. minutes per note section")
    ap.add_argument("--whisper-model", default="small", help="Used only when a video has no captions")
    ap.add_argument("--limit", type=int, default=0, help="Only process the first N playlist videos")
    ap.add_argument("--force", action="store_true", help="Re-process videos already done")
    ap.add_argument("--serve", action="store_true", help="Serve output on http://localhost:8000 afterwards")
    args = ap.parse_args()

    playlist_title, vids = list_videos(args.url)
    if args.limit:
        vids = vids[: args.limit]
    out_root = os.path.join(args.out, slug(playlist_title)) if playlist_title else args.out
    os.makedirs(out_root, exist_ok=True)
    print(f"Processing {len(vids)} video(s) with {args.model}")

    done = []
    for v in vids:
        try:
            folder = process(v["id"], v["title"], args, out_root)
            done.append((v["title"], os.path.basename(folder)))
        except Exception as e:
            print(f"   FAILED: {v['title']} -> {type(e).__name__}: {e}")

    if playlist_title:
        with open(os.path.join(out_root, "index.md"), "w", encoding="utf-8") as f:
            f.write(f"# {playlist_title}\n\n")
            for i, (t, d) in enumerate(done, 1):
                f.write(f"{i}. [{t}]({d}/notes.md) - [interactive viewer]({d}/viewer.html)\n")

    print(f"\nDone. Output: {os.path.abspath(out_root)}")
    if args.serve:
        import functools
        import http.server
        import socketserver

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=out_root)
        with socketserver.TCPServer(("", 8000), handler) as srv:
            print("Open http://localhost:8000  (Ctrl+C to stop)")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass

if __name__ == "__main__":
    try:
        if not is_ollama_installed():
            install_ollama()
        else:
            print("Ollama is already installed.")

        pull_model("llama3.1:8b")
        main()

    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}", file=sys.stderr)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
