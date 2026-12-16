import os
import re
import json
import asyncio
import hashlib
import sqlite3
import tempfile
import subprocess
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import edge_tts
from google import genai
from google.genai import types

import sys

FFMPEG_EXE = "ffmpeg"
FFPROBE_EXE = "ffprobe"
FFMPEG_SETUP_ERROR = None
try:
    from static_ffmpeg import run as static_ffmpeg_run

    FFMPEG_EXE, FFPROBE_EXE = static_ffmpeg_run.get_or_fetch_platform_executables_else_raise()
    os.environ["PATH"] = os.path.dirname(FFMPEG_EXE) + os.pathsep + os.environ.get("PATH", "")
except Exception as setup_err:
    FFMPEG_SETUP_ERROR = f"static-ffmpeg setup failed: {type(setup_err).__name__}: {setup_err}"
    print(FFMPEG_SETUP_ERROR, file=sys.stderr)

if not os.path.exists(FFMPEG_EXE) or not os.path.exists(FFPROBE_EXE):
    try:
        import imageio_ffmpeg

        FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
        FFPROBE_EXE = "ffprobe"
        os.environ["PATH"] = os.path.dirname(FFMPEG_EXE) + os.pathsep + os.environ.get("PATH", "")
        print(f"Using imageio-ffmpeg fallback: {FFMPEG_EXE}", file=sys.stderr)
    except Exception as imgio_err:
        print(f"imageio-ffmpeg fallback failed: {type(imgio_err).__name__}: {imgio_err}", file=sys.stderr)

# ==============================================================================
# AYURMED-SINGULARITY v5.0 — Hugging Face Spaces (Streamlit Edition)
# Features:
#   - BYOK (Each friend can enter their own free Gemini API Key) + Secret fallback
#   - Gemini 2.5 Pro (Top Reasoning) & Gemini 2.5 Flash toggle
#   - Local SQLite FTS5 Vector DB (ayurmed_vectordb.sqlite — 84 docs / 11,723 chunks)
#   - 4-Language Support: Hinglish, Hindi, English, Sanskrit
#   - Portrait Diagram / Flowchart Generator (9:16 Dark-Void 6-Pillar style)
#   - 6-Pillar Custom MP4 Explainer Video Pipeline (Image Gen + Edge-TTS + FFmpeg)
#   - Built-in Global Media Cache (zero duplicate generation cost across friends)
# ==============================================================================

st.set_page_config(
    page_title="AYURMED AI Tutor — BAMS 1st Prof (NCISM)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "ayurmed_vectordb.sqlite"
CACHE_DIR = BASE_DIR / "media_cache"
CACHE_DIR.mkdir(exist_ok=True)

SYSTEM_PROMPT = """You are AYURMED-SINGULARITY v5.0, an expert autonomous AI Tutor for BAMS 1st Prof (NCISM Syllabus — MPMSU & all Indian Ayurveda universities).
CORE RULES:
1. Ground every answer in the retrieved Vector DB textbook/NCISM syllabus/PYQ excerpts provided below.
2. Match the student's selected language seamlessly (Hinglish, Hindi, English, or Sanskrit), while keeping exact NCISM English medical terms & Sanskrit shlokas/terminology accurate.
3. Always highlight high-yield exam lines in **bold** (including PYQ references, exam years, marks like 10M/5M/2M, and viva keywords).
4. Anti-False-Equivalence Guardrail: Treat Ayurveda concepts (like Pranavaha Srotas, Dosha, Agni) as functional parallels to modern physiology — NEVER claim naive 1:1 anatomical identity.
5. Maintain 100% BD Chaurasia / NCISM / OpenStax / Samhita accuracy (e.g., Skull = 8 Cranial + 14 Facial + 1 Hyoid + 6 Ear Ossicles = 29 bones).
6. End every teaching explanation with 1 short **Micro-Recall Viva Question** to lock retention.
"""

# ------------------------------------------------------------------------------
# Vector DB (SQLite FTS5) Search + Student Ledger
# ------------------------------------------------------------------------------
def search_vectordb(query: str, top_k: int = 6):
    if not DB_PATH.exists():
        return []
    tokens = re.findall(r"[a-zA-Z0-9\u0900-\u097F]{2,}", query)
    if not tokens:
        return []
    # Build safe FTS5 OR query
    fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
    try:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.cursor()
        cur.execute(
            """
            SELECT filename, page_num, substr(chunk_text, 1, 700)
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, top_k),
        )
        rows = cur.fetchall()
        conn.close()
        return rows
    except Exception:
        return []


def get_db_stats():
    if not DB_PATH.exists():
        return 0, 0
    try:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM documents")
        docs = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM chunks_meta")
        chunks = cur.fetchone()[0]
        conn.close()
        return docs, chunks
    except Exception:
        return 0, 0


# ------------------------------------------------------------------------------
# Media Helpers: Portrait Image Gen + Edge-TTS + 6-Pillar FFmpeg MP4 Renderer
# ------------------------------------------------------------------------------
def load_font(size: int, bold: bool = True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


IMAGE_MODEL_CANDIDATES = [
    ("gemini-3.8-flash-image", "content"),
    ("gemini-2.5-flash-image", "content"),
    ("imagen-4.0-generate-001", "imagen"),
    ("imagen-3.0-generate-002", "imagen"),
    ("gemini-2.0-flash-exp-image-generation", "content"),
]


def generate_portrait_image(client: genai.Client, prompt: str, out_path: Path) -> bool:
    for model_name, kind in IMAGE_MODEL_CANDIDATES:
        try:
            if kind == "imagen":
                resp = client.models.generate_images(
                    model=model_name,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        aspect_ratio="9:16",
                        output_mime_type="image/png",
                    ),
                )
                if resp.generated_images:
                    img_bytes = resp.generated_images[0].image.image_bytes
                    out_path.write_bytes(img_bytes)
                    return True
            else:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                )
                for part in resp.candidates[0].content.parts:
                    if part.inline_data and part.inline_data.data:
                        out_path.write_bytes(part.inline_data.data)
                        return True
        except Exception:
            continue
    return False


def make_fallback_dark_plate(title: str, bullets: list[str], out_path: Path):
    """Clean 6-Pillar dark-void fallback plate if image API quota is reached."""
    W, H = 720, 1280
    img = Image.new("RGB", (W, H), (11, 16, 24))
    d = ImageDraw.Draw(img)
    f_t = load_font(30, True)
    f_b = load_font(22, False)
    d.rectangle([28, 80, W - 28, 185], fill=(16, 26, 40), outline=(255, 255, 255), width=2)
    d.text((48, 114), title[:34], font=f_t, fill=(52, 211, 153))
    y = 250
    for idx, b in enumerate(bullets[:6], 1):
        d.rounded_rectangle([34, y, W - 34, y + 125], radius=14, fill=(18, 29, 44), outline=(16, 185, 129), width=2)
        d.text((54, y + 22), f"{idx}. {b[:46]}", font=f_b, fill=(255, 255, 255))
        if len(b) > 46:
            d.text((78, y + 58), b[46:94], font=f_b, fill=(203, 213, 225))
        y += 150
    img.save(out_path)


def plan_diagram_outline(client: genai.Client, model: str, topic: str, rag_ctx: str) -> dict:
    plan_prompt = f"""Create a compact NCISM BAMS 1st Prof exam flowchart outline for '{topic}'.
Textbook Context:
{rag_ctx}

Return STRICT JSON only:
{{
  "title": "SHORT TITLE (max 26 chars)",
  "sections": [
    {{"heading": "SECTION HEADING (max 30 chars)", "points": ["point (max 60 chars)", "point", "point"]}},
    {{"heading": "SECTION HEADING", "points": ["point", "point"]}}
  ]
}}
Rules: 2-4 sections, 2-4 points per section, high-yield exam content only, no markdown."""
    resp = client.models.generate_content(
        model=model,
        contents=plan_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def draw_diagram_plate(title: str, sections: list, out_path: Path):
    W, H = 720, 1280
    img = Image.new("RGB", (W, H), (11, 16, 24))
    d = ImageDraw.Draw(img)
    f_title = load_font(34, True)
    f_head = load_font(23, True)
    f_pt = load_font(19, False)
    f_tag = load_font(14, True)

    d.rectangle([22, 60, W - 22, 150], fill=(16, 26, 40), outline=(255, 255, 255), width=2)
    tw = d.textlength(title[:26], font=f_title)
    d.text(((W - tw) / 2, 84), title[:26], font=f_title, fill=(52, 211, 153))

    sections = [s for s in sections if isinstance(s, dict) and s.get("heading")][:4] or [{"heading": title, "points": ["High-yield NCISM summary"]}]
    n = len(sections)
    sec_h = min(250, (H - 300) // n)
    y = 190
    for idx, sec in enumerate(sections):
        head = str(sec.get("heading", ""))[:30]
        d.rounded_rectangle([30, y, W - 30, y + sec_h - 24], radius=14, fill=(18, 29, 44), outline=(16, 185, 129), width=2)
        chip_w = max(140, int(d.textlength(head, font=f_head)) + 32)
        d.rounded_rectangle([48, y + 16, 48 + chip_w, y + 60], radius=10, fill=(16, 185, 129))
        d.text((64, y + 24), head, font=f_head, fill=(11, 16, 24))
        py = y + 76
        for pt in [str(p) for p in sec.get("points", [])][:4]:
            d.ellipse([60, py + 9, 68, py + 17], fill=(52, 211, 153))
            d.text((82, py), pt[:52], font=f_pt, fill=(255, 255, 255))
            if len(pt) > 52:
                d.text((82, py + 26), pt[52:104], font=f_pt, fill=(203, 213, 225))
            py += 48
        y += sec_h
        if idx < n - 1:
            d.polygon([(W // 2 - 9, y + 2), (W // 2 + 9, y + 2), (W // 2, y + 18)], fill=(16, 185, 129))

    d.rounded_rectangle([20, H - 88, W - 20, H - 44], radius=10, outline=(52, 211, 153), width=2)
    tag = "AYURMED NCISM EXAM FLOWCHART"
    tw2 = d.textlength(tag, font=f_tag)
    d.text(((W - tw2) / 2, H - 76), tag, font=f_tag, fill=(167, 243, 208))
    img.save(out_path)


def make_quality_diagram(client: genai.Client, model: str, topic: str, out_path: Path) -> bool:
    try:
        rag_hits = search_vectordb(topic, top_k=5)
        rag_ctx = "\n".join(f"[{fn} p.{pg}]: {txt}" for fn, pg, txt in rag_hits) or "(no local hits)"
        outline = plan_diagram_outline(client, model, topic, rag_ctx)
        title = str(outline.get("title") or topic)
        sections = outline.get("sections", [])
        if not sections:
            return False
        draw_diagram_plate(title, sections, out_path)
        return True
    except Exception:
        return False


async def synth_edge_tts(text: str, voice: str, out_mp3: Path):
    comm = edge_tts.Communicate(text=text, voice=voice, rate="-4%")
    await comm.save(str(out_mp3))


def render_6pillar_mp4(plates: list[Path], scene_titles: list[str], callouts: list[str], audio_path: Path, out_mp4: Path):
    try:
        probe = subprocess.check_output([
            FFPROBE_EXE, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)
        ]).decode().strip()
        duration = float(probe)
    except Exception:
        try:
            from mutagen.mp3 import MP3

            duration = MP3(str(audio_path)).info.length
        except Exception:
            duration = 90.0
    fps = 24
    W, H = 720, 1280
    total_frames = max(1, int(round(duration * fps)))

    f_title = load_font(26, True)
    f_pill = load_font(20, True)
    f_tag = load_font(14, True)

    loaded = []
    for p in plates:
        im = Image.open(p).convert("RGB")
        scale = max((W * 1.08) / im.width, (H * 1.06) / im.height)
        loaded.append(im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS))

    n_scenes = len(loaded)
    cmd = [
        FFMPEG_EXE, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(total_frames):
            gt = f / max(1, total_frames - 1)
            idx = min(n_scenes - 1, int(gt * n_scenes))
            lt = (gt * n_scenes) - idx
            ease = lt * lt * (3 - 2 * lt)
            im = loaded[idx]
            z = 1.00 + 0.07 * ease
            cw = int(im.width / z)
            ch = int(cw * (H / W))
            if ch > im.height:
                ch = im.height
                cw = int(ch * (W / H))
            x0 = max(0, (im.width - cw) // 2)
            y0 = int(max(0, im.height - ch) * (0.10 + 0.78 * ease))
            frame = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR)

            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            d.rounded_rectangle([18, 18, 290, 48], radius=8, fill=(11, 16, 24, 200), outline=(16, 185, 129, 220), width=1)
            d.text((30, 25), "AYURMED 6-PILLAR EXPLAINER", font=f_tag, fill=(167, 243, 208, 255))

            if lt < 0.25:
                d.rectangle([22, 62, W - 22, 134], fill=(11, 16, 24, 215), outline=(255, 255, 255, 255), width=2)
                t_str = scene_titles[idx][:36]
                tw = d.textlength(t_str, font=f_title)
                d.text(((W - tw) / 2, 82), t_str, font=f_title, fill=(255, 255, 255, 255))

            c_str = callouts[idx][:52]
            d.rounded_rectangle([20, H - 98, W - 20, H - 34], radius=12, fill=(11, 16, 24, 225), outline=(52, 211, 153, 235), width=2)
            cw_t = d.textlength(c_str, font=f_pill)
            d.text(((W - cw_t) / 2, H - 76), c_str, font=f_pill, fill=(255, 255, 255, 255))

            d.rectangle([0, H - 8, W, H], fill=(20, 30, 42, 220))
            d.rectangle([0, H - 8, int(W * gt), H], fill=(16, 185, 129, 255))

            out_frame = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
            try:
                proc.stdin.write(out_frame.tobytes())
            except BrokenPipeError:
                break
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()


# ------------------------------------------------------------------------------
# Sidebar UI (BYOK + Student Profile + Language + Media Tools)
# ------------------------------------------------------------------------------
docs_cnt, chunks_cnt = get_db_stats()

with st.sidebar:
    st.title("🩺 AYURMED AI Tutor")
    st.caption(f"Vector DB: **{docs_cnt} docs | {chunks_cnt:,} chunks** indexed")

    st.subheader("1. Gemini API Key (BYOK)")
    user_api_key = st.text_input(
        "Apni Free Gemini API Key daalo",
        type="password",
        placeholder="AIza... (aistudio.google.com)",
        help="Har dost apni free key daal sakta hai. Khali chhodo to owner default key use hogi.",
    )
    api_key = user_api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()

    if user_api_key.strip() and not user_api_key.strip().startswith("AIza"):
        st.error(
            "❌ Yeh Gemini API key nahi lagti — valid key **AIza** se start hoti hai. "
            "[aistudio.google.com/apikey](https://aistudio.google.com/apikey) pe jaakar nayi 'Create API key' lo."
        )

    model_choice = st.selectbox(
        "Reasoning Model",
        ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        index=0,
        help="gemini-3.8-flash = Latest & Strongest | gemini-3.5-flash-lite = Fastest & Cheapest",
    )

    st.divider()
    st.subheader("2. Student Profile")
    student_name = st.text_input("Your Name", value="Student")
    lang_mode = st.selectbox("Language", ["Hinglish", "Hindi", "English", "Sanskrit"])
    track_mode = st.selectbox("Level", ["Track A: Beginner", "Track B: Intermediate", "Track C: Revision / PYQ"])

    st.divider()
    st.subheader("3. Quick Media Studio")
    media_topic = st.text_input("Topic for Diagram / MP4 Video", placeholder="e.g. Respiratory System, Samanya Vishesha")
    col_a, col_b = st.columns(2)
    gen_img_btn = col_a.button("🖼️ Diagram", width="stretch")
    gen_vid_btn = col_b.button("🎬 2-Min MP4", width="stretch")

if not api_key:
    st.warning("👈 Sidebar mein apni free **Gemini API Key** (`aistudio.google.com`) daalo — turant start ho jayega!")
    st.stop()

client = genai.Client(api_key=api_key)

# ------------------------------------------------------------------------------
# Quick Media Studio Actions (With Global Cache!)
# ------------------------------------------------------------------------------
if gen_img_btn and media_topic.strip():
    topic_key = hashlib.md5(f"img_{media_topic.strip().lower()}".encode()).hexdigest()[:12]
    cached_img = CACHE_DIR / f"{topic_key}.png"
    with st.spinner(f"Generating 9:16 Portrait Flowchart for '{media_topic}'..."):
        if not cached_img.exists():
            img_prompt = (
                f"Clean 3D medical/Ayurvedic educational diagram and exam flowchart on a pure dark void black background (#0B1018), "
                f"vertical 9:16 portrait layout, for topic: '{media_topic}' (NCISM BAMS 1st Prof). "
                f"Selective vibrant emerald green highlighting on key structures, crisp thin white leader lines, "
                f"ultra-sharp legible English labels, zero clutter, studio medical atlas quality."
            )
            ok = generate_portrait_image(client, img_prompt, cached_img)
            if not ok:
                ok = make_quality_diagram(client, model_choice, media_topic, cached_img)
            if not ok:
                make_fallback_dark_plate(media_topic.upper(), [f"Topic: {media_topic}", "NCISM BAMS 1st Prof High-Yield Visual"], cached_img)
        st.image(str(cached_img), caption=f"Portrait Diagram: {media_topic}", width="stretch")
        st.download_button("⬇️ Download Diagram (PNG)", cached_img.read_bytes(), file_name=f"{media_topic.replace(' ', '_')}_diagram.png")

if gen_vid_btn and media_topic.strip():
    topic_key = hashlib.md5(f"vid_{media_topic.strip().lower()}_{lang_mode}".encode()).hexdigest()[:12]
    cached_mp4 = CACHE_DIR / f"{topic_key}.mp4"
    with st.spinner(f"Building 6-Pillar Custom MP4 Explainer for '{media_topic}' ({lang_mode})..."):
        if not cached_mp4.exists():
            try:
                rag_hits = search_vectordb(media_topic, top_k=5)
                rag_ctx = "\n".join(f"[{fn} p.{pg}]: {txt}" for fn, pg, txt in rag_hits)
                plan_prompt = f"""Create a structured JSON plan for a 90-second 3-scene 6-Pillar dark-void medical explainer video on '{media_topic}' for {student_name} in {lang_mode} (NCISM BAMS 1st Prof).
Textbook Context:
{rag_ctx}

Return STRICT JSON only:
{{
  "narration_script": "Plain spoken script (~180 words) in {lang_mode}, calm tutor tone, no markdown or bullet symbols.",
  "scenes": [
    {{"title": "SHORT TITLE 1", "callout": "Key exam takeaway 1", "image_prompt": "Clean 3D medical illustration on pure dark void #0B1018, 9:16 portrait, emerald highlight, white leader lines for ..."}},
    {{"title": "SHORT TITLE 2", "callout": "Key exam takeaway 2", "image_prompt": "..."}},
    {{"title": "SHORT TITLE 3", "callout": "Key exam takeaway 3", "image_prompt": "..."}}
  ]
}}"""
                plan_resp = client.models.generate_content(
                    model=model_choice,
                    contents=plan_prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                plan = json.loads(plan_resp.text)
                script = plan.get("narration_script", f"Namaste {student_name}! Aaj hum {media_topic} ko detail mein samjhenge.")
                scenes = plan.get("scenes", [])[:3]
                while len(scenes) < 3:
                    scenes.append({"title": media_topic.upper(), "callout": "NCISM High-Yield Exam Summary", "image_prompt": f"Medical diagram of {media_topic} on dark #0B1018 background, 9:16 portrait"})

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_p = Path(tmp)
                    voice = "hi-IN-MadhurNeural" if lang_mode in ("Hinglish", "Hindi", "Sanskrit") else "en-IN-PrabhatNeural"
                    audio_file = tmp_p / "vo.mp3"
                    asyncio.run(synth_edge_tts(script, voice, audio_file))

                    plate_paths = []
                    for i, sc in enumerate(scenes):
                        pp = tmp_p / f"plate_{i}.png"
                        ok = generate_portrait_image(client, sc["image_prompt"], pp)
                        if not ok:
                            ok = make_quality_diagram(client, model_choice, f"{media_topic} - {sc['title']}: {sc['callout']}", pp)
                        if not ok:
                            make_fallback_dark_plate(sc["title"], [sc["callout"], media_topic], pp)
                        plate_paths.append(pp)

                    render_6pillar_mp4(
                        plate_paths,
                        [s["title"] for s in scenes],
                        [s["callout"] for s in scenes],
                        audio_file,
                        cached_mp4,
                    )
            except genai.errors.APIError as api_err:
                status = getattr(api_err, "code", None)
                if status == 503:
                    st.error("⚠️ Gemini model busy hai (503 high demand). Thodi der baad '🎬 2-Min MP4' dobara dabao.")
                elif status == 429:
                    st.error("⚠️ Free quota hit ho gaya (429). Thoda ruk ke dobara try karo.")
                else:
                    st.error(f"⚠️ Video plan generate nahi hua (API error {status}). Dobara try karo.")
            except FileNotFoundError as ff_err:
                detail = FFMPEG_SETUP_ERROR or "no bundled binaries found"
                st.error(f"⚠️ Video renderer missing ({detail}): {ff_err}. Dobara try karo.")
            except Exception:
                st.error("⚠️ Video ban nahi paya. Dobara try karo ya dusra topic choose karo.")

        if cached_mp4.exists():
            st.video(str(cached_mp4))
            st.download_button("⬇️ Download MP4 Explainer", cached_mp4.read_bytes(), file_name=f"{media_topic.replace(' ', '_')}_explainer.mp4")

# ------------------------------------------------------------------------------
# Main Chat Interface
# ------------------------------------------------------------------------------
st.title(f"🩺 AYURMED Tutor — Welcome, {student_name}")
st.caption(f"Model: `{model_choice}` • Language: `{lang_mode}` • Track: `{track_mode}`")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Koi bhi BAMS 1st Prof topic, shloka, PYQ, ya doubt pucho..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Vector DB & reasoning..."):
            hits = search_vectordb(prompt, top_k=6)
            rag_block = "\n".join(f"- [{fn} p.{pg}]: {txt}" for fn, pg, txt in hits) or "(No direct local chunk hit; use standard NCISM BAMS 1st Prof textbooks.)"

            history_text = "\n".join(
                f"{m['role'].upper()}: {m['content'][:600]}" for m in st.session_state.messages[-6:-1]
            )
            full_prompt = (
                f"Student: {student_name} | Track: {track_mode} | Preferred Language: {lang_mode}\n"
                f"Retrieved Local Vector DB Excerpts:\n{rag_block}\n\n"
                f"Recent Chat:\n{history_text}\n\n"
                f"Current Student Query: {prompt}"
            )
            try:
                resp = client.models.generate_content(
                    model=model_choice,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
                )
                answer = resp.text
            except genai.errors.APIError as api_err:
                status = getattr(api_err, "code", None)
                if status == 400:
                    answer = (
                        "⚠️ **Gemini API rejected the request (400).** Sabse common reason: "
                        "sidebar wali API key invalid hai. Valid key **AIza** se start hoti hai — "
                        "[aistudio.google.com/apikey](https://aistudio.google.com/apikey) se nayi key lo aur sidebar mein daalo."
                    )
                elif status == 429:
                    answer = (
                        "⚠️ **Free quota hit ho gaya (429).** Thoda ruk ke dobara try karo, "
                        "ya apni dusri free key daalo. Free tier mein rate limits hoti hain."
                    )
                else:
                    answer = f"⚠️ **Gemini API error ({status}).** Thodi der baad retry karo."
            st.markdown(answer)
            if hits:
                with st.expander(f"📚 Grounded Sources ({len(hits)} Vector DB chunks)"):
                    for fn, pg, _ in hits:
                        st.write(f"• `{fn}` (p.{pg})")

    st.session_state.messages.append({"role": "assistant", "content": answer})