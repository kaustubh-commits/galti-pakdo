"""Image handling (the red box on the student's own notebook), voice, and a tiny misconception memory."""
from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

MAX_SIDE = 1600
MEMORY_FILE = Path(__file__).resolve().parent.parent / "data" / "memory.json"


# ---------------------------------------------------------------- image
def load_photo(raw: bytes) -> tuple[Image.Image, bytes]:
    """Fix phone rotation, shrink, and return (PIL image, JPEG bytes sent to the model)."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return img, buf.getvalue()


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def draw_boxes(img: Image.Image, lines: list[dict], error_line: int | None = None,
               label: str = "Check this line") -> Image.Image:
    """Grey boxes on every line; a thick red box + label on the first wrong line."""
    out = img.copy()
    d = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    for ln in lines:
        box = ln.get("box_2d")
        if not box or len(box) != 4:
            continue
        y0, x0, y1, x1 = box
        rect = [x0 / 1000 * w - 6, y0 / 1000 * h - 6, x1 / 1000 * w + 6, y1 / 1000 * h + 6]
        if ln.get("line_no") == error_line:
            d.rectangle(rect, outline=(220, 30, 30, 255), width=max(4, w // 250), fill=(255, 0, 0, 30))
            f = _font(max(18, w // 40))
            tag = f" {label} "
            # Put the label BESIDE the box, never above it: above, it covers the previous
            # line, which is exactly the line the student needs to compare with.
            tw = d.textlength(tag, font=f)
            if rect[2] + 10 + tw <= w:
                tx, ty = rect[2] + 10, (rect[1] + rect[3] - f.size) / 2
            else:
                tx, ty = rect[0], min(h - f.size - 8, rect[3] + 6)          # no room: below
            d.rectangle(d.textbbox((tx, ty), tag, font=f), fill=(220, 30, 30, 235))
            d.text((tx, ty), tag, font=f, fill="white")
        elif error_line is None:
            d.rectangle(rect, outline=(90, 90, 90, 160), width=2)
            d.text((rect[0], rect[1] - 2), str(ln.get("line_no")), fill=(90, 90, 90, 255))
    return out


# ---------------------------------------------------------------- voice
def speak(text: str, lang: str) -> bytes | None:
    """Text-to-speech with gTTS (free, no key). Indian-English voice for English/Hinglish."""
    try:
        from gtts import gTTS

        clean = text.replace("*", "").replace("✅", "").replace("🚀", "")
        tts = gTTS(clean, lang="hi") if lang == "हिंदी" else gTTS(clean, lang="en", tld="co.in")
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:  # voice is optional (gTTS needs the network): never break the lesson
        return None


# ---------------------------------------------------------------- memory
def load_memory(student: str) -> list[dict]:
    if not MEMORY_FILE.exists():
        return []
    return json.loads(MEMORY_FILE.read_text()).get(student.strip().lower(), [])


def remember(student: str, misconception: str, solved: bool, hints_used: int, *, note: str = "",
             question: str = "", line: int | None = None, self_located: bool | None = None,
             bonus: str | None = None, wrong_line: str = "", fixed_line: str = "", final_answer: str = "",
             rule: str = "") -> None:
    """One finished session in the student's copy (shown on the 'Meri Copy' page): the original
    wrong line, the student's own corrected line, their final answer and the chapter's rule."""
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else {}
    data.setdefault(student.strip().lower(), []).append(
        {"date": str(date.today()), "question": question, "misconception": misconception, "line": line,
         "self_located": self_located, "fixed_by_self": solved, "hints_used": hints_used, "note": note, "bonus": bonus,
         "wrong_line": wrong_line, "fixed_line": fixed_line, "final_answer": final_answer, "rule": rule})
    MEMORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
