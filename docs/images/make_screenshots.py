"""Renders the README screenshots from made-up demo data (no real recording,
no real names) and composes them into docs/images/hero.png (plus the
README's logo, docs/images/icon.png). Rerun it after a visible UI change:

    .venv/Scripts/python.exe docs/images/make_screenshots.py

Runs the real Qt pages offscreen; the window frame and background are drawn
with Pillow, so the image looks the same on every machine."""

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QT_SCALE_FACTOR"] = "2"  # crisp on high-DPI screens
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
# A throwaway home: no real Known speakers, providers or settings show up.
DEMO_HOME = tempfile.mkdtemp(prefix="voxscribe-demo-")
os.environ["USERPROFILE"] = os.environ["HOME"] = DEMO_HOME

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtGui import QFontDatabase  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

DIALOGUE = [
    ("Anna Weber", "Okay, let's get started. The goal for today is to agree on what goes into the March release."),
    ("Ben Hoffmann", "From the backend side we're in good shape. The export API is done and the load tests passed last night."),
    ("Anna Weber", "Great. Any open risks there?"),
    ("Ben Hoffmann", "Only the rate limits for larger customers. I'd like to raise them before we announce anything."),
    ("Chloé Martin", "Design is ready for the new onboarding. We tested it with six users, and five finished without help."),
    ("David?", "The one who got stuck missed the import button, right?"),
    ("Chloé Martin", "Exactly. We moved it up and made it bigger, so that should be solved."),
    ("Anna Weber", "Then let's ship onboarding with the release. Ben, when can the rate limits change?"),
    ("Ben Hoffmann", "I can have it ready by Thursday, including monitoring."),
    ("SPEAKER_03", "Support would like a short FAQ for the export feature before it goes live."),
    ("Anna Weber", "Good point. Chloé, could you draft that together with support?"),
    ("Chloé Martin", "Sure, I'll send a first version on Friday."),
    ("David?", "I'll update the release notes once the FAQ is there."),
    ("Ben Hoffmann", "One more thing: the old sync endpoint can finally be retired. Usage is down to almost zero."),
    ("Anna Weber", "Let's announce that now and switch it off in the release after."),
    ("SPEAKER_03", "I'll let the two remaining customers know this week."),
    ("Anna Weber", "Perfect. So: onboarding and export in March, rate limits by Thursday, FAQ on Friday."),
    ("Chloé Martin", "Sounds good."),
    ("Ben Hoffmann", "Agreed."),
    ("Anna Weber", "Thanks everyone, see you next week."),
]
IDS = {"Anna Weber": "SPEAKER_00", "Ben Hoffmann": "SPEAKER_01", "Chloé Martin": "SPEAKER_02",
       "SPEAKER_03": "SPEAKER_03", "David?": "SPEAKER_04"}
DURATION = 14 * 60 + 32.0


def demo_result():
    """A 14-minute meeting: three recognized people, a Tentative match
    ("David?") and one Unnamed speaker."""
    weights = [len(text) for _, text in DIALOGUE]
    gap = 1.2
    scale = (DURATION - gap * (len(DIALOGUE) + 1)) / sum(weights)
    segments, t = [], gap
    for (speaker, text), weight in zip(DIALOGUE, weights):
        length = weight * scale
        segments.append({"start": round(t, 2), "end": round(t + length, 2), "text": " " + text,
                         "speaker": speaker, "words": []})
        t += length + gap
    return {
        "segments": segments,
        "language": "en",
        "duration": DURATION,
        "speaker_id_map": {raw: label for label, raw in IDS.items()},
        "tentative_speakers": {"SPEAKER_04": "David"},
        "speaker_embeddings": {raw: [1.0, 0.0] for raw in IDS.values()},
        "step_times": {"transcription": 61.0, "alignment": 19.0, "speaker_identification": 38.0},
        "total_time": 118.0,
    }


def flush(app):
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def render_pages(out_dir):
    app = QApplication([])
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "seguiemj.ttf"):
        path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", font)
        if os.path.isfile(path):
            QFontDatabase.addApplicationFont(path)
    from qt_app import theme
    app.setStyleSheet(theme.build_stylesheet())
    from qt_app.main_window import MainWindow

    window = MainWindow()
    window.resize(1180, 820)
    page = window.pages["transcribe"]
    page.playback.load = lambda *args, **kwargs: None
    page._selected_files = [os.path.join("recordings", "260312_1000_Release_planning.wav")]
    page._on_finished(demo_result(), None)
    window.tabs.setCurrentWidget(page)
    window.show()
    flush(app)
    shots = {"transcription": os.path.join(out_dir, "transcription.png")}
    window.grab().save(shots["transcription"])

    record = window.pages["record"]
    record.mode_buttons["call"].click()
    record.setup_buttons["headset"].click()
    flush(app)
    # Demo device names instead of this machine's.
    for combo, name in ((record.playback_combo, "Headphones (Headset USB)"),
                        (record.mic_combo, "Headset microphone (Headset USB)")):
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(name)
        combo.blockSignals(False)
    if hasattr(record, "title_edit"):
        record.title_edit.setText("Release planning")
    window.tabs.setCurrentWidget(record)
    flush(app)
    shots["record"] = os.path.join(out_dir, "record.png")
    window.grab().save(shots["record"])
    icon = os.path.join(out_dir, "icon.png")
    from qt_app.app_icon import build_icon_pixmap
    build_icon_pixmap(os.path.join(ROOT, "Logo.png"), 256).save(icon)
    shots["icon"] = icon
    return shots


# --------------------------------------------------------------- compose
S = 2  # pixels per point, matches QT_SCALE_FACTOR
TITLE_BAR = 36 * S
RADIUS = 12 * S


def _font(size, bold=False):
    from PIL import ImageFont
    name = "seguisb.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def framed(shot_path, icon_path):
    """The page with a window title bar in the app's own colours and
    rounded corners, as the window looks on Windows 11."""
    from PIL import Image, ImageDraw
    page = Image.open(shot_path).convert("RGBA")
    w, h = page.size
    win = Image.new("RGBA", (w, h + TITLE_BAR), "#15172a")
    win.paste(page, (0, TITLE_BAR))
    d = ImageDraw.Draw(win)
    icon = Image.open(icon_path).convert("RGBA").resize((18 * S, 18 * S), Image.LANCZOS)
    win.alpha_composite(icon, (12 * S, (TITLE_BAR - icon.height) // 2))
    d.text((38 * S, TITLE_BAR // 2), "VoxScribe", fill="#e8e9f3", font=_font(12 * S), anchor="lm")
    y = TITLE_BAR // 2
    pen = dict(fill="#c9cbe0", width=max(1, S))
    x = w - 23 * S                                     # close
    d.line((x - 5 * S, y - 5 * S, x + 5 * S, y + 5 * S), **pen)
    d.line((x - 5 * S, y + 5 * S, x + 5 * S, y - 5 * S), **pen)
    x -= 46 * S                                        # maximize
    d.rectangle((x - 5 * S, y - 5 * S, x + 5 * S, y + 5 * S), outline="#c9cbe0", width=max(1, S))
    x -= 46 * S                                        # minimize
    d.line((x - 5 * S, y, x + 5 * S, y), **pen)
    mask = Image.new("L", win.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, win.width - 1, win.height - 1), RADIUS, fill=255)
    win.putalpha(mask)
    ImageDraw.Draw(win).rounded_rectangle((0, 0, win.width - 1, win.height - 1), RADIUS,
                                          outline=(92, 102, 168, 160), width=S)
    return win


def _shadow(win, blur, opacity):
    from PIL import Image, ImageFilter
    pad = blur * 3
    shadow = Image.new("RGBA", (win.width + 2 * pad, win.height + 2 * pad), (0, 0, 0, 0))
    alpha = win.getchannel("A").point(lambda a: a * opacity // 255)
    black = Image.new("RGBA", win.size, (2, 4, 16, 255))
    black.putalpha(alpha)
    shadow.alpha_composite(black, (pad, pad))
    return shadow.filter(ImageFilter.GaussianBlur(blur)), pad


def _background(size):
    """Dark navy into indigo, with two soft glows in the app's accents."""
    import numpy as np
    from PIL import Image
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / w * 0.6 + yy / h * 0.4)[..., None]
    top, bottom = np.array([16, 18, 40]), np.array([38, 30, 84])
    rgb = top * (1 - t) + bottom * t
    for cx, cy, r, color, strength in ((0.12, 0.10, 0.55, (52, 152, 219), 0.55),
                                       (0.92, 0.95, 0.60, (155, 89, 182), 0.45)):
        dist = np.sqrt((xx / w - cx) ** 2 + (yy / h - cy) ** 2) / r
        glow = np.clip(1 - dist, 0, 1)[..., None] ** 2 * strength
        rgb = rgb * (1 - glow) + np.array(color) * glow
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"), "RGB").convert("RGBA")


def compose(shots, out_path):
    """Record window behind and to the left, Transcription window in front."""
    from PIL import Image, ImageEnhance
    front = framed(shots["transcription"], shots["icon"])
    back = framed(shots["record"], shots["icon"])
    back = back.resize((int(back.width * 0.78), int(back.height * 0.78)), Image.LANCZOS)
    back = ImageEnhance.Brightness(back).enhance(0.82)

    margin = 70 * S
    width = margin * 2 + int(front.width * 1.22)
    height = margin * 2 + front.height + 40 * S
    canvas = _background((width, height))

    bx, by = margin, margin
    fx, fy = width - margin - front.width, margin + 40 * S
    for win, x, y, blur, opacity in ((back, bx, by, 24 * S, 150), (front, fx, fy, 34 * S, 210)):
        shadow, pad = _shadow(win, blur, opacity)
        canvas.alpha_composite(shadow, (x - pad, y - pad + 14 * S))
        canvas.alpha_composite(win, (x, y))
    canvas = canvas.convert("RGB")
    canvas.save(out_path, optimize=True)
    return out_path


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="voxscribe-shots-")
    shots = render_pages(out)
    print(compose(shots, os.path.join(HERE, "hero.png")))
    # The README's logo: the app icon (dark tile), readable on GitHub's light
    # and dark themes alike - Logo.png alone is a white outline.
    from PIL import Image
    Image.open(shots["icon"]).save(os.path.join(HERE, "icon.png"), optimize=True)
