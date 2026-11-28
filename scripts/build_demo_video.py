"""Generate a crisp 1920x1080 30fps MP4 product walkthrough video for Hotpath using PIL + ffmpeg."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080
BG = (8, 12, 20)
PANEL = (15, 22, 35)
BORDER = (35, 48, 73)
GREEN = (34, 197, 94)
CYAN = (56, 189, 248)
TEXT = (238, 242, 249)
MUTED = (147, 164, 191)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNSDisplay.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_title_slide(kicker: str, headline: str, sub: str, bullets: List[str], out_path: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Top accent bar
    draw.rectangle([0, 0, W, 10], fill=GREEN)

    # Logo badge
    draw.rounded_rectangle([120, 110, 208, 198], radius=20, fill=GREEN)
    draw.text((138, 126), "HP", fill=(6, 16, 27), font=_font(46, bold=True))
    draw.text((232, 122), "HOTPATH", fill=TEXT, font=_font(44, bold=True))
    draw.text((232, 174), kicker, fill=CYAN, font=_font(24, bold=False))

    # Main headline
    draw.text((120, 270), headline, fill=TEXT, font=_font(64, bold=True))
    draw.text((120, 368), sub, fill=MUTED, font=_font(30, bold=False))

    # Bullet cards
    y = 465
    for b in bullets:
        draw.rounded_rectangle([120, y, W - 120, y + 92], radius=16, fill=PANEL, outline=BORDER, width=2)
        draw.ellipse([156, y + 34, 178, y + 56], fill=GREEN)
        draw.text((202, y + 26), b, fill=TEXT, font=_font(30, bold=False))
        y += 116

    draw.text((120, H - 72), "github.com/rsd-darshan/hotpath   ·   MIT Open Source   ·   1-Line OpenAI & Anthropic Proxy", fill=MUTED, font=_font(24))
    img.save(out_path)


def _render_framed_screenshot(shot_path: Path, step_badge: str, caption: str, subcaption: str, out_path: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 8], fill=CYAN)

    # Header bar
    draw.rounded_rectangle([80, 36, 360, 82], radius=22, fill=(18, 42, 66), outline=CYAN, width=2)
    draw.text((104, 46), step_badge, fill=CYAN, font=_font(24, bold=True))
    draw.text((384, 40), caption, fill=TEXT, font=_font(36, bold=True))
    draw.text((80, 96), subcaption, fill=MUTED, font=_font(24, bold=False))

    # Frame screenshot cleanly with aspect ratio preserved
    src = Image.open(shot_path).convert("RGB")
    box_x, box_y, box_w, box_h = 80, 148, W - 160, H - 208
    scale = min(box_w / src.width, box_h / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = box_x + (box_w - nw) // 2
    oy = box_y + (box_h - nh) // 2

    draw.rounded_rectangle([ox - 4, oy - 4, ox + nw + 4, oy + nh + 4], radius=14, outline=BORDER, width=3)
    img.paste(resized, (ox, oy))
    img.save(out_path)


def build_video(slides_spec: List[Tuple[Path, float]], output_mp4: Path) -> Path:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        seg_paths: List[Path] = []
        for i, (img_path, dur) in enumerate(slides_spec):
            seg = td_path / f"seg_{i:02d}.mp4"
            cmd = [
                "/usr/local/bin/ffmpeg",
                "-y",
                "-loop", "1",
                "-i", str(img_path),
                "-t", f"{dur:.2f}",
                "-vf", "fps=30,format=yuv420p",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "20",
                str(seg),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            seg_paths.append(seg)

        concat_file = td_path / "list.txt"
        concat_file.write_text("\n".join(f"file '{p}'" for p in seg_paths), encoding="utf-8")
        subprocess.run(
            [
                "/usr/local/bin/ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_file),
                "-c", "copy",
                "-movflags", "+faststart",
                str(output_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return output_mp4


def main() -> None:
    shots_dir = ROOT / "assets" / "demo_frames"
    shots_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = ROOT / "assets" / "hotpath_demo.mp4"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s0 = td_p / "00_intro.png"
        _render_title_slide(
            kicker="JIT Compiler & Continual Proxy for Production AI Agents",
            headline="Cut Repetitive LLM Agent Costs 70-85%",
            sub="1-line base_url swap. Sub-2ms CPU mini-brains. Automatic fallback to GPT & Claude.",
            bullets=[
                "Drop-in OpenAI (/v1/chat/completions + SSE) & Anthropic (/v1/messages) proxy",
                "Physically isolated ~1.1 MB specialist cartridges — zero catastrophic forgetting",
                "Shadow-verified on unseen holdouts (>=96% parity) + automatic prompt drift guard",
            ],
            out_path=s0,
        )

        slides: List[Tuple[Path, float]] = [(s0, 5.5)]

        frame_defs = [
            (
                shots_dir / "01_dashboard.png",
                "STEP 1 · LIVE PROXY",
                "1-Line Integration & Real-Time Cost Savings",
                "Watch live post-compile savings, latency speedup (~400x faster), and OpenAI/Anthropic/cURL snippets.",
                6.5,
            ),
            (
                shots_dir / "02_playground.png",
                "STEP 2 · SMART BOUNCER",
                "Sub-2ms Validated JSON + Automatic OOD Escalation",
                "Routine requests hit isolated specialist cartridges; out-of-distribution & pinned high-risk labels escalate safely.",
                6.5,
            ),
            (
                shots_dir / "03_cartridges.png",
                "STEP 3 · GUARDRAILS",
                "Per-Skill Thresholds, Confusion Matrix & 1-Click Rollback",
                "Inspect unseen holdout confusion matrices, pin high-risk labels to always escalate, and roll back versions in 1 click.",
                6.5,
            ),
            (
                shots_dir / "04_audit_studio.png",
                "STEP 4 · REAL HUMAN LOGS",
                "1-Click Real Banking77 Shadow Audit (98.0% Parity, 1.18ms)",
                "Test real human queries or upload your own JSONL/CSV, slide the Pareto threshold live, and export executive HTML.",
                6.5,
            ),
            (
                ROOT / "benchmarks" / "results" / "real_dataset_benchmark.png",
                "VERIFIED BENCHMARKS",
                "Real Public Datasets (CLINC150 · Banking77 · AG News)",
                "Up to 96.45% offloaded parity, -86.5% net cost cut (incl. fallback), 87.6% real OOD escalation on 1.8ms CPU.",
                6.5,
            ),
            (
                ROOT / "benchmarks" / "results" / "hotpath_benchmark.png",
                "CONTINUAL ROUTER",
                "8x Less Forgetting with Clamped Decoupled Post-Step Fisher",
                "Zero-replay continual routing preserves Task-1 accuracy (+28.4 pp over naive AdamW) as new workflows compile.",
                6.0,
            ),
        ]

        for idx, (src_p, badge, cap, sub, dur) in enumerate(frame_defs, start=1):
            if src_p.exists():
                out_f = td_p / f"{idx:02d}_frame.png"
                _render_framed_screenshot(src_p, badge, cap, sub, out_f)
                slides.append((out_f, dur))

        s_end = td_p / "99_outro.png"
        _render_title_slide(
            kicker="Free 48-Hour Offline Shadow Audit",
            headline="Try Hotpath On Your Own Traces Today",
            sub="Zero production risk. Runs locally or in your VPC with Docker.",
            bullets=[
                "Run live demo locally:   python -m hotpath.cli serve --demo --port 8000",
                "Run offline audit:       python -m hotpath.cli audit traces.jsonl --html-out report.html",
                "Full source & benchmarks: github.com/rsd-darshan/hotpath",
            ],
            out_path=s_end,
        )
        slides.append((s_end, 5.5))

        build_video(slides, out_mp4)
        total_s = sum(d for _, d in slides)
        print(f"Built {out_mp4} ({out_mp4.stat().st_size / 1024:.1f} KB, {total_s:.1f}s, {len(slides)} scenes)")

        # Also build a crisp, fast-loading 960px looping README hero GIF from the 4 framed dashboard slides
        gif_frames = [
            td_p / "01_frame.png",
            td_p / "02_frame.png",
            td_p / "03_frame.png",
            td_p / "04_frame.png",
        ]
        existing_gif = [p for p in gif_frames if p.exists()]
        if existing_gif:
            gif_out = ROOT / "assets" / "hotpath_preview.gif"
            gif_list = td_p / "gif_list.txt"
            lines = []
            for p in existing_gif:
                lines.append(f"file '{p}'")
                lines.append("duration 1.8")
            lines.append(f"file '{existing_gif[-1]}'")
            gif_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
            palette = td_p / "palette.png"
            subprocess.run(
                [
                    "/usr/local/bin/ffmpeg",
                    "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", str(gif_list),
                    "-vf", "fps=4,scale=960:-1:flags=lanczos,palettegen=max_colors=128",
                    str(palette),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "/usr/local/bin/ffmpeg",
                    "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", str(gif_list),
                    "-i", str(palette),
                    "-lavfi", "fps=4,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    "-loop", "0",
                    str(gif_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Built {gif_out} ({gif_out.stat().st_size / 1024:.1f} KB, {len(existing_gif)} frames)")


if __name__ == "__main__":
    main()
