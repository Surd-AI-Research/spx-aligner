"""Loopback-only word timestamp demo for a local SPX checkpoint. Audio is processed in RAM."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import os
import struct
import threading
import time
from spxalign import SAMPLE_FILE, SAMPLE_TEXT, __version__, normalize_quality
from spxalign.export import subtitles
from spxalign.integrity import verify_metadata
from urllib.parse import urlsplit
import numpy as np

HERE = Path(__file__).resolve().parent
lock = threading.Lock()
model = None
LIMIT_SEC = 3600


def infer(meta, wave):
    global model
    from spxalign import ForcedAligner
    import torch

    quality = normalize_quality(meta.get("quality", "fast"))
    language = meta.get("language", "auto")
    profile = meta.get("profile", "general")
    review = meta.get("review", False)
    precision = meta.get("precision", "auto")
    text = meta.get("text")
    if not isinstance(review, bool):
        raise ValueError("Expected a boolean review option")
    if precision not in ("auto", "fp32", "fp16"):
        raise ValueError("Unsupported precision")
    if language not in ("auto", "en", "zh", "mixed"):
        raise ValueError("Unsupported language")
    if profile not in ("general", "phone"):
        raise ValueError("Unsupported profile")
    if not isinstance(text, str) or len(text) > min(70000, len(wave) // 120 + 80):
        raise ValueError("转写过长或格式不正确")
    if not text.strip():
        raise ValueError("请填入实际说出的文字")
    if model is None:
        started = time.perf_counter()
        device = conf.device
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                and torch.cuda.mem_get_info()[0] > 8 * (1 << 30)
                else "cpu"
            )
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(
                min(
                    0.4,
                    7.5 * (1 << 30) / torch.cuda.get_device_properties(0).total_memory,
                )
            )
        torch.set_num_threads(conf.threads)
        model = ForcedAligner(conf.model, device)
        print(
            "READY",
            model.meta["version"],
            device,
            round(time.perf_counter() - started, 2),
            flush=True,
        )
    if model.device.type == "cpu" and precision == "fp16":
        raise ValueError("在 CPU 上请选择自动或 FP32。")
    previous = (model.profile, model.quality, model.review, model.precision)
    model.profile, model.quality, model.review, model.precision = (
        profile,
        quality,
        review,
        precision,
    )
    try:
        start = time.perf_counter()
        pred = model.align((wave, 16000), text, language)
        elapsed = time.perf_counter() - start
    finally:
        model.profile, model.quality, model.review, model.precision = previous
    pred.update(
        model=model.meta["version"],
        runtime=__version__,
        quality=quality,
        device=str(model.device),
        elapsed=round(elapsed, 4),
    )
    return pred


assets = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class Local(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(65)

    def log_message(self, *args):
        pass

    def write(self, status, body=b"", kind="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status, out):
        self.write(
            status,
            json.dumps(
                out, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode(),
        )

    def allowed(self):
        return self.headers.get("Host", "") in (
            "127.0.0.1:" + str(conf.port),
            "localhost:" + str(conf.port),
        )

    def do_GET(self):
        if not self.allowed():
            return self.write(403)
        path = urlsplit(self.path).path
        if path in assets:
            loc, mime = assets[path]
            return self.write(200, (HERE / loc).read_bytes(), mime)
        if path == "/about":
            return self.reply(
                200,
                dict(
                    runtime=__version__,
                    version=desc["version"],
                    parameters=desc["parameters"],
                    examples=examples,
                    phone="phonegrid" in desc["submodules"],
                    pro="vote81" in desc,
                    limit=LIMIT_SEC,
                    loaded=model is not None,
                ),
            )
        if path == "/favicon.ico":
            return self.write(204)
        return self.write(404)

    def do_POST(self):
        if (
            not self.allowed()
            or self.headers.get("Origin") != "http://" + self.headers["Host"]
            or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
        ):
            return self.write(403)
        if (
            self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
            or self.path != "/align"
            or self.headers.get("Content-Type") != "application/octet-stream"
        ):
            return self.write(400)
        if not lock.acquire(False):
            return self.reply(409, {"error": "本机正在处理另一段音频，请稍后再试。"})
        try:
            self.connection.settimeout(65)
            n = int(self.headers.get("Content-Length", "0"))
            if not 40 < n <= (LIMIT_SEC * 64000 + 360004):
                raise ValueError("超过一小时，或文件为空")
            head = self.rfile.read(4)
            if len(head) != 4:
                raise ValueError("Invalid request")
            m = struct.unpack("<I", head)[0]
            if not 0 < m <= min(360000, n - 8) or (n - 4 - m) % 4:
                raise ValueError("Invalid request")
            metadata = json.loads(self.rfile.read(m))
            if not isinstance(metadata, dict) or set(metadata) - {
                "text",
                "language",
                "quality",
                "precision",
                "profile",
                "review",
            }:
                raise ValueError("Invalid transcript")
            wave = np.frombuffer(self.rfile.read(n - m - 4), "<f4")
            if (
                len(wave) * 4 != n - m - 4
                or len(wave) > LIMIT_SEC * 16000
                or len(wave) < 1280
            ):
                raise ValueError("请选取 80 毫秒到 1 小时的录音")
            if not np.isfinite(wave).all() or abs(wave).max() > 128:
                raise ValueError("音频幅度异常")
            out = infer(metadata, wave)
            out["srt"] = subtitles(out)
            self.reply(200, out)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (ValueError, KeyError, TypeError, UnicodeError, RecursionError) as exc:
            msg = str(exc)
            if "Bracketed" in msg:
                msg = "请把 [laugh] 等非语音事件单独记录，只填实际读出的文字。"
            if "resolution" in msg or "dense" in msg:
                msg = "文字多于语音可对齐的时间帧，请核对转写。"
            if "variation" in msg:
                msg = "检测到静音，请检查音频。"
            self.reply(400, {"error": msg[:170]})
        except Exception as exc:
            print("FAILED", type(exc).__name__, flush=True)
            self.reply(500, {"error": "推理未完成，请检查转写与录音或试用较短片段。"})
        finally:
            lock.release()


def bundled_example(root):
    """Only serve the specific audio supplied with the checkpoint."""
    folder = root / "examples"
    path = folder / SAMPLE_FILE
    if (
        folder.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 16_000_000
    ):
        return None
    return path, dict(
        url="/" + SAMPLE_FILE,
        title="SPX-M06 · 中英混读",
        text=SAMPLE_TEXT,
        language="mixed",
    )


def main():
    global conf, desc, examples, model
    parser = argparse.ArgumentParser(
        prog="spxalign-demo",
        description="Listen to forced alignment locally in your browser",
    )
    parser.add_argument("--model", type=Path, default=os.environ.get("SPX_MODEL"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--port", type=int, default=18141)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--example-dir",
        type=Path,
        help="Use examples.json and sampleN.wav from this directory instead of the bundled sample.",
    )
    conf = parser.parse_args()
    if conf.model is None:
        parser.error("Use --model DIRECTORY or set SPX_MODEL")
    if not 1 <= conf.port <= 65535 or conf.threads < 1:
        parser.error("Invalid port or thread count")
    conf.model = conf.model.resolve()
    examples = []
    model = None
    try:
        desc = json.loads((conf.model / "model.json").read_text(encoding="utf-8"))
        verify_metadata(conf.model, desc)
        if not (conf.model / "weights.safetensors").is_file():
            raise ValueError("Missing model weights")
        if conf.example_dir:
            base = conf.example_dir.resolve(strict=True)
            requested = json.loads((base / "examples.json").read_text(encoding="utf-8"))
            if not isinstance(requested, list) or len(requested) > 20:
                raise ValueError("Invalid example list")
            for j, q in enumerate(requested):
                name = f"sample{j}.wav"
                path = base / name
                if (
                    not isinstance(q, dict)
                    or q.get("url") != "/" + name
                    or not path.is_file()
                    or path.is_symlink()
                    or path.stat().st_size > 16000000
                ):
                    raise ValueError("Invalid example")
                if not all(
                    isinstance(q.get(key), str)
                    for key in ("url", "title", "text", "language")
                ):
                    raise ValueError("Invalid example metadata")
                assets["/" + name] = (path, "audio/wav")
                examples.append({k: q[k] for k in ("url", "title", "text", "language")})
        elif sample := bundled_example(conf.model):
            path, item = sample
            assets[item["url"]] = (path, "audio/wav")
            examples.append(item)
        with ThreadingHTTPServer(("127.0.0.1", conf.port), Local) as server:
            print(
                f"SPX Aligner   http://127.0.0.1:{conf.port}/",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
