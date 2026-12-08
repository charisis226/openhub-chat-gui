"""Open AI Service Hub (OpenAI 호환 API) 모델 확인 + 채팅 + 이미지/영상 생성 GUI.

실행:  python openhub_chat_gui.py

API 키를 찾는 순서 (먼저 찾은 값 사용)
  1) 프로그램 폴더 또는 현재 폴더의 .env.local
  2) 프로그램 폴더 또는 현재 폴더의 .env
  3) 환경변수
  키 이름: OPENHUB_API_KEY   (선택: OPENHUB_BASE_URL)
"""

import base64
import json
import mimetypes
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from tkinter import font as tkfont

import httpx
from openai import OpenAI

import extra_tools as xt
import model_options as mo
from markdown_tk import MarkdownFonts, MarkdownRenderer

try:
    from PIL import Image, ImageTk
except ImportError:  # Pillow 없으면 PNG/GIF만 미리보기
    Image = ImageTk = None

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
DEFAULT_BASE_URL = "https://api.gbcloud.ai/v1"
CATALOG_URL = "https://open.hasa.re.kr/models"

# ---------------------------------------------------------------- 모델 카탈로그
# 출처: https://open.hasa.re.kr/models (2026-12 기준). 목록에 없는 모델은 '기타'로 표시.
TYPES = {
    "chat":   ("💬", "채팅"),
    "reason": ("🧠", "추론"),
    "code":   ("💻", "코딩"),
    "vision": ("👁", "비전"),  # U+FE0F(이모지 변형 선택자)를 빼야 공백이 생기지 않음
    "image":  ("🖼", "이미지"),
    "video":  ("🎬", "영상"),
    "audio":  ("🎙", "음성"),
    "embed":  ("🔎", "임베딩"),
    "rerank": ("⚖", "리랭커"),
    "safety": ("🛡", "안전"),
    "other":  ("❔", "기타"),
}
CHAT_TYPES = {"chat", "reason", "code", "vision", "other"}

# id: (유형, 표시 이름, 발행처, 설명, 비고)
CATALOG = {
    "qwen4-35b-a3b": ("chat", "Qwen4 35B-A3B", "Qwen", "빠르고 가볍게 질문에 답하고 글을 작성하는 일을 도와 줍니다.", ""),
    "qwen3-next-80b": ("chat", "Qwen3-Next 80B", "Qwen", "긴 문서와 대화를 이어서 도와 줍니다.", ""),
    "exaone-4.0-32b": ("chat", "EXAONE 4.0.1 32B Instruct", "LG AI", "한국어와 영어 대화, 업무 글을 도와 줍니다.", ""),
    "solar-open-100b": ("chat", "Solar Open 100B (Nota FP8)", "Upstage", "한국어로 긴 대화를 이어서 도와 줍니다.", ""),
    "nemotron-super-120b": ("chat", "Nemotron Super 120B", "Nemotron", "NVIDIA의 큰 대화 모델. 긴 문서·복잡한 지시, 여러 단계 작업에 씁니다.", ""),
    "kanana-2-30b-a3b": ("chat", "Kanana 2 30B A3B Instruct", "Kakao", "한국어와 영어 대화를 자연스럽게 도와 줍니다.", ""),
    "ax-3.1": ("chat", "A.X 3.1", "SKT", "한국어 대화와 업무 글을 도와 줍니다.", ""),
    "midm-2.0-base": ("chat", "Mi:dm 2.0 Base Instruct", "KT", "행정과 문화처럼 한국 상황에 맞는 글을 도와 줍니다.", ""),
    "deepseek-v4-flash": ("reason", "DeepSeek V4 Flash", "DeepSeek", "긴 글과 복잡한 질문을 차근차근 풀어 줍니다.", ""),
    "gpt-oss-120b": ("reason", "GPT-OSS 120B", "OpenAI", "어려운 질문과 여러 단계가 필요한 일을 풀어 줍니다.", ""),
    "gpt-oss-20b": ("reason", "GPT-OSS 20B", "OpenAI", "짧은 질문과 코드 작업에 빠르게 답합니다.", ""),
    "hyperclovax-seed-32b": ("reason", "HyperCLOVAX SEED Think 32B", "Naver", "한국어 질문과 한국 관련 내용을 풀어 줍니다.", ""),
    "glm-4.7-flash": ("reason", "GLM-4.7-Flash", "Z.ai", "복잡한 질문을 단계로 나누어 풀어 줍니다.", ""),
    "llama-3.3-70b": ("reason", "Llama 3.3 70B Instruct (FP8)", "Meta", "여러 언어로 긴 글과 질문에 답합니다.", ""),
    "qwen3-coder": ("code", "Qwen3 Coder 30B A3B Instruct", "Qwen", "코드를 짜고 고치는 일을 도와 줍니다.", ""),
    "qwen3-vl-32b": ("vision", "Qwen3-VL 32B", "Qwen", "사진과 서류를 읽고 내용을 풀어 줍니다.", "이미지를 첨부해 질문할 수 있습니다."),
    "gemma-4-31b": ("vision", "Gemma 4 31B", "Google", "글과 사진을 함께 보고 답합니다. 문맥 131,072토큰.", "이미지를 첨부해 질문할 수 있습니다."),
    "magistral-small": ("vision", "Magistral Small", "Mistral AI", "생각이 필요한 질문과 사진을 함께 이해합니다.", "이미지를 첨부해 질문할 수 있습니다."),
    "paddleocr-vl": ("vision", "PaddleOCR VL", "PaddlePaddle", "스캔본·사진에 있는 글자를 읽고 정리해 줍니다.", "이미지를 첨부해 질문할 수 있습니다."),
    "schift-ocr-1-beta": ("vision", "Schift OCR 1 Beta", "Schift", "사진·서류에 적힌 글을 읽고 정리해 줍니다.", "이미지를 첨부해 질문할 수 있습니다."),
    "Qwen-Image": ("image", "Qwen-Image", "Qwen", "원하는 장면을 글로 적으면 그림으로 만들어 줍니다.", "글 → 이미지 (/v1/images/generations)"),
    "Qwen-Image-Edit": ("image", "Qwen Image Edit", "Qwen", "글로 지시하면 사진을 수정·보정합니다.", "원본 이미지를 첨부해야 합니다 (/v1/images/edits)"),
    "Wan2.2-T2V": ("video", "Wan 2.2 T2V (고품질·느림)", "Alibaba", "더 또렷한 영상을 만들되, 시간이 조금 더 걸릴 수 있습니다.", "글 → 영상, 작업(job) 완료까지 수 분 걸릴 수 있음"),
    "wan2.2-i2v": ("video", "Wan 2.2 I2V (기준이미지→장면)", "Alibaba", "기준 사진과 설명을 바탕으로 움직이는 장면을 만듭니다.", "기준 이미지를 첨부해야 합니다"),
    "LTX-2": ("video", "LTX-2", "Lightricks", "글 설명으로 짧은 영상을 만들고, 소리도 함께 넣을 수 있습니다.", "글 → 영상"),
    "whisper-large-v3-turbo": ("audio", "Whisper Large V3 Turbo", "OpenAI", "말한 내용을 글로 빠르게 받아 적어 줍니다.", "음성 파일을 첨부하고 보내면 글로 받아 적습니다."),
    "cosyvoice3-0.5b": ("audio", "CosyVoice3 0.5B", "FunAudioLLM", "글을 자연스러운 목소리로 읽어 줍니다.", "글을 입력하고 보내면 음성(wav)을 만듭니다."),
    "melotts-ko": ("audio", "MeloTTS Ko", "MeloTTS", "글을 자연스러운 한국어 목소리로 읽어 줍니다.", "글을 입력하고 보내면 음성(wav)을 만듭니다."),
    "bge-m3": ("embed", "BGE-M3 Embedding", "BAAI", "글의 뜻을 숫자로 바꿔 비슷한 문서·문장을 찾아 줍니다.", "한 줄에 문장 하나씩 보내면 벡터 길이와 문장끼리의 유사도를 보여 줍니다."),
    "nemotron-embed-8b": ("embed", "Nemotron Embed 8B", "Nemotron", "검색·추천에 쓰는 NVIDIA 임베딩 모델입니다.", "한 줄에 문장 하나씩 보내면 벡터 길이와 문장끼리의 유사도를 보여 줍니다."),
    "qwen3-embedding-4b": ("embed", "Qwen3 Embedding 4B", "Qwen", "글이나 자료를 서로 비교·검색하기 쉽게 정리해 줍니다.", "한 줄에 문장 하나씩 보내면 벡터 길이와 문장끼리의 유사도를 보여 줍니다."),
    "bge-reranker-v2-m3": ("rerank", "BGE Reranker v2-M3", "BAAI", "찾아 온 글 중 질문에 더 잘 맞는 것을 앞에 올려 줍니다.", "첫 줄은 질문, 다음 줄부터 문서를 넣으면 잘 맞는 순서로 정렬합니다."),
    "bge-reranker-v2-m3-ko": ("rerank", "BGE Reranker V2 M3 Ko", "BAAI", "검색 결과 중 질문에 더 잘 맞는 것을 골라 줍니다.", "첫 줄은 질문, 다음 줄부터 문서를 넣으면 잘 맞는 순서로 정렬합니다."),
    "granite-guardian-3.1-8b": ("safety", "Granite Guardian 3.1 8B", "IBM", "대화 내용이 위험한지 살펴 안전한 이용을 돕습니다.", "글을 보내면 고른 검사 기준(유해·폭력·탈옥 등)으로 위험 여부를 판정합니다."),
    "nemotron-safety-4b": ("safety", "Nemotron Safety 4B", "Nemotron", "글이나 이미지가 위험한 내용인지 살펴봅니다. 콘텐츠 검사용.", "글을 보내면 고른 검사 기준(유해·폭력·탈옥 등)으로 위험 여부를 판정합니다."),
    "pii-ko": ("safety", "PII Ko", "PII", "글 속 이름·연락처 같은 민감한 정보를 찾아 보호합니다.", "글을 보내면 찾은 개인정보와 가린 글을 보여 줍니다 (호출 2건)."),
}


def model_info(model_id: str):
    if model_id in CATALOG:
        return CATALOG[model_id]
    low = model_id.lower()
    for k, v in CATALOG.items():
        if k.lower() == low:
            return v
    return ("other", model_id, "-", "카탈로그에 설명이 없는 모델입니다.", "")


def type_label(t: str) -> str:
    icon, name = TYPES.get(t, TYPES["other"])
    return f"{icon} {name}"


# ---------------------------------------------------------------- .env 로딩
def parse_env_file(path: Path) -> dict:
    out = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].strip()
        out[k] = v
    return out


def load_settings():
    """(api_key, base_url, 출처 설명) 반환. 키 값 자체는 어디에도 출력하지 않는다."""
    merged, sources = {}, []
    dirs = [APP_DIR] + ([Path.cwd()] if Path.cwd().resolve() != APP_DIR else [])
    # 우선순위가 낮은 것부터 덮어쓰기: .env → .env.local
    for name in (".env", ".env.local"):
        for d in reversed(dirs):
            p = d / name
            if p.is_file():
                try:
                    vals = parse_env_file(p)
                except OSError:
                    continue
                if vals.get("OPENHUB_API_KEY"):
                    sources.append(str(p))
                merged.update({k: v for k, v in vals.items() if v})
    key = merged.get("OPENHUB_API_KEY") or os.environ.get("OPENHUB_API_KEY", "")
    base = merged.get("OPENHUB_BASE_URL") or os.environ.get("OPENHUB_BASE_URL", "") or DEFAULT_BASE_URL
    if merged.get("OPENHUB_API_KEY"):
        src = sources[-1]
    elif key:
        src = "환경변수 OPENHUB_API_KEY"
    else:
        src = ""
    return key, base, src


# ---------------------------------------------------------------- 유틸
def open_path(path: Path):
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def file_to_data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def guess_ext(data: bytes, default: str) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[4:8] == b"ftyp":
        return ".mp4"
    if data[:4] == b"\x1aE\xdf\xa3":
        return ".webm"
    return default


def find_media_refs(obj, out=None):
    """작업 결과 JSON 안에서 URL / data URL / base64 문자열을 찾아낸다."""
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                kl = k.lower()
                if v.startswith(("http://", "https://", "data:")) or (
                    v.startswith("/") and any(w in kl for w in ("url", "path", "file", "video", "output"))
                ):
                    out.append(("url", v))
                elif len(v) > 1000 and any(w in kl for w in ("b64", "base64", "data", "video", "image", "output")):
                    out.append(("b64", v))
            else:
                find_media_refs(v, out)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, str) and v.startswith(("http://", "https://", "data:")):
                out.append(("url", v))
            else:
                find_media_refs(v, out)
    return out


# ---------------------------------------------------------------- 사용자 설정
PREFS_FILE = APP_DIR / "prefs.json"
FONT_MIN, FONT_MAX = 8, 28


def load_prefs() -> dict:
    try:
        return json.loads(PREFS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_prefs(**kw):
    data = load_prefs()
    data.update(kw)
    try:
        PREFS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- 호출 횟수 / 로그
DAILY_LIMIT = 300
USAGE_FILE = APP_DIR / "usage.json"
LOG_DIR = APP_DIR / "logs"


class UsageCounter:
    """이 프로그램에서 보낸 추론 요청 수를 날짜별로 센다 (usage.json)."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def today(self) -> int:
        with self.lock:
            return int(self._read().get(datetime.now().strftime("%Y-%m-%d"), 0))

    def add(self, n: int = 1) -> int:
        with self.lock:
            data = self._read()
            day = datetime.now().strftime("%Y-%m-%d")
            data[day] = int(data.get(day, 0)) + n
            # 최근 60일만 보관
            data = dict(sorted(data.items())[-60:])
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return data[day]


class ConversationLog:
    """대화·생성 기록을 logs/YYYY-MM-DD.jsonl 에 한 줄씩 남긴다. API 키는 기록하지 않는다."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.Lock()

    def write(self, entry: dict):
        entry = {"time": datetime.now().isoformat(timespec="seconds"), **entry}
        with self.lock:
            self.folder.mkdir(exist_ok=True)
            path = self.folder / f"{datetime.now():%Y-%m-%d}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # 사람이 바로 읽을 수 있는 대화록 (같은 날짜의 .md)
            with path.with_suffix(".md").open("a", encoding="utf-8") as f:
                f.write(self._as_markdown(entry))

    @staticmethod
    def _as_markdown(e: dict) -> str:
        lines = [f"## {e['time'].replace('T', ' ')} · {e.get('model', '')}", ""]
        if e.get("system"):
            lines += [f"**시스템 프롬프트:** {e['system']}", ""]
        if e.get("attachment"):
            lines += [f"**첨부:** {e['attachment']}", ""]
        lines += ["**나:**", "", e.get("prompt", ""), "", "**답변:**", ""]
        if e.get("response"):
            lines += [e["response"], ""]
        for f in e.get("files", []):
            lines.append(f"- 생성 파일: {f}")
        if e.get("error"):
            lines.append(f"- 오류: {e['error']}")
        lines += ["", "---", "", ""]
        return "\n".join(lines)

    def backfill_markdown(self):
        """예전 .jsonl 중 .md 대화록이 없는 날짜는 한 번 만들어 둔다."""
        if not self.folder.is_dir():
            return
        for p in self.folder.glob("*.jsonl"):
            md = p.with_suffix(".md")
            if md.exists():
                continue
            parts = []
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    parts.append(self._as_markdown(json.loads(line)))
                except (ValueError, KeyError):
                    continue
            md.write_text("".join(parts), encoding="utf-8")

    def entries(self, limit: int = 1000) -> list[dict]:
        """모든 기록 (최신순, 프롬프트·답변 포함)."""
        out = []
        if not self.folder.is_dir():
            return out
        for p in sorted(self.folder.glob("*.jsonl"), reverse=True):
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("prompt"):
                    out.append(e)
                    if len(out) >= limit:
                        return out
        return out

    def prompts(self, limit: int = 500) -> list[dict]:
        """과거 프롬프트 (최신순, 같은 내용은 한 번만)."""
        out, seen = [], set()
        if not self.folder.is_dir():
            return out
        for p in sorted(self.folder.glob("*.jsonl"), reverse=True):
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                txt = e.get("prompt")
                if txt and txt not in seen:
                    seen.add(txt)
                    out.append(e)
                    if len(out) >= limit:
                        return out
        return out


# ---------------------------------------------------------------- 앱
class ChatApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Open AI Service Hub - 모델 확인 · 채팅 · 이미지/영상")
        self._fit_to_screen(1180, 800)

        self.messages: list[dict] = []
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.attachment: str | None = None
        self.all_models: list[str] = []
        self._img_refs: list = []  # PhotoImage 가비지 컬렉션 방지
        self.usage = UsageCounter(USAGE_FILE)
        self.log = ConversationLog(LOG_DIR)
        try:
            self.log.backfill_markdown()
        except OSError:
            pass
        self.server_limits: dict = {}
        # Ctrl+↑/↓ 로 꺼내 쓰는 프롬프트 기록 (오래된 것 → 최신)
        self.prompt_history: list[str] = [e["prompt"] for e in reversed(self.log.prompts(200))]
        self.hist_pos: int | None = None

        key, base, src = load_settings()
        self.key_source = src
        self._build_ui(key, base)
        self.root.after(50, self._poll_events)
        self._set_font_size(self.chat_font.cget("size"))
        self._update_usage_label()
        for seq, step in (("<Control-equal>", 1), ("<Control-plus>", 1), ("<Control-minus>", -1)):
            self.root.bind_all(seq, lambda _e, s=step: self._font_step(s))
        self.chat_view.bind("<Control-MouseWheel>", self._on_ctrl_wheel)
        self.input_box.bind("<Control-MouseWheel>", self._on_ctrl_wheel)
        if src:
            self.status.set(f"API 키를 불러왔습니다: {src}")
        else:
            self.status.set(".env / .env.local / 환경변수에서 OPENHUB_API_KEY를 찾지 못했습니다. 키를 직접 입력하세요.")
        # 시작하면 모델 목록을 자동으로 불러온다 (목록 조회는 공개 API라 키 없이도 동작)
        self.root.after(200, lambda: self.load_models(auto=True))

    # ------------------------------------------------------------------ UI
    def _fit_to_screen(self, want_w: int, want_h: int):
        """작업 표시줄을 뺀 화면 영역 안에 창이 다 들어오도록 크기·위치를 정한다."""
        left, top = 0, 0
        right, bottom = self.root.winfo_screenwidth(), self.root.winfo_screenheight() - 48
        if sys.platform.startswith("win"):
            try:
                import ctypes
                from ctypes import wintypes
                rect = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
                    left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
            except Exception:  # noqa: BLE001
                pass
        title_bar, margin = 40, 8  # 창 제목 표시줄·테두리 여유
        w = min(want_w, right - left - margin * 2)
        h = min(want_h, bottom - top - title_bar - margin)
        x = left + max(margin, (right - left - w) // 2)
        y = top + margin // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(min(900, w), min(520, h))

    def _build_ui(self, key: str, base: str):
        pad = {"padx": 6, "pady": 4}

        # 하단 표시줄을 가장 먼저 배치해서, 창이 작아도 가운데 영역이 줄어들고 표시줄은 잘리지 않게 한다
        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", side="bottom")
        self.status = tk.StringVar()
        self.usage_label = tk.Label(bottom, text="", relief="sunken", anchor="e", padx=8)
        self.usage_label.pack(side="right")
        ttk.Label(bottom, textvariable=self.status, relief="sunken", anchor="w").pack(side="left", fill="x", expand=True)

        conn = ttk.LabelFrame(self.root, text="접속 설정")
        conn.pack(fill="x", **pad)
        ttk.Label(conn, text="Base URL").grid(row=0, column=0, sticky="w", **pad)
        self.base_url = tk.StringVar(value=base)
        ttk.Entry(conn, textvariable=self.base_url).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(conn, text=".env 다시 읽기", command=self.reload_env).grid(row=0, column=2, sticky="ew", **pad)

        ttk.Label(conn, text="API Key").grid(row=1, column=0, sticky="w", **pad)
        self.api_key = tk.StringVar(value=key)
        self.key_entry = ttk.Entry(conn, textvariable=self.api_key, show="•")
        self.key_entry.grid(row=1, column=1, sticky="ew", **pad)
        self.show_key = tk.BooleanVar(value=False)
        ttk.Checkbutton(conn, text="키 보기", variable=self.show_key,
                        command=self._toggle_key).grid(row=1, column=2, sticky="w", **pad)
        conn.columnconfigure(1, weight=1)

        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, **pad)

        # ---- 왼쪽: 모델 목록
        left = ttk.LabelFrame(body, text="사용 가능 모델")
        self.load_btn = ttk.Button(left, text="모델 목록 불러오기", command=self.load_models)
        self.load_btn.pack(fill="x", **pad)

        frow = ttk.Frame(left)
        frow.pack(fill="x", **pad)
        self.type_filter = tk.StringVar(value="전체")
        self.type_combo = ttk.Combobox(frow, textvariable=self.type_filter, state="readonly", width=10,
                                       values=["전체"] + [type_label(t) for t in TYPES])
        self.type_combo.pack(side="left")
        self.type_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_model_list())
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *_: self._refresh_model_list())
        ttk.Entry(frow, textvariable=self.filter_var).pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Label(left, text="클릭: 모델 선택 · ⓘ 클릭: 설명 보기", foreground="gray").pack(anchor="w", padx=6)

        tv_frame = ttk.Frame(left)
        tv_frame.pack(fill="both", expand=True, **pad)
        self.tree = ttk.Treeview(tv_frame, columns=("type", "info"), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="모델 ID")
        self.tree.heading("type", text="유형")
        self.tree.heading("info", text="")
        self.tree.column("#0", width=200, stretch=True)
        self.tree.column("type", width=80, stretch=False, anchor="w")
        self.tree.column("info", width=30, stretch=False, anchor="center")
        sb = ttk.Scrollbar(tv_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<ButtonRelease-1>", self._on_tree_click)
        self.tree.bind("<Double-1>", lambda _e: self.show_model_info(self.model_var.get()))
        self.model_count = ttk.Label(left, text="0개")
        self.model_count.pack(anchor="w", **pad)
        body.add(left, weight=1)

        # ---- 오른쪽: 대화/생성
        right = ttk.LabelFrame(body, text="채팅 · 생성")
        top = ttk.Frame(right)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="모델").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_var.trace_add("write", lambda *_: self._on_model_change())
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, width=28)
        self.model_combo.pack(side="left", padx=4)
        ttk.Button(top, text="ⓘ", width=3, command=lambda: self.show_model_info(self.model_var.get())).pack(side="left")
        self.stream_var = tk.BooleanVar(value=True)
        self.stream_chk = ttk.Checkbutton(top, text="스트리밍", variable=self.stream_var)
        self.stream_chk.pack(side="left", padx=(8, 0))
        # 모드 설명은 남는 폭만 쓰고, 길면 잘려도 다른 위젯을 밀어내지 않는다
        self.mode_label = ttk.Label(top, text="", foreground="#555", width=1)
        self.mode_label.pack(side="left", fill="x", expand=True, padx=8)

        # 도구 줄 (모델 줄과 분리해서 글자 길이에 밀리지 않게)
        tools = ttk.Frame(right)
        tools.pack(fill="x", padx=6)
        self.log_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tools, text="대화 기록 저장", variable=self.log_var).pack(side="left")
        ttk.Button(tools, text="📜 대화 기록 보기", command=self.show_prompt_history).pack(side="left", padx=(8, 0))
        ttk.Button(tools, text="로그 폴더", command=self._open_logs).pack(side="left", padx=(4, 0))
        ttk.Button(tools, text="결과 폴더", command=self._open_outputs).pack(side="left", padx=(4, 0))
        ttk.Button(tools, text="대화 지우기", command=self.clear_chat).pack(side="right")
        # 글자 크기 (Ctrl+휠, Ctrl+= / Ctrl+- 로도 조절)
        ttk.Button(tools, text="A+", width=3, command=lambda: self._font_step(1)).pack(side="right", padx=(0, 8))
        self.font_label = ttk.Label(tools, text="", width=6, anchor="center")
        self.font_label.pack(side="right")
        ttk.Button(tools, text="A-", width=3, command=lambda: self._font_step(-1)).pack(side="right")
        ttk.Label(tools, text="글자 크기").pack(side="right", padx=(0, 4))

        opt = ttk.Frame(right)
        opt.pack(fill="x", **pad)
        ttk.Label(opt, text="시스템 프롬프트").pack(side="left")
        self.system_prompt = tk.StringVar()
        ttk.Entry(opt, textvariable=self.system_prompt).pack(side="left", fill="x", expand=True, padx=6)

        # 모델별 설정 칸 (모델을 바꾸면 다시 그림). 값은 칸 이름별로 기억해 두었다가 다시 채운다.
        self.opt_frame = ttk.Frame(right)
        self.opt_frame.pack(fill="x", padx=6, pady=(0, 2))
        self.opt_vars: dict = {}
        self.opt_saved: dict = {}
        self.opt_fields: list = []
        self._opt_sig = None

        size = int(load_prefs().get("font_size", 10))
        self.chat_font = tkfont.Font(family="Malgun Gothic", size=size)
        self.chat_font_bold = tkfont.Font(family="Malgun Gothic", size=size, weight="bold")
        # height=10: 기본으로 요구하는 높이를 작게 → 남는 공간은 창 크기에 맞춰 늘어남
        self.chat_view = scrolledtext.ScrolledText(right, wrap="word", state="disabled", font=self.chat_font, height=10)
        self.chat_view.pack(fill="both", expand=True, **pad)
        self.chat_view.tag_configure("user", foreground="#1a5fb4", font=self.chat_font_bold)
        self.chat_view.tag_configure("assistant", foreground="#26a269", font=self.chat_font_bold)
        self.chat_view.tag_configure("error", foreground="#c01c28")
        self.chat_view.tag_configure("info", foreground="gray")
        self.chat_view.tag_configure("waiting", foreground="#888")
        self.chat_view.tag_configure("done_ok", foreground="#26a269")
        self.chat_view.tag_configure("done_fail", foreground="#c01c28")
        # 답변 마크다운 표시
        self.md_fonts = MarkdownFonts(size=size)
        self.md = MarkdownRenderer(self.chat_view, self.md_fonts,
                                   on_copy=lambda c: self._copy(c, "코드를 복사했습니다."))

        att = ttk.Frame(right)
        att.pack(fill="x", padx=6)
        ttk.Button(att, text="📎 파일 첨부", command=self.pick_attachment).pack(side="left")
        ttk.Button(att, text="첨부 해제", command=self.clear_attachment).pack(side="left", padx=4)
        self.att_label = ttk.Label(att, text="첨부 없음", foreground="gray")
        self.att_label.pack(side="left", padx=6)

        inp = ttk.Frame(right)
        inp.pack(fill="x", **pad)
        self.input_box = tk.Text(inp, height=4, wrap="word", font=self.chat_font)
        self.input_box.pack(side="left", fill="x", expand=True)
        self.input_box.bind("<Control-Return>", self._on_ctrl_enter)
        self.input_box.bind("<Control-Up>", lambda _e: self._history_step(-1))
        self.input_box.bind("<Control-Down>", lambda _e: self._history_step(1))
        ttk.Label(right, text="Ctrl+↑/↓: 이전 프롬프트 불러오기 · 보낸 메시지 옆 📋/↩ 버튼으로 복사·재사용 · 📜 대화 기록 보기에서 답변까지 확인",
                  foreground="gray").pack(anchor="w", padx=6)
        self.send_btn = ttk.Button(inp, text="보내기\n(Ctrl+Enter)", command=self.send)
        self.send_btn.pack(side="left", fill="y", padx=(6, 0))
        body.add(right, weight=3)


    # ------------------------------------------------------------ UI 보조
    def _toggle_key(self):
        self.key_entry.configure(show="" if self.show_key.get() else "•")

    def reload_env(self):
        key, base, src = load_settings()
        if key:
            self.api_key.set(key)
        self.base_url.set(base)
        self.status.set(f"API 키를 불러왔습니다: {src}" if src else "OPENHUB_API_KEY를 찾지 못했습니다.")

    def _on_ctrl_enter(self, _event):
        self.send()
        return "break"

    def _on_tree_click(self, event):
        item = self.tree.identify_row(event.y)
        if not item:
            return
        self.model_var.set(item)
        if self.tree.identify_column(event.x) == "#2":  # ⓘ 칸
            self.show_model_info(item)

    def _model_mode(self, model: str) -> tuple[str, str]:
        """(모델 유형, 화면 모드) — 모드: chat/image/video/tts/stt/embed/rerank/pii/moderate/none"""
        t = model_info(model)[0]
        xmode = xt.mode_of(model, t)
        if xmode:
            return t, xmode
        if t in ("image", "video"):
            return t, t
        return t, ("chat" if t in CHAT_TYPES else "none")

    def _save_opt_values(self):
        """지금 값을 기억 (모드별로 따로: 이미지의 '제외할 요소'가 영상 칸으로 넘어가지 않게)."""
        mode = self._opt_sig[0] if self._opt_sig else ""
        for k, (var, _f) in self.opt_vars.items():
            try:
                self.opt_saved[f"{mode}:{k}"] = var.get()
            except tk.TclError:
                pass

    def _build_options(self):
        """고른 모델에 맞는 설정 칸을 그린다 (Hub Playground의 옵션)."""
        model = self.model_var.get().strip()
        t, mode = self._model_mode(model) if model else ("", "none")
        fields = mo.option_fields(model, t, mode) if model else []
        sig = (mode, model.lower() if mode == "video" or mode == "image" else "", tuple(f["key"] for f in fields))
        if sig == self._opt_sig:
            return
        self._save_opt_values()
        self._opt_sig = sig
        for w in self.opt_frame.winfo_children():
            w.destroy()
        self.opt_vars, self.opt_fields = {}, fields
        ttk.Label(self.opt_frame, text="⚙ 설정", foreground="#555").pack(side="left", padx=(0, 6))
        if not fields:
            ttk.Label(self.opt_frame, text="이 모델은 따로 고를 설정이 없습니다.", foreground="gray").pack(side="left")
            return
        for f in fields:
            k, kind = f["key"], f["kind"]
            saved = self.opt_saved.get(f"{mode}:{k}")
            if kind == "bool":
                var = tk.BooleanVar(value=bool(saved) if saved is not None else bool(f["default"]))
                w = ttk.Checkbutton(self.opt_frame, text=f["label"], variable=var)
                w.pack(side="left", padx=(0, 10))
            else:
                ttk.Label(self.opt_frame, text=f["label"]).pack(side="left")
                if kind == "choice":
                    labels = [c[1] for c in f["choices"]]
                    by_val = {c[0]: c[1] for c in f["choices"]}
                    cur = by_val.get(saved, None) if saved is not None else None
                    if cur is None and saved in labels:
                        cur = saved
                    var = tk.StringVar(value=cur or by_val.get(f["default"] or "", labels[0]))
                    w = ttk.Combobox(self.opt_frame, textvariable=var, values=labels, state="readonly",
                                     width=f.get("width", 10))
                elif kind in ("number", "int"):
                    d = f["default"]
                    var = tk.StringVar(value=str(saved) if saved not in (None,) else ("" if d is None else str(d)))
                    w = ttk.Spinbox(self.opt_frame, textvariable=var, from_=f["min"], to=f["max"],
                                    increment=f["step"], width=f.get("width", 6))
                else:
                    var = tk.StringVar(value=saved if saved is not None else (f["default"] or ""))
                    w = ttk.Entry(self.opt_frame, textvariable=var, width=f.get("width", 16))
                w.pack(side="left", padx=(3, 10))
            if f.get("hint"):
                Tooltip(w, f["hint"])
            self.opt_vars[k] = (var, f)

    def _collect_options(self) -> dict:
        """화면 값 → API에 넘길 값 (메인 스레드에서 호출)."""
        raw = {}
        for k, (var, f) in self.opt_vars.items():
            v = var.get()
            if f["kind"] == "choice":
                v = next((c[0] for c in f["choices"] if c[1] == v), v)
            raw[k] = v
        return mo.clean_options(self.opt_fields, raw)

    def _on_model_change(self):
        self._build_options()
        t = model_info(self.model_var.get().strip())[0] if self.model_var.get().strip() else None
        if t is None:
            self.mode_label.configure(text="")
        elif t == "image":
            self.mode_label.configure(text=f"{type_label(t)} · 프롬프트 → 이미지 생성")
        elif t == "video":
            self.mode_label.configure(text=f"{type_label(t)} · 프롬프트 → 영상 생성(수 분 소요)")
        elif xt.mode_of(self.model_var.get().strip(), t):
            name, hint = xt.MODES[xt.mode_of(self.model_var.get().strip(), t)]
            self.mode_label.configure(text=f"{type_label(t)} · {name} — {hint}")
        elif t in CHAT_TYPES:
            self.mode_label.configure(text=f"{type_label(t)} · 채팅")
        else:
            self.mode_label.configure(text=f"{type_label(t)} · 이 화면에서는 미지원")

    def show_model_info(self, model_id: str):
        model_id = model_id.strip()
        if not model_id:
            messagebox.showinfo("모델 정보", "모델을 먼저 선택하세요.")
            return
        t, name, provider, desc, note = model_info(model_id)
        win = tk.Toplevel(self.root)
        win.title(f"모델 정보 - {model_id}")
        win.transient(self.root)
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=14)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=name, font=("Malgun Gothic", 13, "bold")).pack(anchor="w")
        ttk.Label(frm, text=f"{type_label(t)}   ·   {provider}   ·   ID: {model_id}", foreground="#555").pack(anchor="w", pady=(2, 10))
        ttk.Label(frm, text=desc, wraplength=420, justify="left").pack(anchor="w")
        if note:
            ttk.Label(frm, text="※ " + note, wraplength=420, justify="left", foreground="#1a5fb4").pack(anchor="w", pady=(8, 0))
        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(14, 0))
        ttk.Button(btns, text="웹 카탈로그에서 보기",
                   command=lambda: open_path_url(f"{CATALOG_URL}/{model_id}")).pack(side="left")
        ttk.Button(btns, text="닫기", command=win.destroy).pack(side="right")
        self._make_dialog(win)

    def _make_dialog(self, win: tk.Toplevel):
        """팝업 창: Esc로 닫기 + 키보드 포커스를 팝업으로 가져오기."""
        win.bind("<Escape>", lambda _e: win.destroy())
        win.after(10, win.focus_force)

    def _refresh_model_list(self):
        q = self.filter_var.get().strip().lower()
        tf = self.type_filter.get()
        self.tree.delete(*self.tree.get_children())
        shown = 0
        for m in self.all_models:
            t, name, *_ = model_info(m)
            if q and q not in m.lower() and q not in name.lower():
                continue
            if tf != "전체" and type_label(t) != tf:
                continue
            self.tree.insert("", "end", iid=m, text=m, values=(type_label(t), "ⓘ"))
            shown += 1
        self.model_count.configure(text=f"{shown}개 / 전체 {len(self.all_models)}개")

    def _append(self, text: str, tag: str | None = None):
        self.chat_view.configure(state="normal")
        self.chat_view.insert("end", text, tag)
        self.chat_view.configure(state="disabled")
        self.chat_view.see("end")

    def _set_busy(self, busy: bool, msg: str = ""):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.send_btn.configure(state=state)
        self.load_btn.configure(state=state)
        if msg:
            self.status.set(msg)

    # ------------------------------------------- 답변 진행 중 / 완료 표시
    SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def _turn_start(self, model: str, kind: str):
        """프롬프트를 보낸 직후: 결과창에 대기 표시, 상태줄에 움직이는 표시 + 경과 시간."""
        self._turn = {"start": time.time(), "model": model, "kind": kind, "error": False, "frame": 0,
                      "msg": {"image": "이미지 만드는 중", "video": "영상 만드는 중", "tts": "음성 만드는 중",
                              "stt": "받아 적는 중", "embed": "임베딩 계산 중", "rerank": "순위 매기는 중",
                              "pii": "개인정보 찾는 중", "moderate": "안전 검사 중"}.get(kind, "답변 받는 중")}
        self.send_btn.configure(text="응답 중…")
        self.chat_view.mark_set("ans_start", "end-1c")
        self.chat_view.mark_gravity("ans_start", "left")
        self._append({"image": "⏳ 이미지를 만드는 중…", "video": "⏳ 영상 작업을 등록하는 중…",
                      "tts": "⏳ 음성을 만드는 중…", "stt": "⏳ 음성을 받아 적는 중…"}
                     .get(kind, "⏳ 답변을 기다리는 중…"), "waiting")
        self._tick()

    def _render_answer(self, reply: str):
        """스트리밍으로 받은 일반 글자를 지우고, 같은 자리에 마크다운 서식으로 다시 그린다."""
        if getattr(self, "_turn", None):
            self._turn["reply"] = reply
        if not reply.strip():
            return
        self.chat_view.configure(state="normal")
        try:
            self.chat_view.delete("ans_start", "end-1c")
            self.chat_view.insert("end", "\n")
            self.md.render(reply.strip("\n"))
        except tk.TclError:  # 표시 위치를 잃은 경우(대화 지우기 등)에는 그대로 둔다
            pass
        self.chat_view.configure(state="disabled")
        self.chat_view.see("end")

    def _clear_waiting(self):
        ranges = self.chat_view.tag_ranges("waiting")
        if ranges:
            self.chat_view.configure(state="normal")
            self.chat_view.delete(ranges[0], ranges[-1])
            self.chat_view.configure(state="disabled")

    def _tick(self):
        t = getattr(self, "_turn", None)
        if not t:
            return
        t["frame"] = (t["frame"] + 1) % len(self.SPIN)
        elapsed = time.time() - t["start"]
        self.status.set(f"{self.SPIN[t['frame']]} {t['model']} · {t['msg']}… {elapsed:.0f}초")
        self._tick_job = self.root.after(120, self._tick)

    def _turn_end(self):
        """응답이 끝나면: 결과창에 완료(또는 실패) 표시, 상태줄에 결과, 창이 뒤에 있으면 작업 표시줄 깜빡임."""
        t = getattr(self, "_turn", None)
        if not t:
            return
        self._turn = None
        if getattr(self, "_tick_job", None):
            self.root.after_cancel(self._tick_job)
            self._tick_job = None
        self._clear_waiting()
        elapsed = time.time() - t["start"]
        self.send_btn.configure(text="보내기\n(Ctrl+Enter)")
        stamp = datetime.now().strftime("%H:%M:%S")
        if t["error"]:
            self._append(f"✗ 실패 · {elapsed:.1f}초 · {stamp}\n\n", "done_fail")
            self.status.set(f"✗ {t['model']} 요청이 실패했습니다 ({elapsed:.1f}초)")
        else:
            lead = "" if self.chat_view.get("end-2c") == "\n" else "\n"
            self._append(f"{lead}✓ 답변 완료 · {elapsed:.1f}초 · {stamp}  ", "done_ok")
            if t.get("reply"):
                btn = tk.Button(self.chat_view, text="📋 답변 복사", relief="flat", padx=4, pady=0,
                                cursor="hand2", font=("Malgun Gothic", 8), fg="#555", bg="#eeeeee",
                                command=lambda r=t["reply"]: self._copy(r, "답변을 복사했습니다."))
                self.chat_view.configure(state="normal")
                self.chat_view.window_create("end", window=btn)
                self.chat_view.configure(state="disabled")
            self._append("\n\n")
            self.status.set(f"✓ {t['model']} 답변 완료 ({elapsed:.1f}초)")
        self._notify_if_hidden()

    def _notify_if_hidden(self):
        """다른 창을 보고 있을 때는 작업 표시줄 아이콘을 깜빡여 완료를 알린다 (Windows)."""
        if self.root.focus_displayof() is not None or not sys.platform.startswith("win"):
            return
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            ctypes.windll.user32.FlashWindow(hwnd, True)
        except Exception:  # noqa: BLE001
            pass

    def pick_attachment(self):
        path = filedialog.askopenfilename(
            title="첨부할 파일 선택 (이미지 또는 음성)",
            filetypes=[("이미지·음성", "*.png *.jpg *.jpeg *.webp *.gif *.bmp " + " ".join("*" + e for e in xt.AUDIO_EXTS)),
                       ("이미지", "*.png *.jpg *.jpeg *.webp *.gif *.bmp"),
                       ("음성", " ".join("*" + e for e in xt.AUDIO_EXTS)), ("모든 파일", "*.*")])
        if path:
            self.attachment = path
            self.att_label.configure(text=f"첨부: {Path(path).name}", foreground="#1a5fb4")

    def clear_attachment(self):
        self.attachment = None
        self.att_label.configure(text="첨부 없음", foreground="gray")

    def _open_outputs(self):
        OUTPUT_DIR.mkdir(exist_ok=True)
        open_path(OUTPUT_DIR)

    def _font_step(self, step: int):
        self._set_font_size(self.chat_font.cget("size") + step)

    def _set_font_size(self, size: int):
        size = max(FONT_MIN, min(FONT_MAX, int(size)))
        self.chat_font.configure(size=size)
        self.chat_font_bold.configure(size=size)
        self.md_fonts.resize(size)
        self.font_label.configure(text=f"{size}pt")
        save_prefs(font_size=size)

    def _on_ctrl_wheel(self, event):
        self._font_step(1 if event.delta > 0 else -1)
        return "break"

    def _open_logs(self):
        LOG_DIR.mkdir(exist_ok=True)
        open_path(LOG_DIR)

    # -------------------------------------------------- 호출 횟수 표시
    def _update_usage_label(self):
        n = self.usage.today()
        text = f"오늘 호출 {n} / {DAILY_LIMIT}"
        remain = self._server_remaining()
        if remain is not None:
            text += f"  (서버 기준 남음 {remain})"
        if n >= DAILY_LIMIT:
            color = "#c01c28"
        elif n >= DAILY_LIMIT * 0.8:
            color = "#c64600"
        else:
            color = "#1a5fb4"
        self.usage_label.configure(text=text, fg=color)

    def _server_remaining(self):
        for k, v in self.server_limits.items():
            if "remaining" in k and "request" in k:
                return v
        for k, v in self.server_limits.items():
            if "remaining" in k:
                return v
        return None

    def _http_client(self) -> httpx.Client:
        """응답 헤더에 호출 한도 정보(x-ratelimit-*)가 오면 화면에 반영한다."""
        def hook(resp: httpx.Response):
            found = {k.lower(): v for k, v in resp.headers.items() if "ratelimit" in k.lower()}
            if found:
                self.events.put(("ratelimit", found))
        return httpx.Client(timeout=600, event_hooks={"response": [hook]})

    def _count_call(self):
        """추론 요청 1건 기록 (작업 스레드에서 호출)."""
        self.usage.add(1)
        self.events.put(("usage", None))

    # ------------------------------------------- 프롬프트 복사·재사용
    def _copy(self, text: str, msg: str = "프롬프트를 클립보드에 복사했습니다."):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.set(msg)

    def _reuse(self, text: str, model: str | None = None):
        self.input_box.delete("1.0", "end")
        self.input_box.insert("1.0", text)
        if model:
            self.model_var.set(model)
        self.input_box.focus_set()
        self.status.set("프롬프트를 입력창에 넣었습니다. 고쳐서 다시 보낼 수 있습니다.")

    def _remember_prompt(self, text: str):
        if text in self.prompt_history:
            self.prompt_history.remove(text)
        self.prompt_history.append(text)
        self.hist_pos = None

    def _history_step(self, step: int):
        if not self.prompt_history:
            return "break"
        if self.hist_pos is None:
            self.hist_pos = len(self.prompt_history)
        self.hist_pos = max(0, min(len(self.prompt_history), self.hist_pos + step))
        self.input_box.delete("1.0", "end")
        if self.hist_pos < len(self.prompt_history):
            self.input_box.insert("1.0", self.prompt_history[self.hist_pos])
        return "break"

    def show_prompt_history(self):
        entries = self.log.entries()
        win = tk.Toplevel(self.root)
        win.title("대화 기록 (프롬프트 + 답변)")
        win.geometry("900x620")
        win.transient(self.root)
        frm = ttk.Frame(win, padding=8)
        frm.pack(fill="both", expand=True)

        srow = ttk.Frame(frm)
        srow.pack(fill="x")
        ttk.Label(srow, text="검색 (프롬프트·답변·모델)").pack(side="left")
        q = tk.StringVar()
        ttk.Entry(srow, textvariable=q).pack(side="left", fill="x", expand=True, padx=6)

        btns = ttk.Frame(frm)
        btns.pack(side="bottom", fill="x", pady=(6, 0))

        pw = ttk.PanedWindow(frm, orient="vertical")
        pw.pack(fill="both", expand=True, pady=(6, 0))

        lst = ttk.Frame(pw)
        tv = ttk.Treeview(lst, columns=("time", "model", "prompt", "answer"), show="headings", selectmode="browse")
        for col, title, w, st in (("time", "시간", 130, False), ("model", "모델", 140, False),
                                  ("prompt", "프롬프트", 190, False), ("answer", "답변", 420, True)):
            tv.heading(col, text=title)
            tv.column(col, width=w, stretch=st)
        sb = ttk.Scrollbar(lst, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        tv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        pw.add(lst, weight=2)

        # 프롬프트 : 답변 = 1 : 3 (경계선을 끌어서 조절 가능)
        detail = ttk.PanedWindow(pw, orient="horizontal")
        texts = {}
        for name, weight in (("프롬프트", 1), ("답변", 3)):
            box = ttk.LabelFrame(detail, text=name)
            t = scrolledtext.ScrolledText(box, width=10, height=8, wrap="word",
                                          font=("Malgun Gothic", 10), state="disabled")
            t.pack(fill="both", expand=True)
            t.configure(font=self.chat_font)
            texts[name] = t
            detail.add(box, weight=weight)
        pw.add(detail, weight=3)
        # 처음 열 때 경계선을 1:3 위치로
        def place_sash():
            win.update_idletasks()
            detail.sashpos(0, max(160, detail.winfo_width() // 4))
        win.after(100, place_sash)

        def answer_of(e: dict) -> str:
            if e.get("response"):
                return e["response"]
            parts = []
            if e.get("files"):
                parts.append("생성된 파일:\n" + "\n".join(e["files"]))
            if e.get("error"):
                parts.append("오류: " + e["error"])
            return "\n\n".join(parts)

        def fill(*_):
            tv.delete(*tv.get_children())
            needle = q.get().strip().lower()
            for i, e in enumerate(entries):
                p, a = e.get("prompt", ""), answer_of(e)
                if needle and not any(needle in x.lower() for x in (p, a, e.get("model", ""))):
                    continue
                tv.insert("", "end", iid=str(i), values=(e.get("time", "").replace("T", " "), e.get("model", ""),
                                                         p.replace("\n", " ")[:150], a.replace("\n", " ")[:150]))
        q.trace_add("write", fill)

        def current():
            sel = tv.selection()
            return entries[int(sel[0])] if sel else None

        hist_md = MarkdownRenderer(texts["답변"], self.md_fonts,
                                   on_copy=lambda c: self._copy(c, "코드를 복사했습니다."))

        def show(name, value):
            t = texts[name]
            t.configure(state="normal")
            t.delete("1.0", "end")
            if name == "답변":
                hist_md.render(value)
            else:
                t.insert("1.0", value)
            t.configure(state="disabled")

        def on_select(_e=None):
            e = current() or {}
            show("프롬프트", e.get("prompt", ""))
            show("답변", answer_of(e) if e else "")

        def reuse(with_model: bool):
            e = current()
            if e:
                self._reuse(e["prompt"], e.get("model") if with_model else None)
                win.destroy()

        def copy(which: str):
            e = current()
            if not e:
                return
            text = e.get("prompt", "") if which == "prompt" else answer_of(e)
            self._copy(text)
            self.status.set("프롬프트를 복사했습니다." if which == "prompt" else "답변을 복사했습니다.")

        tv.bind("<<TreeviewSelect>>", on_select)
        tv.bind("<Double-1>", lambda _e: reuse(False))
        ttk.Button(btns, text="↩ 프롬프트 다시 쓰기", command=lambda: reuse(False)).pack(side="left")
        ttk.Button(btns, text="↩ 모델까지 함께", command=lambda: reuse(True)).pack(side="left", padx=4)
        ttk.Button(btns, text="📋 프롬프트 복사", command=lambda: copy("prompt")).pack(side="left")
        ttk.Button(btns, text="📋 답변 복사", command=lambda: copy("answer")).pack(side="left", padx=4)
        ttk.Button(btns, text="닫기", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="로그 폴더", command=self._open_logs).pack(side="right", padx=4)
        fill()
        if not entries:
            self.status.set("아직 저장된 대화 기록이 없습니다.")
        self._make_dialog(win)

    # -------------------------------------------------------- 결과물 표시
    def _show_media(self, path: Path, kind: str):
        self.chat_view.configure(state="normal")
        if kind == "image":
            photo = self._make_thumb(path)
            if photo is not None:
                self._img_refs.append(photo)
                self.chat_view.image_create("end", image=photo, padx=4, pady=4)
                self.chat_view.insert("end", "\n")
        elif kind == "audio":
            self.chat_view.insert("end", "🔊 음성이 생성되었습니다.\n", "assistant")
        else:
            self.chat_view.insert("end", "🎬 영상이 생성되었습니다.\n", "assistant")
        self.chat_view.insert("end", f"{path.name}  ", "info")
        bar = ttk.Frame(self.chat_view)
        ttk.Button(bar, text="▶ 재생" if kind in ("video", "audio") else "🔍 크게 보기",
                   command=lambda: open_path(path)).pack(side="left")
        ttk.Button(bar, text="💾 다른 이름으로 저장",
                   command=lambda: self._save_as(path)).pack(side="left", padx=4)
        ttk.Button(bar, text="📁 폴더 열기", command=lambda: open_path(path.parent)).pack(side="left")
        self.chat_view.window_create("end", window=bar)
        self.chat_view.insert("end", "\n\n")
        self.chat_view.configure(state="disabled")
        self.chat_view.see("end")

    def _make_thumb(self, path: Path, max_side: int = 420):
        try:
            if Image is not None:
                im = Image.open(path)
                im.thumbnail((max_side, max_side))
                return ImageTk.PhotoImage(im)
            photo = tk.PhotoImage(file=str(path))
            factor = max(1, max(photo.width(), photo.height()) // max_side + 1)
            return photo.subsample(factor, factor) if factor > 1 else photo
        except Exception:  # noqa: BLE001
            return None

    def _save_as(self, path: Path):
        dest = filedialog.asksaveasfilename(initialfile=path.name, defaultextension=path.suffix,
                                            filetypes=[(path.suffix.upper().lstrip("."), f"*{path.suffix}"),
                                                       ("모든 파일", "*.*")])
        if dest:
            Path(dest).write_bytes(path.read_bytes())
            self.status.set(f"저장했습니다: {dest}")

    # ------------------------------------------------------------ API 호출
    def _key_base(self):
        key = self.api_key.get().strip()
        if not key:
            messagebox.showwarning("API 키 필요", ".env / .env.local에 OPENHUB_API_KEY를 넣거나 키를 직접 입력하세요.")
            return None, None
        return key, self.base_url.get().strip().rstrip("/")

    def _client(self):
        key, base = self._key_base()
        return OpenAI(base_url=base, api_key=key, timeout=300) if key else None

    def load_models(self, auto: bool = False):
        if self.busy:
            return
        key = self.api_key.get().strip()
        if not key and not auto:
            self._key_base()  # 경고 표시
            return
        # /v1/models 는 공개 API라 자동 불러오기는 키가 없어도 시도한다
        client = OpenAI(base_url=self.base_url.get().strip().rstrip("/"), api_key=key or "none", timeout=30)
        self._set_busy(True, "모델 목록을 불러오는 중...")

        def work():
            try:
                ids = sorted((m.id for m in client.models.list().data), key=str.lower)
                self.events.put(("models", ids))
            except Exception as e:  # noqa: BLE001
                msg = f"모델 목록 조회 실패: {e}"
                self.events.put(("status", msg + "  ('모델 목록 불러오기'로 다시 시도)") if auto else ("error", msg))
            finally:
                self.events.put(("done", None))

        threading.Thread(target=work, daemon=True).start()

    def send(self):
        if self.busy:
            return
        text = self.input_box.get("1.0", "end").strip()
        model = self.model_var.get().strip()
        if not model:
            messagebox.showwarning("모델 선택", "먼저 모델을 선택하거나 입력하세요.")
            return
        t = model_info(model)[0]
        xmode = xt.mode_of(model, t)
        if not xmode and t not in CHAT_TYPES | {"image", "video"}:
            messagebox.showinfo("미지원 모델", f"{type_label(t)} 모델은 이 화면에서 대화/생성을 지원하지 않습니다.\nⓘ 버튼으로 설명을 확인하세요.")
            return
        if xmode == "stt":
            if not self.attachment or Path(self.attachment).suffix.lower() not in xt.AUDIO_EXTS:
                messagebox.showwarning("음성 파일 필요", f"{model} 모델은 음성 파일을 받아 적습니다.\n'📎 파일 첨부'로 음성 파일({', '.join(xt.AUDIO_EXTS)})을 골라 주세요.")
                return
            text = text or f"(음성 받아 적기: {Path(self.attachment).name})"
        if not text:
            return
        needs_image = model.lower() in ("qwen-image-edit", "wan2.2-i2v")
        if needs_image and not self.attachment:
            messagebox.showwarning("이미지 첨부 필요", f"{model} 모델은 기준 이미지를 첨부해야 합니다. '📎 파일 첨부'를 눌러 주세요.")
            return
        used = self.usage.today()
        if used >= DAILY_LIMIT and not messagebox.askyesno(
                "일일 호출 한도", f"오늘 이 프로그램에서 이미 {used}번 호출했습니다 (한도 {DAILY_LIMIT}건).\n그래도 보낼까요?"):
            return
        key, base = self._key_base()
        if not key:
            return

        self.input_box.delete("1.0", "end")
        self._remember_prompt(text)
        self._append_user(text, model)
        self._append(f"{model}: ", "assistant")
        self._turn_start(model, xmode or (t if t in ("image", "video") else "chat"))

        if xmode:
            target = self._work_extra
        elif t == "image":
            target = self._work_image
        elif t == "video":
            target = self._work_video
        else:
            target = self._work_chat
        # Tk 변수는 메인 스레드에서만 읽는다
        self._build_options()  # 혹시 모델 칸을 직접 고친 직후라도 맞는 설정을 쓰도록
        mopts = self._collect_options()
        self._opts = {"stream": self.stream_var.get(), "system": self.system_prompt.get().strip(),
                      "log": self.log_var.get(), "model": mopts}
        attachment = self.attachment
        rec = {"model": model, "type": t, "prompt": text}
        if mo.describe(mopts):
            rec["options"] = mo.describe(mopts)
        if xmode:
            rec["mode"] = xmode
            if xmode != "stt":
                attachment = None  # 음성 받아 적기 외에는 첨부를 쓰지 않는다
        if target is self._work_chat and mopts.get("web_search") and attachment:
            attachment = None  # 웹검색은 글만 보낸다
        if self._opts["system"] and target is self._work_chat:
            rec["system"] = self._opts["system"]
        if attachment:
            rec["attachment"] = attachment
        self._set_busy(True, f"{model} 처리 중...")
        threading.Thread(target=target, args=(key, base, model, text, attachment, rec), daemon=True).start()

    def _append_user(self, text: str, model: str):
        """사용자 메시지 + 복사/재사용 버튼."""
        self._append("나: ", "user")
        self._append(text + (f"  [📎 {Path(self.attachment).name}]" if self.attachment else "") + "  ")
        bar = tk.Frame(self.chat_view, bg=self.chat_view.cget("bg"))
        for label, cmd in (("📋 복사", lambda: self._copy(text)),
                           ("↩ 다시 쓰기", lambda: self._reuse(text, model))):
            tk.Button(bar, text=label, command=cmd, relief="flat", padx=4, pady=0, cursor="hand2",
                      font=("Malgun Gothic", 8), fg="#555", bg="#eeeeee").pack(side="left", padx=1)
        self.chat_view.configure(state="normal")
        self.chat_view.window_create("end", window=bar)
        self.chat_view.configure(state="disabled")
        self._append("\n\n")

    def _finish(self, rec: dict):
        """작업 스레드 끝: 로그 기록 요청 + 버튼 다시 켜기."""
        if self._opts.get("log"):
            self.events.put(("log", rec))
        self.events.put(("done", None))

    # -- 채팅
    def _work_chat(self, key, base, model, text, attachment, rec):
        opts = self._opts
        if attachment:
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": file_to_data_url(attachment)}}]
        else:
            content = text
        user_msg = {"role": "user", "content": content}
        payload = list(self.messages) + [user_msg]
        if opts["system"]:
            payload.insert(0, {"role": "system", "content": opts["system"]})
        mo_ = opts["model"]
        params = {k: mo_[k] for k in ("temperature", "top_p", "max_tokens") if k in mo_}
        reply = ""
        if mo_.get("web_search"):
            try:
                with self._http_client() as http:
                    http.headers.update({"Authorization": f"Bearer {key}"})
                    count = lambda n: [self._count_call() for _ in range(n)]  # noqa: E731
                    reply = xt.agent_chat(http, base, model, payload, params, count)
                rec["response"] = reply
                self.events.put(("reply", ({"role": "user", "content": text}, reply)))
            except Exception as e:  # noqa: BLE001
                rec["error"] = str(e)
                self.events.put(("chat_error", f"웹검색 실패: {e}"))
            finally:
                self._finish(rec)
            return
        client = OpenAI(base_url=base, api_key=key, http_client=self._http_client())
        try:
            self._count_call()
            if opts["stream"]:
                for chunk in client.chat.completions.create(model=model, messages=payload, stream=True, **params):
                    if chunk.choices and chunk.choices[0].delta.content:
                        piece = chunk.choices[0].delta.content
                        reply += piece
                        self.events.put(("chunk", piece))
            else:
                resp = client.chat.completions.create(model=model, messages=payload, **params)
                reply = resp.choices[0].message.content or ""
                self.events.put(("chunk", reply))
            rec["response"] = reply
            self.events.put(("reply", (user_msg, reply)))
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            if reply:
                rec["response"] = reply
            self.events.put(("chat_error", f"요청 실패: {e}"))
        finally:
            self._finish(rec)

    # -- 이미지
    def _work_image(self, key, base, model, text, attachment, rec):
        mopts = self._opts["model"]
        rec["size"] = mopts.get("size", "1024x1024")
        try:
            self.events.put(("chunk", "이미지를 만드는 중입니다...\n"))
            count = lambda n: [self._count_call() for _ in range(n)]  # noqa: E731
            with self._http_client() as http:
                http.headers.update({"Authorization": f"Bearer {key}"})
                ref = file_to_data_url(attachment) if attachment else None
                items, info = xt.image_generate(http, base, model, text, mopts, ref, count)
            rec.update(info)
            if info.get("prompt_en"):
                self.events.put(("chunk", f"(영문 번역: {info['prompt_en']})\n"))
            files = []
            for i, (kind, val) in enumerate(items):
                data = base64.b64decode(val) if kind == "b64" else self._download(val, key, base)
                path = self._save_output(data, "image", ".png", i)
                self.events.put(("media", (path, "image")))
                files.append(str(path))
            rec["files"] = files
            if not files:
                rec["error"] = "응답에 이미지가 없습니다."
                self.events.put(("chat_error", "응답에 이미지가 없습니다."))
            else:
                self.events.put(("status", f"이미지 {len(files)}개 저장: {OUTPUT_DIR}"))
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            self.events.put(("chat_error", f"이미지 생성 실패: {e}"))
        finally:
            self._finish(rec)

    # -- 영상 (작업 등록 → 폴링 → 다운로드)
    def _work_video(self, key, base, model, text, attachment, rec):
        headers = {"Authorization": f"Bearer {key}"}
        body = xt.video_body(model, text, self._opts["model"], file_to_data_url(attachment) if attachment else None)
        if "length" in body:
            rec["frames"] = body["length"]
        try:
            with self._http_client() as http:
                http.headers.update(headers)
                self._count_call()  # 작업 등록 1건만 센다 (상태 조회는 제외)
                r = http.post(f"{base}/videos/generations", json=body, timeout=120)
                r.raise_for_status()
                first = r.json()
                job = first.get("job_id") or first.get("id")
                if not job:
                    raise RuntimeError(f"job_id가 없는 응답: {json.dumps(first, ensure_ascii=False)[:500]}")
                rec["job_id"] = job
                self.events.put(("chunk", f"영상 작업을 등록했습니다 (job: {job}). 완료될 때까지 기다립니다...\n"))
                start, last_status = time.time(), None
                while True:
                    j = http.get(f"{base}/jobs/{job}", timeout=60).json()
                    status = str(j.get("status", "")).upper()
                    elapsed = int(time.time() - start)
                    self.events.put(("status", f"영상 생성 중... 상태 {status or '?'} · {elapsed}초 경과"))
                    if status != last_status:
                        self.events.put(("chunk", f"  · 상태: {status or '?'} ({elapsed}초)\n"))
                        last_status = status
                    if status in ("COMPLETED", "SUCCEEDED", "SUCCESS", "FAILED", "CANCELLED", "ERROR"):
                        break
                    if elapsed > 1800:
                        raise RuntimeError("30분이 지나도 완료되지 않아 기다리기를 멈췄습니다.")
                    time.sleep(3)
                rec["elapsed_sec"] = int(time.time() - start)
                if status not in ("COMPLETED", "SUCCEEDED", "SUCCESS"):
                    raise RuntimeError(f"작업 실패 ({status}): {json.dumps(j, ensure_ascii=False)[:800]}")

                files = []
                for i, (kind, val) in enumerate(find_media_refs(j)):
                    try:
                        if kind == "url":
                            data = self._download(val, key, base, http)
                        else:
                            data = base64.b64decode(val.split(",", 1)[-1])
                    except Exception:  # noqa: BLE001
                        continue
                    ext = guess_ext(data, ".mp4")
                    kind2 = "image" if ext in (".png", ".jpg", ".webp", ".gif") else "video"
                    path = self._save_output(data, kind2, ext, i)
                    self.events.put(("media", (path, kind2)))
                    files.append(str(path))
                rec["files"] = files
                if not files:
                    raw = json.dumps(j, ensure_ascii=False, indent=2)
                    rec["job_result"] = j
                    self.events.put(("chunk", "완료됐지만 결과 파일 위치를 찾지 못했습니다. 응답 원문:\n" + raw[:3000] + "\n"))
                else:
                    self.events.put(("status", f"영상 저장 완료: {OUTPUT_DIR}"))
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            self.events.put(("chat_error", f"영상 생성 실패: {e}"))
        finally:
            self._finish(rec)

    # -- 음성 / 임베딩 / 리랭크 / 개인정보
    def _work_extra(self, key, base, model, text, attachment, rec):
        mode = rec["mode"]
        count = lambda n: [self._count_call() for _ in range(n)]  # noqa: E731
        try:
            with self._http_client() as http:
                http.headers.update({"Authorization": f"Bearer {key}"})
                if mode == "tts":
                    speed = self._opts["model"].get("speed", 1.0)
                    rec["speed"] = speed
                    data = xt.tts(http, base, model, text, count, speed)
                    path = self._save_output(data, "audio", ".wav", 0)
                    rec["files"] = [str(path)]
                    self.events.put(("media", (path, "audio")))
                    self.events.put(("status", f"음성 저장 완료: {OUTPUT_DIR}"))
                    return
                if mode == "stt":
                    p = Path(attachment)
                    md, extra = xt.stt(http, base, model, p.name, p.read_bytes(),
                                       mimetypes.guess_type(p.name)[0] or "", count,
                                       self._opts["model"].get("language", ""))
                elif mode == "embed":
                    md, extra = xt.embed(http, base, model, text, count)
                elif mode == "rerank":
                    md, extra = xt.rerank(http, base, model, text, count, self._opts["model"].get("top_n"))
                elif mode == "moderate":
                    md, extra = xt.moderate(http, base, model, text, self._opts["model"].get("risk", "harm"), count)
                else:
                    md, extra = xt.pii(http, base, text, count)
                rec.update(extra)
                self.events.put(("answer", md))
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            self.events.put(("chat_error", f"{xt.MODES[mode][0]} 실패: {e}"))
        finally:
            self._finish(rec)

    def _download(self, url: str, key: str, base: str, http: httpx.Client | None = None) -> bytes:
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])
        if url.startswith("/"):  # 상대 경로 → API 호스트 기준
            host = httpx.URL(base)
            url = f"{host.scheme}://{host.netloc.decode()}{url}"
        # API 서버로 가는 요청에만 키를 붙인다 (외부 스토리지 URL에는 붙이지 않음)
        same_host = httpx.URL(url).host == httpx.URL(base).host
        headers = {"Authorization": f"Bearer {key}"} if same_host else {}
        r = httpx.get(url, headers=headers, timeout=300, follow_redirects=True)
        r.raise_for_status()
        return r.content

    def _save_output(self, data: bytes, kind: str, default_ext: str, idx: int) -> Path:
        OUTPUT_DIR.mkdir(exist_ok=True)
        ext = guess_ext(data, default_ext)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = OUTPUT_DIR / f"{kind}_{stamp}_{idx}{ext}"
        path.write_bytes(data)
        return path

    def clear_chat(self):
        if self.busy:
            return
        self.messages.clear()
        self._img_refs.clear()
        self.chat_view.configure(state="normal")
        self.chat_view.delete("1.0", "end")
        self.chat_view.configure(state="disabled")
        self.status.set("대화를 지웠습니다.")

    # ------------------------------------------------- 스레드 이벤트 처리
    def _poll_events(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "models":
                    self.all_models = data
                    self._refresh_model_list()
                    self.model_combo.configure(values=data)
                    if data and not self.model_var.get():
                        chatty = [m for m in data if model_info(m)[0] in ("chat", "code", "reason")]
                        pref = "qwen3-coder" if "qwen3-coder" in data else (chatty or data)[0]
                        self.model_var.set(pref)
                    self.status.set(f"모델 {len(data)}개를 불러왔습니다.")
                elif kind == "chunk":
                    self._clear_waiting()
                    self._append(data)
                elif kind == "reply":
                    user_msg, reply = data
                    self.messages.append(user_msg)
                    self.messages.append({"role": "assistant", "content": reply})
                    self._render_answer(reply)
                elif kind == "answer":
                    self._clear_waiting()
                    self._render_answer(data)
                elif kind == "media":
                    self._clear_waiting()
                    path, mkind = data
                    self._show_media(path, mkind)
                elif kind == "status":
                    if getattr(self, "_turn", None):  # 진행 중에는 움직이는 표시 옆 문구로
                        self._turn["msg"] = data.rstrip(".")
                    else:
                        self.status.set(data)
                elif kind == "usage":
                    self._update_usage_label()
                elif kind == "ratelimit":
                    self.server_limits.update(data)
                    self._update_usage_label()
                elif kind == "log":
                    try:
                        self.log.write(data)
                    except OSError as e:
                        self.status.set(f"로그 저장 실패: {e}")
                elif kind == "chat_error":
                    self._clear_waiting()
                    if getattr(self, "_turn", None):
                        self._turn["error"] = True
                    self._append(f"\n[{data}]\n", "error")
                    self.status.set(data)
                elif kind == "error":
                    self.status.set(data)
                    messagebox.showerror("오류", data)
                elif kind == "done":
                    self._set_busy(False)
                    self._turn_end()
        except queue.Empty:
            pass
        self.root.after(50, self._poll_events)


class Tooltip:
    """마우스를 올리면 잠깐 설명을 띄운다."""

    def __init__(self, widget, text: str):
        self.widget, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._hide()
        self.job = self.widget.after(450, self._show)

    def _show(self):
        if self.tip or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=360, background="#ffffe8",
                 relief="solid", borderwidth=1, font=("Malgun Gothic", 9), padx=6, pady=3).pack()

    def _hide(self, _e=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


def open_path_url(url: str):
    import webbrowser
    webbrowser.open(url)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    ChatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
