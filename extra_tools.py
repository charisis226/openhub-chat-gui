"""채팅·이미지·영상 외 모델(음성·임베딩·리랭커·개인정보) 호출 도우미.

데스크톱(openhub_chat_gui.py)과 웹(web_server.py)이 함께 쓴다.
각 함수는 결과를 마크다운 글로 돌려주므로 두 화면 모두 기존 마크다운 표시를 그대로 쓴다.
"""
from __future__ import annotations

import math
from typing import Callable

import httpx

MAX_EMBED_LINES = 32
MAX_RERANK_DOCS = 100

# 화면에 보여 줄 작업 이름과 입력 안내
MODES = {
    "tts": ("글 → 음성", "읽어 줄 글을 입력하세요."),
    "stt": ("음성 → 글", "음성 파일을 첨부하세요 (wav/mp3/flac/m4a, 25MB 이하)."),
    "embed": ("임베딩", "한 줄에 문장 하나씩 입력하세요. 두 줄 이상이면 서로 얼마나 비슷한지도 계산합니다."),
    "rerank": ("리랭크", "첫 줄은 질문, 둘째 줄부터는 순위를 매길 문서를 한 줄에 하나씩 입력하세요."),
    "pii": ("개인정보 찾기·가리기", "개인정보(이름·전화·메일 등)를 찾을 글을 입력하세요."),
}
# 받아 적기 언어 (화면 표시 이름 → API 값, "" = 자동 감지)
STT_LANGS = {"자동": "", "한국어": "ko", "영어": "en", "일본어": "ja", "중국어": "zh",
             "프랑스어": "fr", "독일어": "de", "스페인어": "es"}
SPEED_MIN, SPEED_MAX = 0.5, 2.0


def clamp_speed(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 1.0
    return round(min(SPEED_MAX, max(SPEED_MIN, v)), 2)


AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".aac", ".mp4")


def mode_of(model_id: str, model_type: str) -> str | None:
    """모델 → 작업 종류(tts/stt/embed/rerank/pii). 해당 없으면 None."""
    m = model_id.lower()
    if m.startswith("pii"):
        return "pii"
    if model_type == "audio":
        return "stt" if ("whisper" in m or "stt" in m or "asr" in m) else "tts"
    if model_type == "embed":
        return "embed"
    if model_type == "rerank":
        return "rerank"
    return None


def api_root(base: str) -> str:
    """https://host/v1 → https://host (리랭크는 /v1 밖에 있다)."""
    base = base.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _check(r: httpx.Response) -> httpx.Response:
    if r.status_code >= 400:
        detail = r.text[:500]
        raise RuntimeError(f"HTTP {r.status_code}: {detail}")
    return r


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _cell(s: str, n: int = 80) -> str:
    s = " ".join(s.split()).replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


# ------------------------------------------------------------------ 음성
def tts(http: httpx.Client, base: str, model: str, text: str, count: Callable[[int], None],
        speed: float = 1.0) -> bytes:
    count(1)
    r = _check(http.post(f"{base.rstrip('/')}/audio/speech",
                         json={"model": model, "input": text, "format": "wav", "speed": clamp_speed(speed)},
                         timeout=300))
    if not r.content:
        raise RuntimeError("응답에 음성이 없습니다.")
    return r.content


def stt(http: httpx.Client, base: str, model: str, filename: str, data: bytes, mime: str,
        count: Callable[[int], None], language: str = "") -> tuple[str, dict]:
    form = {"model": model, "response_format": "json"}
    if language:
        form["language"] = language
    count(1)
    r = _check(http.post(f"{base.rstrip('/')}/audio/transcriptions",
                         files={"file": (filename, data, mime or "application/octet-stream")},
                         data=form, timeout=900))
    j = r.json()
    text = (j.get("text") or "").strip()
    meta = j.get("gitc_stt") or {}
    dur = meta.get("duration_sec")
    lang_name = next((k for k, v in STT_LANGS.items() if v == language), language) if language else "자동"
    head = (f"**받아 적은 글** ({filename}" + (f" · {dur:.1f}초" if isinstance(dur, (int, float)) else "")
            + f" · 언어: {lang_name})")
    md = head + "\n\n" + (text if text else "_(알아들은 말이 없습니다)_")
    return md, {"response": text, "duration_sec": dur, "language": language or "auto"}


# ------------------------------------------------------------------ 임베딩
def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed(http: httpx.Client, base: str, model: str, text: str, count: Callable[[int], None]) -> tuple[str, dict]:
    items = _lines(text)
    if not items:
        raise ValueError("임베딩할 문장을 입력하세요.")
    if len(items) > MAX_EMBED_LINES:
        raise ValueError(f"한 번에 {MAX_EMBED_LINES}줄까지만 보낼 수 있습니다 (지금 {len(items)}줄).")
    count(1)
    r = _check(http.post(f"{base.rstrip('/')}/embeddings", json={"model": model, "input": items}, timeout=300))
    data = sorted(r.json().get("data") or [], key=lambda d: d.get("index", 0))
    vecs = [d.get("embedding") or [] for d in data]
    if len(vecs) != len(items):
        raise RuntimeError(f"보낸 문장 {len(items)}개와 받은 벡터 {len(vecs)}개가 다릅니다.")
    dim = len(vecs[0]) if vecs else 0
    out = [f"**임베딩 결과** · 문장 {len(items)}개 · 벡터 길이 {dim}", "",
           "| # | 문장 | 앞부분 값 |", "|---|---|---|"]
    for i, (s, v) in enumerate(zip(items, vecs), 1):
        head = ", ".join(f"{x:.4f}" for x in v[:4])
        out.append(f"| {i} | {_cell(s, 60)} | `[{head}, …]` |")
    if len(items) >= 2:
        pairs = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs.append((_cos(vecs[i], vecs[j]), i, j))
        pairs.sort(reverse=True)
        out += ["", "**서로 얼마나 비슷한가** (코사인 유사도, 1에 가까울수록 비슷함)", "",
                "| 순위 | 유사도 | 문장 A | 문장 B |", "|---|---|---|---|"]
        for rank, (c, i, j) in enumerate(pairs[:20], 1):
            out.append(f"| {rank} | {c:.4f} | {i + 1}. {_cell(items[i], 40)} | {j + 1}. {_cell(items[j], 40)} |")
        if len(pairs) > 20:
            out.append(f"\n_(전체 {len(pairs)}쌍 중 상위 20쌍만 표시)_")
    summary = {"dim": dim, "count": len(items)}
    return "\n".join(out), {"response": "\n".join(out), "embedding": summary}


# ------------------------------------------------------------------ 리랭크
def rerank(http: httpx.Client, base: str, model: str, text: str, count: Callable[[int], None]) -> tuple[str, dict]:
    items = _lines(text)
    if len(items) < 2:
        raise ValueError("첫 줄에 질문, 둘째 줄부터 문서를 한 줄에 하나씩 입력하세요 (문서 1개 이상).")
    query, docs = items[0], items[1:]
    if len(docs) > MAX_RERANK_DOCS:
        raise ValueError(f"문서는 {MAX_RERANK_DOCS}개까지만 보낼 수 있습니다 (지금 {len(docs)}개).")
    count(1)
    r = _check(http.post(f"{api_root(base)}/rerank",
                         json={"model": model, "query": query, "documents": docs}, timeout=300))
    results = r.json().get("results") or []
    results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
    out = [f"**리랭크 결과** · 질문: {_cell(query, 100)}", "",
           "| 순위 | 점수 | 원래 번호 | 문서 |", "|---|---|---|---|"]
    for rank, x in enumerate(results, 1):
        idx = x.get("index", 0)
        doc = docs[idx] if isinstance(idx, int) and 0 <= idx < len(docs) else str(x.get("document", ""))
        out.append(f"| {rank} | {x.get('relevance_score', 0):.4f} | {idx + 1} | {_cell(doc, 90)} |")
    md = "\n".join(out)
    return md, {"response": md}


# ------------------------------------------------------------------ 개인정보
def pii(http: httpx.Client, base: str, text: str, count: Callable[[int], None]) -> tuple[str, dict]:
    b = base.rstrip("/")
    count(1)
    found = _check(http.post(f"{b}/pii/detect", json={"text": text}, timeout=120)).json().get("results") or []
    count(1)
    masked = _check(http.post(f"{b}/pii/mask", json={"text": text}, timeout=120)).json().get("results")
    if not isinstance(masked, str):
        masked = str(masked)
    out = [f"**개인정보 찾기** · {len(found)}건 발견", ""]
    if found:
        out += ["| # | 종류 | 찾은 글 | 위치 |", "|---|---|---|---|"]
        for i, f in enumerate(found, 1):
            out.append(f"| {i} | {f.get('kind', '?')} | `{_cell(str(f.get('text', '')), 50).replace('`', '')}` "
                       f"| {f.get('start', '?')}–{f.get('end', '?')} |")
    else:
        out.append("_찾은 개인정보가 없습니다._")
    out += ["", "**가린 글**", "", "```text", masked, "```"]
    md = "\n".join(out)
    return md, {"response": md, "pii_count": len(found)}
