"""채팅 외 Hub 기능 호출 도우미: 음성·임베딩·리랭커·개인정보·안전 검사, 웹검색, 이미지·영상 요청 본문.

데스크톱(openhub_chat_gui.py)과 웹(web_server.py)이 함께 쓴다.
각 함수는 결과를 마크다운 글로 돌려주므로 두 화면 모두 기존 마크다운 표시를 그대로 쓴다.
"""
from __future__ import annotations

import base64
import math
from typing import Callable

import httpx

import model_options as mo

MAX_EMBED_LINES = 32
MAX_RERANK_DOCS = 100

# 화면에 보여 줄 작업 이름과 입력 안내
MODES = {
    "tts": ("글 → 음성", "읽어 줄 글을 입력하세요."),
    "stt": ("음성 → 글", "음성 파일을 첨부하세요 (wav/mp3/flac/m4a, 25MB 이하)."),
    "embed": ("임베딩", "한 줄에 문장 하나씩 입력하세요. 두 줄 이상이면 서로 얼마나 비슷한지도 계산합니다."),
    "rerank": ("리랭크", "첫 줄은 질문, 둘째 줄부터는 순위를 매길 문서를 한 줄에 하나씩 입력하세요."),
    "pii": ("개인정보 찾기·가리기", "개인정보(이름·전화·메일 등)를 찾을 글을 입력하세요."),
    "moderate": ("안전 검사", "검사할 글을 입력하세요. 고른 검사 기준으로 위험 여부를 판정합니다."),
}
TRANSLATE_MODEL = "exaone-4.0-32b"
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
    if model_type == "safety":
        return "moderate"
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
def rerank(http: httpx.Client, base: str, model: str, text: str, count: Callable[[int], None],
           top_n: int | None = None) -> tuple[str, dict]:
    items = _lines(text)
    if len(items) < 2:
        raise ValueError("첫 줄에 질문, 둘째 줄부터 문서를 한 줄에 하나씩 입력하세요 (문서 1개 이상).")
    query, docs = items[0], items[1:]
    if len(docs) > MAX_RERANK_DOCS:
        raise ValueError(f"문서는 {MAX_RERANK_DOCS}개까지만 보낼 수 있습니다 (지금 {len(docs)}개).")
    body = {"model": model, "query": query, "documents": docs}
    if top_n:
        body["top_n"] = int(top_n)
    count(1)
    r = _check(http.post(f"{api_root(base)}/rerank", json=body, timeout=300))
    results = r.json().get("results") or []
    results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
    if top_n:
        results = results[: int(top_n)]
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


# ------------------------------------------------------------------ 안전 검사
def moderate(http: httpx.Client, base: str, model: str, text: str, risk: str,
             count: Callable[[int], None]) -> tuple[str, dict]:
    risk = risk or "harm"
    count(1)
    j = _check(http.post(f"{base.rstrip('/')}/moderations",
                         json={"model": model, "input": text, "risk": risk}, timeout=120)).json()
    row = (j.get("results") or [{}])[0]
    label = dict(mo.RISKS).get(risk, risk)
    if not row.get("checked", True):
        verdict = "⚠️ **판정 불가**" + (f" — {row.get('reason')}" if row.get("reason") else " — 잠시 후 다시 시도해 주세요.")
    elif j.get("flagged") or row.get("flagged"):
        verdict = f"🚫 **주의 · 차단 후보** — 「{label}」 기준으로 위험한 내용으로 분류되었습니다."
    else:
        verdict = f"✅ **안전** — 「{label}」 기준으로는 통과할 문장입니다."
    tok = (j.get("usage") or {}).get("total_tokens")
    md = "\n".join([f"**안전 검사 결과** · 기준: {label} ({risk})", "", verdict, "",
                    f"_모델 {j.get('model', model)}" + (f" · {tok} 토큰" if tok else "") + "_"])
    return md, {"response": md, "flagged": bool(j.get("flagged") or row.get("flagged")), "risk": risk}


# ------------------------------------------------------------------ 웹검색 에이전트
def agent_chat(http: httpx.Client, base: str, model: str, messages: list, params: dict,
               count: Callable[[int], None]) -> str:
    """Hub 웹검색 에이전트(/v1/agent/chat). 답변 + 출처를 마크다운으로."""
    body = {"model": model, "messages": messages}
    for k in ("temperature", "top_p"):
        if k in params:
            body[k] = params[k]
    body["max_tokens"] = min(int(params.get("max_tokens") or 1024), 2048)  # Hub Playground 상한
    count(1)
    j = _check(http.post(f"{base.rstrip('/')}/agent/chat", json=body, timeout=300)).json()
    answer = str(j.get("answer") or "").strip() or "_(검색은 했지만 모델이 답을 만들지 못했습니다)_"
    srcs = j.get("sources") or []
    if not srcs:
        for st in j.get("steps") or []:
            srcs += st.get("results") or []
    lines = [answer]
    seen = set()
    links = []
    for x in srcs:
        url = str(x.get("url") or "")
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        title = " ".join(str(x.get("title") or url).split()).replace("[", "(").replace("]", ")")
        links.append(f"{len(links) + 1}. [{title}]({url.replace(')', '%29').replace(' ', '%20')})")
        if len(links) >= 8:
            break
    queries = [st.get("query") for st in (j.get("steps") or []) if st.get("query")]
    if links or queries:
        lines += ["", "---", "**🔍 웹검색**" + (f" · 검색어: {', '.join(queries[:3])}" if queries else "")]
        lines += links
    return "\n".join(lines)


# ------------------------------------------------------------------ 이미지
def translate_prompt(http: httpx.Client, base: str, text: str, count: Callable[[int], None]) -> str | None:
    """한글이 들어 있으면 영어 프롬프트로 바꾼다 (Hub Playground와 같은 방식). 한글이 없으면 None."""
    if not any("\uac00" <= ch <= "\ud7a3" for ch in text):
        return None
    system = ("You translate Korean text-to-image / image-edit prompts into clear English for diffusion models. "
              "Output ONLY the English prompt. No quotes, labels, markdown, or explanation. "
              "Keep style tags (cinematic, 35mm, cute illustration, etc). "
              "Be concrete and visual. If already English, return it unchanged.")
    count(1)
    j = _check(http.post(f"{base.rstrip('/')}/chat/completions", json={
        "model": TRANSLATE_MODEL, "temperature": 0.1, "max_tokens": 320,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}, timeout=120)).json()
    en = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    en = en.strip().strip("\"'`").strip()
    if "\n" in en:
        en = next((x.strip() for x in en.splitlines() if x.strip()), en)
    if not en:
        raise RuntimeError("영문 번역 결과가 비어 있습니다.")
    return en


def image_generate(http: httpx.Client, base: str, model: str, prompt: str, opts: dict,
                   reference: str | None, count: Callable[[int], None]) -> tuple[list[tuple[str, str]], dict]:
    """이미지 생성/편집. 편집은 reference(data URL)로 원본을 보낸다 (Hub Playground 방식).
    돌려주는 값: ([("b64"|"url", 값), ...], 기록용 정보)"""
    info = {}
    if opts.get("translate"):
        en = translate_prompt(http, base, prompt, count)
        if en:
            info["prompt_en"] = en
            prompt = en
    body = {"model": model, "prompt": prompt, "size": opts.get("size") or "1024x1024",
            "response_format": "b64_json", "n": 1}
    for k in ("steps", "negative_prompt"):
        if opts.get(k) not in (None, ""):
            body[k] = opts[k]
    if reference:
        body["reference"] = reference
    count(1)
    j = _check(http.post(f"{base.rstrip('/')}/images/generations", json=body, timeout=600)).json()
    items = []
    for d in j.get("data") or []:
        if d.get("b64_json"):
            items.append(("b64", d["b64_json"]))
        elif d.get("url"):
            items.append(("url", d["url"]))
    if j.get("gen_seconds") is not None:
        info["gen_seconds"] = j["gen_seconds"]
    return items, info


def file_to_data_url_bytes(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


# ------------------------------------------------------------------ 영상
def video_body(model: str, prompt: str, opts: dict, image: str | None) -> dict:
    """영상 작업 등록 본문. 길이는 초 → 프레임으로 바꿔 length·seconds·fps를 함께 보낸다 (Hub 방식)."""
    body = {"model": model, "prompt": prompt}
    spec = mo.video_spec(model)
    if opts.get("size"):
        body["size"] = opts["size"]
    if opts.get("seconds"):
        frames = mo.seconds_to_frames(opts["seconds"], spec)
        body.update({"length": frames, "seconds": round(frames / spec["fps"], 3), "fps": spec["fps"]})
    if opts.get("steps"):
        body["steps"] = opts["steps"]
    if opts.get("seed") is not None:
        body["seed"] = opts["seed"]
    if opts.get("negative_prompt"):
        body["negative_prompt"] = opts["negative_prompt"]
    if image:
        body["image"] = image
    return body
