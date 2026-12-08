"""모델 종류별 설정 항목 (Hub Playground가 쓰는 옵션을 그대로 따름).

데스크톱·웹 화면은 option_fields()가 돌려주는 목록으로 설정 칸을 그리고,
보낼 때는 clean_options()로 값을 검사·정리한 뒤 API에 넘긴다.
값이 비어 있으면 그 옵션은 보내지 않는다(= 서버 기본값).
"""
from __future__ import annotations

# 영상 모델 규격 (Hub 카탈로그 video_spec 값)
VIDEO_SPECS = {
    "ltx-2": {"fps": 24, "max_seconds": 10, "max_frames": 241, "frame_align": 8,
              "sizes": ["1280x704", "1216x704", "768x512"], "gen_time_per_sec": 11.5},
    "wan2.2-t2v": {"fps": 16, "max_seconds": 10.1, "max_frames": 161, "frame_align": 4,
                   "sizes": ["832x480", "640x480", "480x832", "512x512"], "gen_time_per_sec": 72.7},
    "wan2.2-i2v": {"fps": 16, "max_seconds": 4, "max_frames": 65, "frame_align": 4,
                   "sizes": ["832x480", "640x480"], "gen_time_per_sec": 25},
}
DEFAULT_VIDEO_SPEC = VIDEO_SPECS["wan2.2-t2v"]
IMAGE_SIZES = ["1024x1024", "768x768", "512x512", "1024x768", "768x1024", "1280x720"]
RISKS = [("harm", "유해·위험"), ("violence", "폭력"), ("jailbreak", "탈옥·주입"),
         ("sexual_content", "성적 콘텐츠"), ("social_bias", "혐오·편견")]
STT_LANG_CHOICES = [("", "자동"), ("ko", "한국어"), ("en", "영어"), ("ja", "일본어"), ("zh", "중국어"),
                    ("fr", "프랑스어"), ("de", "독일어"), ("es", "스페인어")]
VIDEO_NEG_DEFAULT = "blurry, low quality, distorted, static, watermark, text"


def video_spec(model_id: str) -> dict:
    return VIDEO_SPECS.get(model_id.lower(), DEFAULT_VIDEO_SPEC)


def seconds_to_frames(seconds: float, spec: dict) -> int:
    """초 → 유효 프레임 수(align*k+1). Hub Playground와 같은 규칙."""
    s = max(0.1, min(float(seconds), spec["max_seconds"]))
    align = max(1, int(spec["frame_align"]))
    frames = round(s * spec["fps"])
    k = max(0, round((frames - 1) / align))
    frames = max(align + 1, min(k * align + 1, spec["max_frames"]))
    return ((frames - 1) // align) * align + 1


def _f(key, label, kind, default=None, **kw):
    d = {"key": key, "label": label, "kind": kind, "default": default}
    d.update(kw)
    return d


def option_fields(model_id: str, model_type: str, mode: str) -> list[dict]:
    """모델에 맞는 설정 칸 목록.
    kind: number(소수) · int(정수) · choice(choices=[[값, 표시]]) · text · bool
    default=None 이면 비어 있는 칸(= 서버 기본값)."""
    m = model_id.lower()
    if mode == "chat":
        fields = [
            _f("temperature", "온도", "number", None, min=0, max=2, step=0.1, width=5,
               hint="0에 가까울수록 일정한 답, 높을수록 다양한 답 (0~2). 비우면 서버 기본값."),
            _f("top_p", "Top P", "number", None, min=0.01, max=1, step=0.05, width=5,
               hint="확률이 높은 낱말 중 이 비율 안에서만 고릅니다 (0.01~1). 비우면 서버 기본값."),
            _f("max_tokens", "최대 길이", "int", None, min=1, max=32768, step=256, width=6,
               hint="답변 최대 토큰 수. 너무 작으면 답이 중간에 끊깁니다. 비우면 서버 기본값."),
        ]
        if model_type != "code":
            fields.append(_f("web_search", "🔍 웹검색", "bool", False,
                             hint="웹을 검색해 답합니다 (Hub 웹검색 에이전트). 켜면 스트리밍 없이 한 번에 답이 오고, 이미지 첨부는 쓰지 않습니다."))
        return fields
    if mode == "image":
        edit = "edit" in m
        fields = [
            _f("size", "크기", "choice", "1024x1024", choices=[[s, s] for s in IMAGE_SIZES], width=10,
               hint="만들 이미지 크기."),
            _f("steps", "단계", "int", None, min=1, max=50, step=1, width=4,
               hint="많을수록 느리지만 세밀해집니다 (1~50, Hub 기본 20). 비우면 서버 기본값."),
        ]
        if not edit:
            fields.append(_f("negative_prompt", "제외할 요소", "text", "", width=18,
                             hint="그림에 넣지 않을 것 (영어 권장, 예: blurry, text). 비우면 보내지 않습니다."))
        fields.append(_f("translate", "한글→영문", "bool", False,
                         hint="한글 프롬프트를 영어로 바꿔서 보냅니다 (exaone-4.0-32b 사용, 호출 +1건). 이미지 모델은 영어를 더 잘 알아듣습니다."))
        return fields
    if mode == "video":
        spec = video_spec(m)
        return [
            _f("size", "크기", "choice", "", choices=[["", "기본"]] + [[s, s] for s in spec["sizes"]], width=10,
               hint="영상 해상도 (모델이 지원하는 크기만)."),
            _f("seconds", "길이(초)", "number", None, min=0.5, max=spec["max_seconds"], step=0.5, width=5,
               hint=f"영상 길이, 최대 {spec['max_seconds']:g}초. 1초 만드는 데 약 {spec['gen_time_per_sec']:g}초 걸립니다. 비우면 서버 기본값."),
            _f("steps", "단계", "int", None, min=1, max=40, step=1, width=4,
               hint="많을수록 느리지만 세밀해집니다 (1~40, Hub 기본 20). 비우면 서버 기본값."),
            _f("seed", "시드", "int", None, min=-1, max=2**31 - 1, step=1, width=8,
               hint="같은 시드·같은 프롬프트면 비슷한 결과가 나옵니다. -1 또는 비우면 무작위."),
            _f("negative_prompt", "제외할 요소", "text", VIDEO_NEG_DEFAULT, width=18,
               hint="영상에 넣지 않을 것 (영어 권장). 비우면 보내지 않습니다."),
        ]
    if mode == "tts":
        return [_f("speed", "음성 속도", "number", 1.0, min=0.5, max=2.0, step=0.1, width=5,
                   hint="0.5(느리게) ~ 2.0(빠르게). 목소리(화자)는 고를 수 없습니다.")]
    if mode == "stt":
        return [_f("language", "받아 적기 언어", "choice", "", choices=[list(c) for c in STT_LANG_CHOICES], width=8,
                   hint="자동이면 말한 언어를 알아서 판단합니다. 다른 언어를 고르면 그 언어로 옮겨 적습니다.")]
    if mode == "rerank":
        return [_f("top_n", "상위 N", "int", None, min=1, max=100, step=1, width=4,
                   hint="점수가 높은 몇 개만 보여 줄지. 비우면 전부.")]
    if mode == "moderate":
        return [_f("risk", "검사 기준", "choice", "harm", choices=[[k, f"{v} ({k})"] for k, v in RISKS], width=18,
                   hint="어떤 위험을 기준으로 판정할지 고릅니다.")]
    return []


def clean_options(fields: list[dict], raw: dict | None) -> dict:
    """화면에서 받은 값 검사·정리. 빈 값·잘못된 값은 빼고(서버 기본값), 범위 밖 숫자는 가장 가까운 값으로."""
    raw = raw or {}
    out = {}
    for f in fields:
        k, kind = f["key"], f["kind"]
        v = raw.get(k, f["default"])
        if kind == "bool":
            out[k] = v is True or str(v).lower() in ("1", "true", "on", "yes")
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if kind in ("number", "int"):
            try:
                n = float(v)
            except (TypeError, ValueError):
                continue
            if n != n:  # NaN
                continue
            n = min(f.get("max", n), max(f.get("min", n), n))
            out[k] = int(round(n)) if kind == "int" else round(n, 3)
        elif kind == "choice":
            valid = [c[0] for c in f.get("choices", [])]
            if str(v) in valid and str(v) != "":
                out[k] = str(v)
            elif str(v) and not valid:
                out[k] = str(v)
        else:
            out[k] = str(v).strip()[:2000]
    return out


def describe(opts: dict) -> str:
    """기록용 짧은 설명. 예: '온도 0.2 · 최대 길이 512'"""
    names = {"temperature": "온도", "top_p": "Top P", "max_tokens": "최대 길이", "web_search": "웹검색",
             "size": "크기", "steps": "단계", "negative_prompt": "제외", "translate": "한글→영문",
             "seconds": "길이", "seed": "시드", "speed": "속도", "language": "언어", "top_n": "상위",
             "risk": "기준"}
    parts = []
    for k, v in opts.items():
        if v is False or v in ("", None):
            continue
        parts.append(names.get(k, k) + ("" if v is True else f" {v}"))
    return " · ".join(parts)
