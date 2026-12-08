"""Open AI Service Hub 웹 버전 - 로컬 서버.

실행:  python web_server.py            → 브라우저가 http://127.0.0.1:8780 를 엽니다
옵션:  python web_server.py --port 9000 --no-browser

- API 키는 서버(이 PC)에서만 다룹니다: .env.local → .env → 환경변수 순서로 읽고, 브라우저로 보내지 않습니다.
- 데스크톱 프로그램(openhub_chat_gui.py)과 모델 카탈로그·호출 횟수(usage.json)·대화 기록(logs/)·결과물(outputs/)을 함께 씁니다.
- 이 PC 안에서만 접속되도록 127.0.0.1 에만 엽니다.
"""

import argparse
import base64
import json
import mimetypes
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from openai import OpenAI

import extra_tools as xt
import model_options as mo
import openhub_chat_gui as core

WEB_DIR = core.APP_DIR / "web"
usage = core.UsageCounter(core.USAGE_FILE)
log = core.ConversationLog(core.LOG_DIR)
server_limits: dict = {}
jobs: dict = {}  # job_id → {model, prompt, log, start, ...}
jobs_lock = threading.Lock()


# ---------------------------------------------------------------- 공통
def settings(override_key: str = ""):
    key, base, src = core.load_settings()  # 매 요청마다 읽어서 .env 수정이 바로 반영됨
    if override_key:
        key, src = override_key, "화면에서 입력한 키"
    return key, base.rstrip("/"), src


def http_client(timeout=600) -> httpx.Client:
    def hook(resp: httpx.Response):
        found = {k.lower(): v for k, v in resp.headers.items() if "ratelimit" in k.lower()}
        if found:
            server_limits.update(found)
    return httpx.Client(timeout=timeout, event_hooks={"response": [hook]})


def server_remaining():
    for k, v in server_limits.items():
        if "remaining" in k:
            return v
    return None


def usage_info():
    return {"used": usage.today(), "limit": core.DAILY_LIMIT, "serverRemaining": server_remaining()}


def data_url_to_bytes(url: str) -> tuple[bytes, str]:
    head, b64 = url.split(",", 1)
    mime = head[5:].split(";")[0] or "image/png"
    return base64.b64decode(b64), mime


def file_entry(path: Path, kind: str) -> dict:
    name = path.name
    return {"name": name, "kind": kind, "url": f"/outputs/{quote(name)}",
            "download": f"/outputs/{quote(name)}?download=1"}


def download(url: str, key: str, base: str, http: httpx.Client) -> bytes:
    if url.startswith("data:"):
        return data_url_to_bytes(url)[0]
    if url.startswith("/"):
        b = httpx.URL(base)
        url = f"{b.scheme}://{b.netloc.decode()}{url}"
    same_host = httpx.URL(url).host == httpx.URL(base).host
    r = http.get(url, headers={"Authorization": f"Bearer {key}"} if same_host else {},
                 timeout=300, follow_redirects=True)
    r.raise_for_status()
    return r.content


def save_output(data: bytes, kind: str, default_ext: str, idx: int) -> Path:
    core.OUTPUT_DIR.mkdir(exist_ok=True)
    ext = core.guess_ext(data, default_ext)
    path = core.OUTPUT_DIR / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{idx}{ext}"
    path.write_bytes(data)
    return path


def write_log(enabled: bool, rec: dict):
    if enabled:
        try:
            log.write(rec)
        except OSError:
            pass


def model_mode(model: str) -> tuple[str, str]:
    t = core.model_info(model)[0]
    xmode = xt.mode_of(model, t)
    if xmode:
        return t, xmode
    if t in ("image", "video"):
        return t, t
    return t, ("chat" if t in core.CHAT_TYPES else "none")


def model_opts(model: str, d: dict) -> dict:
    """브라우저가 보낸 설정 값을 그 모델의 설정 칸 기준으로 검사·정리."""
    t, mode = model_mode(model)
    return mo.clean_options(mo.option_fields(model, t, mode), d.get("options") or {})


def with_opts(rec: dict, opts: dict) -> dict:
    if mo.describe(opts):
        rec["options"] = mo.describe(opts)
    return rec


# ---------------------------------------------------------------- 요청 처리
class Handler(BaseHTTPRequestHandler):
    server_version = "OpenHubWeb/1.0"

    def log_message(self, fmt, *args):  # 콘솔 로그 간단히 (프롬프트·키는 찍지 않음)
        print(f"[{time.strftime('%H:%M:%S')}] {self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}")

    # -- 응답 도우미
    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, download_name: str | None = None):
        if not path.is_file():
            return self.send_json({"error": "파일이 없습니다."}, 404)
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download_name)}")
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def key_base(self):
        key, base, _ = settings(self.headers.get("X-API-Key", "").strip())
        return key, base

    def allowed_hosts(self) -> set[str]:
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def check_request(self) -> bool:
        """모든 요청(GET 포함)에서 확인한다.
        - Host: 127.0.0.1/localhost 로 들어온 요청만 받는다. 다른 도메인 이름을 127.0.0.1로 돌려
          붙는 공격(DNS 리바인딩)에서는 Host가 그 도메인이 되므로 여기서 막힌다.
        - Origin: 있으면 같은 주소(http://127.0.0.1:포트 / http://localhost:포트)여야 한다.
          다른 웹사이트가 몰래 보내는 요청을 막는다."""
        hosts = self.allowed_hosts()
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in hosts:
            self.send_json({"error": "허용되지 않은 주소로 접속했습니다. http://127.0.0.1 로 접속하세요."}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            o = urlparse(origin.strip().lower())
            if o.scheme != "http" or o.netloc not in hosts:
                self.send_json({"error": "허용되지 않은 출처입니다."}, 403)
                return False
        return True

    # -- GET
    def do_GET(self):
        if not self.check_request():
            return
        url = urlparse(self.path)
        p, qs = url.path, parse_qs(url.query)
        if p in ("/", "/index.html"):
            return self.send_file(WEB_DIR / "index.html")
        if p.startswith("/static/"):
            target = (WEB_DIR / unquote(p[len("/static/"):])).resolve()
            if WEB_DIR.resolve() not in target.parents:
                return self.send_json({"error": "잘못된 경로"}, 400)
            return self.send_file(target)
        if p.startswith("/outputs/"):
            name = Path(unquote(p[len("/outputs/"):])).name  # 폴더 이동 차단
            return self.send_file(core.OUTPUT_DIR / name, name if "download" in qs else None)
        if p == "/api/config":
            key, base, src = settings()
            return self.send_json({"hasKey": bool(key), "keySource": src, "baseUrl": base,
                                   "catalogUrl": core.CATALOG_URL, "types": {k: list(v) for k, v in core.TYPES.items()},
                                   **usage_info()})
        if p == "/api/usage":
            return self.send_json(usage_info())
        if p == "/api/models":
            return self.models()
        if p == "/api/history":
            limit = int(qs.get("limit", ["1000"])[0])
            return self.send_json({"entries": log.entries(limit)})
        if p.startswith("/api/video/"):
            return self.video_poll(p.rsplit("/", 1)[-1])
        self.send_json({"error": "없는 주소입니다."}, 404)

    # -- POST
    def do_POST(self):
        if not self.check_request():
            return
        p = urlparse(self.path).path
        try:
            data = self.body()
        except ValueError:
            return self.send_json({"error": "JSON 형식이 아닙니다."}, 400)
        if p == "/api/chat":
            return self.chat(data)
        if p == "/api/image":
            return self.image(data)
        if p == "/api/video":
            return self.video_start(data)
        if p == "/api/extra":
            return self.extra(data)
        self.send_json({"error": "없는 주소입니다."}, 404)

    # ------------------------------------------------------------ 모델
    def models(self):
        key, base = self.key_base()
        try:
            client = OpenAI(base_url=base, api_key=key or "none", timeout=30)
            ids = sorted((m.id for m in client.models.list().data), key=str.lower)
        except Exception as e:  # noqa: BLE001
            return self.send_json({"error": f"모델 목록 조회 실패: {e}"}, 502)
        out = []
        for m in ids:
            t, name, provider, desc, note = core.model_info(m)
            icon, tname = core.TYPES.get(t, core.TYPES["other"])
            xmode = xt.mode_of(m, t)
            _t, mode = model_mode(m)
            out.append({"id": m, "type": t, "icon": icon, "typeName": tname, "name": name,
                        "provider": provider, "desc": desc, "note": note,
                        "needsImage": m.lower() in ("qwen-image-edit", "wan2.2-i2v"),
                        "mode": mode,
                        "options": mo.option_fields(m, t, mode),
                        "modeName": xt.MODES[xmode][0] if xmode else "",
                        "hint": xt.MODES[xmode][1] if xmode else ""})
        self.send_json({"models": out})

    # ------------------------------------------------------------ 채팅 (NDJSON 스트림)
    def chat(self, d: dict):
        key, base = self.key_base()
        if not key:
            return self.send_json({"error": "API 키가 없습니다. .env / .env.local에 OPENHUB_API_KEY를 넣어 주세요."}, 400)
        model, prompt = d.get("model", ""), d.get("prompt", "")
        system, att = (d.get("system") or "").strip(), d.get("attachment")
        content = ([{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": att["dataUrl"]}}]
                   if att else prompt)
        payload = list(d.get("history") or []) + [{"role": "user", "content": content}]
        if system:
            payload.insert(0, {"role": "system", "content": system})
        opts = model_opts(model, d)
        params = {k: opts[k] for k in ("temperature", "top_p", "max_tokens") if k in opts}
        if opts.get("web_search") and att:
            att = None  # 웹검색은 글만 보낸다
            payload[-1] = {"role": "user", "content": prompt}
        rec = with_opts({"model": model, "type": core.model_info(model)[0], "prompt": prompt, "source": "web"}, opts)
        if system:
            rec["system"] = system
        if att:
            rec["attachment"] = att.get("name", "")

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        reply = ""
        try:
            if opts.get("web_search"):
                with http_client() as http:
                    http.headers.update({"Authorization": f"Bearer {key}"})
                    emit({"t": "usage", **usage_info()})
                    reply = xt.agent_chat(http, base, model, payload, params, usage.add)
                emit({"t": "chunk", "v": reply})
                rec["response"] = reply
                emit({"t": "done", **usage_info()})
                return
            client = OpenAI(base_url=base, api_key=key, http_client=http_client())
            usage.add(1)
            emit({"t": "usage", **usage_info()})
            if d.get("stream", True):
                for chunk in client.chat.completions.create(model=model, messages=payload, stream=True, **params):
                    if chunk.choices and chunk.choices[0].delta.content:
                        piece = chunk.choices[0].delta.content
                        reply += piece
                        emit({"t": "chunk", "v": piece})
            else:
                resp = client.chat.completions.create(model=model, messages=payload, **params)
                reply = resp.choices[0].message.content or ""
                emit({"t": "chunk", "v": reply})
            rec["response"] = reply
            emit({"t": "done", **usage_info()})
        except (BrokenPipeError, ConnectionResetError):
            rec["error"] = "브라우저 연결이 끊겼습니다."
            rec["response"] = reply
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            if reply:
                rec["response"] = reply
            try:
                emit({"t": "error", "v": f"요청 실패: {e}"})
            except OSError:
                pass
        finally:
            write_log(d.get("log", True), rec)

    # ------------------------------------------------------------ 이미지
    def image(self, d: dict):
        key, base = self.key_base()
        if not key:
            return self.send_json({"error": "API 키가 없습니다."}, 400)
        model, prompt = d.get("model", ""), d.get("prompt", "")
        att = d.get("attachment")
        opts = model_opts(model, d)
        rec = with_opts({"model": model, "type": "image", "prompt": prompt,
                         "size": opts.get("size", "1024x1024"), "source": "web"}, opts)
        if att:
            rec["attachment"] = att.get("name", "")
        try:
            with http_client() as http:
                http.headers.update({"Authorization": f"Bearer {key}"})
                items, info = xt.image_generate(http, base, model, prompt, opts,
                                                att["dataUrl"] if att else None, usage.add)
                rec.update(info)
                files = []
                for i, (kind, val) in enumerate(items):
                    data = base64.b64decode(val) if kind == "b64" else download(val, key, base, http)
                    files.append(save_output(data, "image", ".png", i))
            rec["files"] = [str(f) for f in files]
            if not files:
                raise RuntimeError("응답에 이미지가 없습니다.")
            self.send_json({"files": [file_entry(f, "image") for f in files], "promptEn": info.get("prompt_en"),
                            **usage_info()})
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            self.send_json({"error": f"이미지 생성 실패: {e}", **usage_info()}, 502)
        finally:
            write_log(d.get("log", True), rec)

    # ------------------------------------------------------------ 음성 / 임베딩 / 리랭크 / 개인정보
    def extra(self, d: dict):
        key, base = self.key_base()
        if not key:
            return self.send_json({"error": "API 키가 없습니다."}, 400)
        model, prompt, att = d.get("model", ""), (d.get("prompt") or "").strip(), d.get("attachment")
        mode = xt.mode_of(model, core.model_info(model)[0])
        opts = model_opts(model, d)
        if not mode:
            return self.send_json({"error": "이 모델은 음성·임베딩·리랭크·개인정보 모델이 아닙니다."}, 400)
        rec = with_opts({"model": model, "type": core.model_info(model)[0], "mode": mode,
                         "prompt": prompt, "source": "web"}, opts)
        try:
            with http_client() as http:
                http.headers.update({"Authorization": f"Bearer {key}"})
                count = usage.add
                if mode == "tts":
                    if not prompt:
                        raise ValueError("읽어 줄 글을 입력하세요.")
                    rec["speed"] = opts.get("speed", 1.0)
                    path = save_output(xt.tts(http, base, model, prompt, count, rec["speed"]), "audio", ".wav", 0)
                    rec["files"] = [str(path)]
                    return self.send_json({"files": [file_entry(path, "audio")], **usage_info()})
                if mode == "stt":
                    if not att or not att.get("dataUrl"):
                        raise ValueError("음성 파일을 첨부하세요.")
                    raw, mime = data_url_to_bytes(att["dataUrl"])
                    name = Path(att.get("name") or "audio.wav").name
                    rec["attachment"] = name
                    if not rec["prompt"]:
                        rec["prompt"] = f"(음성 받아 적기: {name})"
                    lang = opts.get("language", "")
                    md, extra = xt.stt(http, base, model, name, raw, mime, count, lang)
                elif not prompt:
                    raise ValueError(xt.MODES[mode][1])
                elif mode == "embed":
                    md, extra = xt.embed(http, base, model, prompt, count)
                elif mode == "rerank":
                    md, extra = xt.rerank(http, base, model, prompt, count, opts.get("top_n"))
                elif mode == "moderate":
                    md, extra = xt.moderate(http, base, model, prompt, opts.get("risk", "harm"), count)
                else:
                    md, extra = xt.pii(http, base, prompt, count)
                rec.update(extra)
                return self.send_json({"markdown": md, **usage_info()})
        except ValueError as e:
            rec["error"] = str(e)
            return self.send_json({"error": str(e), **usage_info()}, 400)
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            return self.send_json({"error": f"{xt.MODES[mode][0]} 실패: {e}", **usage_info()}, 502)
        finally:
            write_log(d.get("log", True), rec)

    # ------------------------------------------------------------ 영상 (등록 → 브라우저가 폴링)
    def video_start(self, d: dict):
        key, base = self.key_base()
        if not key:
            return self.send_json({"error": "API 키가 없습니다."}, 400)
        model, prompt, att = d.get("model", ""), d.get("prompt", ""), d.get("attachment")
        opts = model_opts(model, d)
        body = xt.video_body(model, prompt, opts, att["dataUrl"] if att else None)
        rec = with_opts({"model": model, "type": "video", "prompt": prompt, "source": "web"}, opts)
        if "length" in body:
            rec["frames"] = body["length"]
        if att:
            rec["attachment"] = att.get("name", "")
        try:
            with http_client(120) as http:
                usage.add(1)
                r = http.post(f"{base}/videos/generations", json=body, headers={"Authorization": f"Bearer {key}"})
                r.raise_for_status()
                first = r.json()
            job = first.get("job_id") or first.get("id")
            if not job:
                raise RuntimeError(f"job_id가 없는 응답: {json.dumps(first, ensure_ascii=False)[:500]}")
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
            write_log(d.get("log", True), rec)
            return self.send_json({"error": f"영상 작업 등록 실패: {e}", **usage_info()}, 502)
        rec["job_id"] = job
        with jobs_lock:
            jobs[str(job)] = {"rec": rec, "log": d.get("log", True), "start": time.time(),
                              "override": self.headers.get("X-API-Key", "").strip(), "finished": None}
        self.send_json({"job_id": job, **usage_info()})

    def video_poll(self, job: str):
        with jobs_lock:
            info = jobs.get(job)
        if not info:
            return self.send_json({"error": "모르는 작업입니다 (서버를 다시 켰다면 처음부터 다시 요청하세요)."}, 404)
        if info["finished"]:
            return self.send_json(info["finished"])
        key, base, _ = settings(info["override"])
        elapsed = int(time.time() - info["start"])
        rec = info["rec"]
        try:
            with http_client(60) as http:
                j = http.get(f"{base}/jobs/{job}", headers={"Authorization": f"Bearer {key}"}).json()
                status = str(j.get("status", "")).upper()
                if status in ("COMPLETED", "SUCCEEDED", "SUCCESS"):
                    files = []
                    for i, (kind, val) in enumerate(core.find_media_refs(j)):
                        try:
                            data = download(val, key, base, http) if kind == "url" \
                                else base64.b64decode(val.split(",", 1)[-1])
                        except Exception:  # noqa: BLE001
                            continue
                        ext = core.guess_ext(data, ".mp4")
                        k2 = "image" if ext in (".png", ".jpg", ".webp", ".gif") else "video"
                        files.append((save_output(data, k2, ext, i), k2))
                    rec["files"] = [str(f) for f, _ in files]
                    rec["elapsed_sec"] = elapsed
                    result = {"done": True, "status": status, "elapsed": elapsed,
                              "files": [file_entry(f, k) for f, k in files]}
                    if not files:
                        rec["job_result"] = j
                        result["raw"] = j
                elif status in ("FAILED", "CANCELLED", "ERROR"):
                    rec["error"] = f"작업 실패 ({status})"
                    result = {"done": True, "status": status, "elapsed": elapsed,
                              "error": f"작업 실패 ({status}): {json.dumps(j, ensure_ascii=False)[:800]}"}
                else:
                    return self.send_json({"done": False, "status": status or "?", "elapsed": elapsed})
        except Exception as e:  # noqa: BLE001
            return self.send_json({"done": False, "status": "확인 실패", "elapsed": elapsed, "warning": str(e)})
        with jobs_lock:
            info["finished"] = result
        write_log(info["log"], rec)
        self.send_json(result)


class ExclusiveServer(ThreadingHTTPServer):
    """같은 포트에 서버가 두 개 붙지 않게 한다.
    (기본값은 포트 재사용을 허용해서, Windows에서는 이미 켜진 서버와 같은 포트에 조용히 함께 붙어
     요청이 어느 쪽으로 갈지 알 수 없게 된다.)"""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    ap = argparse.ArgumentParser(description="Open AI Service Hub 웹 버전")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    try:
        srv = ExclusiveServer(("127.0.0.1", args.port), Handler)
    except OSError:
        print(f"포트 {args.port}을(를) 이미 다른 프로그램이 쓰고 있습니다.")
        print("이미 켜 둔 웹 서버가 있다면 그 창에서 Ctrl+C로 끄거나, --port 로 다른 번호를 지정하세요.")
        raise SystemExit(1)
    url = f"http://127.0.0.1:{args.port}"
    _, _, src = settings()
    print(f"Open AI Service Hub 웹 버전: {url}")
    print(f"API 키: {src or '찾지 못함 (.env / .env.local 에 OPENHUB_API_KEY 필요)'}")
    print("끄려면 Ctrl+C")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")


if __name__ == "__main__":
    main()
