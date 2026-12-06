"""Serve the same released agent as the CLI on a dedicated loopback port."""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import signal
import sys
from urllib.parse import parse_qs, urlsplit

from threading import RLock

from demo import ROOT, add_pipeline_arguments, prepare, query
from course_agent_context_window_v7 import digest

PAGE = ROOT / "src/course_rag/ui_local_agent_v7.html"
MAX_BODY = 8192


class InvalidQuestion(ValueError):
    pass


def question_from(request):
    if not isinstance(request, dict) or set(request) != {"question"}:
        raise InvalidQuestion("请提交仅含 question 字段的 JSON 对象。")
    q = request["question"]
    if not isinstance(q, str) or not 1 <= len(q.strip()) <= 500:
        raise InvalidQuestion("请输入 1 至 500 个字符的问题。")
    try:
        q.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidQuestion("问题包含无效字符。") from exc
    return q


class LocalAgent:
    def __init__(self, args):
        self.args = args
        self.corpus, self.policy, self.backend = prepare(args)
        self.lock = RLock()

    def ask(self, request):
        question = question_from(request)
        with self.lock:
            result = query(self.args, question, self.corpus, self.policy, self.backend)
            if result["action"] == "clarify":
                result["choice_details"] = [
                    {**self.corpus.courses[cid], "course_id": cid} for cid in result["choices"]
                ]
            return result

    def close(self):
        if self.args.generate:
            from course_agent_grounded_generation_v3 import close
            close()


def review_page(records, rid, start, end):
    record = records.get(rid)
    if record is None:
        raise LookupError("未找到该点评。")
    text = record["text"]
    if digest(text) != record["text_sha"]:
        raise ValueError("原文校验失败。")
    if not 0 <= start < end <= len(text):
        raise LookupError("未找到该引用区间。")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>点评 {rid} · 课程证据台</title>
<style>body{{max-width:760px;padding:22px;margin:auto;color:#163339;background:#f2f5f1;font:16px/1.8 -apple-system,sans-serif}}article{{background:white;padding:18px;white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#087f78}}mark{{background:#ffebaf}}</style>
<a href="/">返回课程问答</a><h1>点评 {rid}</h1><p>课程编号 {record["course_id"]} · {escape(record["teacher_group"])} · {escape(record["term"])}</p>
<p>高亮显示清洗后全文的字符区间 [{start}, {end})。</p><article>{escape(text[:start])}<mark>{escape(text[start:end])}</mark>{escape(text[end:])}</article></html>"""


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, agent):
        self.agent = agent
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def send_content(self, code, mime, content):
        payload = content.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def reply(self, code, body):
        self.send_content(
            code,
            "application/json",
            json.dumps(body, ensure_ascii=False, allow_nan=False),
        )

    def allowed(self):
        host = self.headers.get("Host")
        hosts = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        origin = self.headers.get("Origin")
        if host in hosts and (origin is None or origin == "http://" + host):
            return True
        self.reply(403, {"ok": False, "error": "仅接受本机来源的请求。"})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        if url.path == "/" and not url.query:
            self.send_content(200, "text/html", PAGE.read_text(encoding="utf-8"))
            return
        match = re.fullmatch(r"/review/([1-9][0-9]{0,12})", url.path)
        if match:
            values = parse_qs(url.query)
            try:
                if set(values) != {"start", "end"} or any(
                    len(parts) != 1 or not re.fullmatch(r"[0-9]{1,10}", parts[0])
                    for parts in values.values()
                ):
                    raise LookupError("引用区间无效。")
                page = review_page(
                    self.server.agent.corpus.reviews, int(match[1]), int(values["start"][0]), int(values["end"][0])
                )
            except LookupError as exc:
                self.reply(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                print(f"Review lookup failed: {type(exc).__name__}", file=sys.stderr)
                self.reply(500, {"ok": False, "error": "暂时无法核对本地原文。"})
            else:
                self.send_content(200, "text/html", page)
            return
        self.reply(404, {"ok": False, "error": "未找到页面。"})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/api/ask":
            self.reply(404, {"ok": False, "error": "未找到接口。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"ok": False, "error": "请使用 JSON 提问。"})
            return
        try:
            encoded_size = self.headers.get("Content-Length", "")
            if not re.fullmatch(r"[0-9]{1,10}", encoded_size):
                raise InvalidQuestion("请求长度无效。")
            size = int(encoded_size)
            if not 0 < size <= MAX_BODY:
                raise InvalidQuestion("请求为空或超过大小上限。")
            data = self.rfile.read(size)
            if len(data) != size:
                raise InvalidQuestion("请求不完整。")
            request = json.loads(data.decode("utf-8"))
            result = self.server.agent.ask(request)
        except (
            json.JSONDecodeError,
            UnicodeDecodeError,
            InvalidQuestion,
            RecursionError,
        ) as exc:
            self.reply(
                400,
                {
                    "ok": False,
                    "error": str(exc)
                    if isinstance(exc, InvalidQuestion)
                    else "请求格式无效。",
                },
            )
        except Exception as exc:
            print(f"Local query failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            self.reply(
                500,
                {"ok": False, "error": "本机读取点评或运行模型失败，请检查服务日志。"},
            )
        else:
            self.reply(200, {"ok": True, "result": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18877)
    add_pipeline_arguments(parser)
    args = parser.parse_args()
    agent = LocalAgent(args)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with Server(args.port, agent) as server:
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        agent.close()


if __name__ == "__main__":
    main()
