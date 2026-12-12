"""Локальный графический интерфейс для составления резюме лекций."""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from main import select, split_sentences

PAGE = Path(__file__).with_name("gui.html")
HOST = "127.0.0.1"


class SummaryHandler(BaseHTTPRequestHandler):
    @property
    def origin(self):
        return f"http://{HOST}:{self.server.server_port}"

    def reply(self, body, status=200, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, message, status):
        self.reply(json.dumps({"error": message}, ensure_ascii=False).encode(), status)

    def do_GET(self):
        if self.headers.get("Host") != self.origin.removeprefix("http://"):
            self.error("Откройте адрес из терминала.", 403)
        elif self.path == "/":
            self.reply(PAGE.read_bytes(), mime="text/html")
        else:
            self.error("Страница не найдена.", 404)

    def do_POST(self):
        if self.path != "/summary":
            return self.error("Страница не найдена.", 404)
        host = self.headers.get("Host")
        if host != self.origin.removeprefix("http://"):
            return self.error("Откройте адрес из терминала.", 403)
        if self.headers.get("Origin", self.origin) != self.origin:
            return self.error("Откройте форму по локальному адресу.", 403)
        if self.headers.get_content_type() != "application/json":
            return self.error("Ожидается запрос в формате JSON.", 415)

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2 * 1024 * 1024:
                return self.error("Пустой запрос или текст слишком большой.", 413)
            data = json.loads(self.rfile.read(size))
        except ValueError:
            return self.error("Не удалось прочитать запрос.", 400)
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return self.error("Вставьте текст лекции.", 400)
        length = data.get("length")
        if type(length) is not int or length < 1:
            return self.error("Введите целое число предложений больше нуля.", 400)
        sentences = split_sentences(data["text"])
        if not sentences:
            return self.error("В тексте нет предложений.", 400)

        try:
            chosen = select(sentences, length)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return self.error(f"Не удалось загрузить модель. {exc}", 500)
        summary = [sentences[i] for i in chosen]
        result = {"sentences": summary, "original_count": len(sentences)}
        self.reply(json.dumps(result, ensure_ascii=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="порт интерфейса")
    parser.add_argument("--no-browser", action="store_true", help="вывести только адрес")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("номер порта должен быть от 0 до 65535")
    try:
        with ThreadingHTTPServer((HOST, args.port), SummaryHandler) as server:
            url = f"http://{HOST}:{server.server_port}"
            print(f"Откройте {url}. Для остановки нажмите Ctrl+C.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except OSError as exc:
        parser.exit(1, f"Не удалось запустить интерфейс: {exc}\n")


if __name__ == "__main__":
    main()
