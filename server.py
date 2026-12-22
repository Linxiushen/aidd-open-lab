"""
AIDD Open Lab - Web 服务端 (同时适配本地运行、深势科技 Bohrium 应用广场与 Hugging Face Spaces)
默认监听 0.0.0.0:7860 (可通过环境变量 PORT 修改，如 Bohrium 常用的 8501)
"""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from aidd_engine import BENCHMARK_COMPOUNDS, DEMO_PAINS_MOLECULE, AIDDWorkbenchEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data" / "openadmet"
SUB_DIR = BASE_DIR / "submissions"

ENGINE = AIDDWorkbenchEngine()


class AIDDRequestHandler(BaseHTTPRequestHandler):
    server_version = "AIDDOpenLab/1.0"

    def log_message(self, fmt: str, *args) -> None:
        # 保持简洁日志
        print(f"[AIDD] {self.address_string()} - {fmt % args}")

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_csv(self, csv_text: str, filename: str) -> None:
        body = csv_text.encode("utf-8-sig")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 10 * 1024 * 1024:
            raise ValueError("请求体超过 10MB 限制")
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            presets = [
                {"name": c["name"], "smiles": c["smiles"], "category": c["category"]}
                for c in BENCHMARK_COMPOUNDS[:16]
            ]
            presets.append(
                {
                    "name": DEMO_PAINS_MOLECULE["name"],
                    "smiles": DEMO_PAINS_MOLECULE["smiles"],
                    "category": "PAINS假阳性排雷演示",
                }
            )
            self._send_json(
                {
                    "ok": True,
                    "training_source": ENGINE.training_source,
                    "cv_metrics": ENGINE.cv_metrics,
                    "openadmet_report": ENGINE.openadmet_report,
                    "presets": presets,
                    "benchmark_size": len(BENCHMARK_COMPOUNDS),
                }
            )
            return

        if path == "/api/openadmet_blind_sample":
            blind_csv = DATA_DIR / "cyp_test_blinded.csv"
            if not blind_csv.is_file():
                self._send_json({"ok": False, "error": "本地尚未下载 cyp_test_blinded.csv"}, status=HTTPStatus.NOT_FOUND)
                return
            lines = blind_csv.read_text(encoding="utf-8").splitlines()[1:26]
            self._send_json({"ok": True, "sample_lines": lines, "total_blind": 750})
            return

        if path == "/api/download_submission/openadmet":
            target_f = SUB_DIR / "openadmet_cyp_blind_submission.csv"
            if target_f.is_file():
                self._send_csv(target_f.read_text(encoding="utf-8"), "openadmet_cyp_blind_submission_750.csv")
                return

        if path == "/api/download_submission/cache_top100":
            target_f = SUB_DIR / "cache_style_top100_clean_candidates.csv"
            if target_f.is_file():
                self._send_csv(target_f.read_text(encoding="utf-8"), "cache_style_top100_clean_candidates.csv")
                return

        # 静态资源白名单服务
        rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
            self._send_json({"ok": False, "error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            payload = self._read_json_body()
            if path == "/api/analyze":
                res = ENGINE.analyze_smiles(payload.get("smiles", ""), include_svg=True)
                self._send_json({"ok": True, "data": res})
            elif path == "/api/screen":
                items = payload.get("items", [])
                include_svg = bool(payload.get("include_svg", True))
                res = ENGINE.screen_batch(items, include_svg=include_svg)
                self._send_json({"ok": True, "data": res})
            elif path == "/api/generate":
                seeds = payload.get("seeds", [])
                max_outputs = min(24, max(4, int(payload.get("max_outputs", 8))))
                res = ENGINE.generate_brics_analogs(seeds, max_outputs=max_outputs)
                self._send_json({"ok": True, "data": res})
            elif path == "/api/train_csv":
                res = ENGINE.train_custom_csv(
                    csv_text=payload.get("csv_text", ""),
                    smiles_col=payload.get("smiles_col", "smiles"),
                    target_col=payload.get("target_col", "target"),
                )
                self._send_json({"ok": True, "data": res, "cv_metrics": ENGINE.cv_metrics})
            elif path == "/api/export":
                fmt = payload.get("format", "cache")
                csv_text = ENGINE.export_submission_csv(payload.get("items", []), fmt=fmt)
                fname = "openadmet_submission.csv" if fmt == "openadmet" else "cache_challenge_hits.csv"
                self._send_csv(csv_text, fname)
            else:
                self._send_json({"ok": False, "error": f"未知接口: {path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def run_server() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8518"))
    httpd = ThreadingHTTPServer((host, port), AIDDRequestHandler)
    print(f"🚀 AIDD Open Lab 已启动: http://127.0.0.1:{port} (监听 {host}:{port})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
        httpd.server_close()


if __name__ == "__main__":
    run_server()
