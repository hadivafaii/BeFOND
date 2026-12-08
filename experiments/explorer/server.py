"""Small local HTTP service; W&B credentials never enter the browser."""

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .export import asset, plotly_js, render_html, with_comparisons
from .source import DEFAULT_PROJECT, ExplorerSource, SourceError


def make_server(host="127.0.0.1", port=8050, *, source=None):
	"""Create a server. Passing a source permits deterministic offline tests."""
	source = source if source is not None else ExplorerSource()
	assets = {
		"/": ("text/html", asset("index.html")),
		"/favicon.svg": ("image/svg+xml", asset("favicon.svg")),
		"/app.css": ("text/css", asset("app.css")),
		"/app.js": ("text/javascript", asset("app.js")),
		"/data.js": ("text/javascript", asset("data.js")),
		"/plotly.min.js": ("text/javascript", plotly_js()),
	}

	class Handler(BaseHTTPRequestHandler):
		def valid_host(self):
			request_host = urlsplit("//" + self.headers.get("Host", "")).hostname
			return host == "0.0.0.0" or request_host in {host, "localhost", "127.0.0.1", "::1"}

		def log_message(self, format, *args):
			logging.getLogger(__name__).info(format, *args)

		def send(self, content, status=200, content_type="application/json", attachment=None):
			if content_type == "application/json":
				content = json.dumps(content, allow_nan=False)
			body = content.encode("utf-8")
			self.send_response(status)
			self.send_header("Content-Type", content_type + "; charset=utf-8")
			self.send_header("Content-Length", str(len(body)))
			self.send_header("X-Content-Type-Options", "nosniff")
			self.send_header("Cache-Control", "no-store")
			if attachment:
				self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
			self.end_headers()
			try:
				self.wfile.write(body)
			except (BrokenPipeError, ConnectionResetError):
				pass  # A tab may close while a W&B request is in flight.

		def same_origin(self):
			origin = self.headers.get("Origin")
			return not origin or urlsplit(origin).netloc == self.headers.get("Host")

		def do_GET(self):
			if not self.valid_host():
				return self.send({"error": "Unrecognized host."}, status=403)
			parsed = urlsplit(self.path)
			if parsed.path in assets:
				kind, body = assets[parsed.path]
				return self.send(body, content_type=kind)
			if parsed.path == "/api/health":
				return self.send({"ok": True})
			if parsed.path != "/api/runs":
				return self.send({"error": "Not found"}, status=404)
			if not self.same_origin():
				return self.send({"error": "Use the explorer's own browser tab."}, status=403)
			query = parse_qs(parsed.query)
			try:
				result = source.list_runs(
					project=query.get("project", [DEFAULT_PROJECT])[0],
					limit=min(200, max(1, int(query.get("limit", [50])[0]))),
					offset=max(0, int(query.get("offset", [0])[0])),
					refresh=query.get("refresh", ["0"])[0] in ("1", "true"),
				)
				self.send(result)
			except (ValueError, SourceError) as exc:
				self.send({"error": str(exc)}, status=400)
			except Exception as exc:
				logging.getLogger(__name__).exception("Run discovery failed")
				self.send({"error": str(exc)}, status=502)

		def do_POST(self):
			if not self.valid_host() or not self.same_origin() or self.headers.get_content_type() != "application/json":
				return self.send({"error": "Expected a same-origin JSON request."}, status=403)
			try:
				length = int(self.headers.get("Content-Length", 0))
				if not 0 < length <= 128 * 1024 * 1024:
					raise ValueError("Request must contain JSON smaller than 128 MB.")
				body = json.loads(self.rfile.read(length))
				if not isinstance(body, dict):
					raise ValueError("Expected a JSON object.")
				path = urlsplit(self.path).path
				if path == "/api/load":
					paths = body.get("runs", [])
					if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
						raise ValueError("Select at least one run or enter a W&B run URL.")
					return self.send(with_comparisons(source.load(paths,
						eval_projects=body.get("eval_projects"), refresh=bool(body.get("refresh")))))
				if path == "/api/details":
					return self.send(source.details(body["evaluation"], body["family"],
						refresh=bool(body.get("refresh"))))
				if path == "/api/export":
					return self.send(render_html(body["snapshot"], body.get("view")),
						content_type="text/html", attachment="fond-comparison.html")
				self.send({"error": "Not found"}, status=404)
			except (ValueError, KeyError, TypeError, SourceError) as exc:
				self.send({"error": str(exc)}, status=400)
			except Exception as exc:
				logging.getLogger(__name__).exception("Explorer request failed")
				self.send({"error": str(exc)}, status=502)

	return ThreadingHTTPServer((host, port), Handler)
