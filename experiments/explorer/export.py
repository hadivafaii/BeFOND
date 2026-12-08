"""Render the same explorer with embedded data for portable offline use."""

import json
import re
from importlib.resources import files
from urllib.parse import quote

from .compare import compare_evaluations, compare_runs


def with_comparisons(snapshot):
	"""Attach comparison rows, retaining source data and their original types."""
	return {
		**snapshot,
		"comparison": compare_runs(snapshot.get("runs", [])),
		"evaluation_comparison": compare_evaluations(snapshot.get("evaluations", [])),
	}


def asset(name):
	return files("experiments.explorer").joinpath("static", name).read_text(encoding="utf-8")


def plotly_js():
	try:
		from plotly.offline import get_plotlyjs
	except ImportError as exc:
		raise RuntimeError('Install the explorer dependencies: pip install -e ".[explorer]"') from exc
	return get_plotlyjs()


def _script_json(value):
	# Data can contain arbitrary W&B names/config strings, including HTML.
	return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
		.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
		.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render_html(snapshot, view=None):
	"""Return a self-contained HTML comparison with no external asset requests."""
	if not isinstance(snapshot, dict) or not (
		isinstance(snapshot.get("runs"), list)
		and isinstance(snapshot.get("evaluations"), list)
		and isinstance(snapshot.get("histories"), dict)
	):
		raise ValueError("Expected an explorer snapshot with runs and evaluations lists and a histories object.")
	snapshot = with_comparisons(snapshot)
	bootstrap = (
		'<script id="explorer-snapshot">window.EXPLORER_SNAPSHOT=' + _script_json(snapshot) + ";</script>"
		'<script id="explorer-view">window.EXPLORER_VIEW=' + _script_json(view or {}) + ";</script>"
	)
	html = asset("index.html")
	html = html.replace('href="/favicon.svg"',
		'href="data:image/svg+xml,' + quote(asset("favicon.svg"), safe="") + '"')
	html = html.replace("</head>", bootstrap + "</head>")
	html = re.sub(r'<link\b[^>]*href=[\"\']/app.css[\"\'][^>]*>',
		lambda _: "<style>" + asset("app.css") + "</style>", html)
	for name, code in (("plotly.min.js", plotly_js()), ("data.js", asset("data.js")), ("app.js", asset("app.js"))):
		pattern = r'<script\b[^>]*src=[\"\']/' + re.escape(name) + r'[\"\'][^>]*>\s*</script>'
		html = re.sub(pattern, lambda _: "<script>" + code.replace("</script", "<\\/script") + "</script>", html)
	return html
