"""Run with ``python -m experiments.explorer serve``."""

import argparse
import json
import pathlib
import threading
import webbrowser


def main(argv=None):
	parser = argparse.ArgumentParser(description="Explore FOND training runs and checkpoint evaluations.")
	sub = parser.add_subparsers(dest="command", required=True)
	serve = sub.add_parser("serve", help="Open the local browser app")
	serve.add_argument("--host", default="127.0.0.1")
	serve.add_argument("--port", default=8050, type=int)
	serve.add_argument("--no-browser", action="store_true")
	serve.add_argument("--cache-dir", type=pathlib.Path)
	export = sub.add_parser("export", help="Export runs or a saved snapshot as interactive HTML")
	export.add_argument("runs", nargs="*", help="W&B run IDs, paths, or URLs")
	export.add_argument("--snapshot", type=pathlib.Path, help="Use a previously saved snapshot JSON")
	export.add_argument("--output", required=True, type=pathlib.Path)
	export.add_argument("--eval-project", action="append", dest="eval_projects")
	export.add_argument("--refresh", action="store_true")
	export.add_argument("--cache-dir", type=pathlib.Path)
	args = parser.parse_args(argv)
	try:
		from .source import ExplorerSource
		if args.command == "serve":
			from .server import make_server
			server = make_server(args.host, args.port, source=ExplorerSource(args.cache_dir))
			url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{server.server_port}"
			print(f"BeFOND Explorer: {url}\nPress Ctrl-C to stop.", flush=True)
			if not args.no_browser:
				threading.Timer(0.3, webbrowser.open, args=(url,)).start()
			try:
				server.serve_forever()
			except KeyboardInterrupt:
				pass
			finally:
				server.server_close()
		else:
			from .export import render_html
			if bool(args.runs) == bool(args.snapshot):
				parser.error("Pass run IDs/URLs or --snapshot, but not both.")
			snapshot = json.loads(args.snapshot.read_text()) if args.snapshot else ExplorerSource(
				args.cache_dir).load(args.runs, eval_projects=args.eval_projects, refresh=args.refresh)
			args.output.parent.mkdir(parents=True, exist_ok=True)
			args.output.write_text(render_html(snapshot), encoding="utf-8")
			print(args.output.resolve())
	except (RuntimeError, ValueError, OSError) as exc:
		parser.exit(1, f"Explorer: {exc}\n")


if __name__ == "__main__":
	main()
