import argparse
import webbrowser

from aura.config import DB_PATH, LOG_PATH, MONITOR_HOST, MONITOR_PORT
from aura.monitor.server import MonitorRuntime, create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch AURA live brain visualization GUI.")
    parser.add_argument("--host", default=MONITOR_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=MONITOR_PORT, help="Bind port (default: 8765)")
    parser.add_argument(
        "--db",
        default=DB_PATH,
        help="SQLite DB to inspect/use (e.g. data/aura.sqlite3 or logs/experiment.sqlite3)",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args()

    runtime = MonitorRuntime(db_path=args.db, log_path=LOG_PATH)
    server, _ = create_server(host=args.host, port=args.port, runtime=runtime)
    url = f"http://{args.host}:{args.port}"
    print(f"AURA Live Brain Monitor running at {url}")
    print(f"Watching DB: {runtime.db_path} | Log: {runtime.log_path}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AURA monitor...")
    finally:
        server.server_close()
        runtime.shutdown()


if __name__ == "__main__":
    main()

