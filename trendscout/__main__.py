"""TrendScout CLI.

  python -m trendscout pipeline [--backfill N]   one full pass (+ N days of trend history)
  python -m trendscout daemon                    autonomous scheduler loop
  python -m trendscout dashboard [--port 8000]   web dashboard
  python -m trendscout report                    regenerate reports for latest window
  python -m trendscout health                    last task runs (monitoring)
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog="trendscout")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline"); p.add_argument("--backfill", type=int, default=0)
    sub.add_parser("daemon")
    d = sub.add_parser("dashboard"); d.add_argument("--port", type=int, default=8000)
    sub.add_parser("report")
    sub.add_parser("health")
    args = parser.parse_args()

    if args.cmd == "pipeline":
        from .agents.orchestrator import run_pipeline
        run_pipeline(backfill_days=args.backfill)
    elif args.cmd == "daemon":
        from .agents.orchestrator import daemon
        daemon()
    elif args.cmd == "dashboard":
        from .agents.dashboard import serve
        print(f"TrendScout dashboard -> http://localhost:{args.port}")
        serve(port=args.port)
    elif args.cmd == "report":
        from .agents.reporter import generate_all
        from .db import init_db
        init_db()
        print(json.dumps(generate_all(), indent=2))
    elif args.cmd == "health":
        from .agents.orchestrator import health
        from .db import init_db
        init_db()
        for r in health():
            print(f"{r['started']}  {r['task']:<12} {r['status']:<7} retries={r['retries']}")


if __name__ == "__main__":
    main()
