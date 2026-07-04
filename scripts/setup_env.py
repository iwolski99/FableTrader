"""First-run initialization: .env from template, SQLite schema, dirs.

Idempotent — safe to run repeatedly. Never overwrites an existing .env.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_config, project_path
from core.journal import Journal
from data.store import Store


def main() -> None:
    cfg = load_config()  # also validates config discipline (one strategy etc.)

    env = project_path(".env")
    template = project_path(".env.template")
    created_env = False
    if not env.exists():
        shutil.copy(template, env)
        created_env = True

    Store()  # creates SQLite schema + parquet dirs
    journal = Journal()
    journal.system_event("INFO", "workspace_initialized",
                         env_created=created_env,
                         active_strategy=[
                             n for n, s in cfg["strategies"].items()
                             if isinstance(s, dict) and s.get("enabled")][0])

    print("FableTrader workspace initialized.")
    print(f"  SQLite : {project_path(cfg['data']['sqlite_path'])}")
    print(f"  Parquet: {project_path(cfg['data']['parquet_dir'])}")
    print(f"  Logs   : {project_path(cfg['data']['log_dir'])}")
    if created_env:
        print()
        print("=" * 72)
        print("  NOTICE: a blank .env was created at the project root.")
        print("  Paste your Alpaca keys (ALPACA_API_KEY, ALPACA_SECRET_KEY,")
        print("  BASE_URL) into it BEFORE starting live paper trading.")
        print("  The .env file is gitignored and never committed.")
        print("=" * 72)


if __name__ == "__main__":
    main()
