"""Create SQLite (default) or Postgres tables. Safe to run repeatedly."""

from src.db import get_database_url, init_schema


def main() -> None:
    engine = init_schema()
    print(f"Schema ready on {get_database_url()}")
    print("Tables: raw_holdings, drift_scores, alerts_log")
    engine.dispose()


if __name__ == "__main__":
    main()
