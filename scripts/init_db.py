
"""
Initialize ChanduRAGSearcher PostgreSQL database.

Usage (from project root):
    python -m scripts.init_db

Responsibilities:
    1. Load DATABASE_URL from project .env
    2. Execute infra/schema.sql transactionally
    3. Verify required tables
    4. Report initialization status

Safe to rerun: schema uses CREATE IF NOT EXISTS.
Existing database records are preserved.
"""

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
SCHEMA_FILE = ROOT / "infra" / "schema.sql"

REQUIRED_TABLES = (
    "documents",
    "feedback",
    "audit_events",
    "approvals",
    "chat_messages",
)


# --------------------------------------------------
# Database initialization
# --------------------------------------------------

def initialize_database() -> int:

    # Load environment variables
    if not ENV_FILE.is_file():
        print(f"[ERROR] .env file not found: {ENV_FILE}")
        return 1

    load_dotenv(ENV_FILE)

    database_url = os.getenv("DATABASE_URL", "").strip()

    if not database_url or "YOUR_" in database_url:
        print("[ERROR] Valid DATABASE_URL is missing from .env")
        return 1

    # Validate schema file
    if not SCHEMA_FILE.is_file():
        print(f"[ERROR] Schema file not found: {SCHEMA_FILE}")
        return 1

    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8").strip()

    if not schema_sql:
        print("[ERROR] schema.sql is empty")
        return 1

    print("========== DATABASE INITIALIZATION ==========")
    print("[INFO] Connecting to PostgreSQL...")

    try:
        with psycopg.connect(
            database_url,
            connect_timeout=15,
        ) as conn:

            print("[PASS] PostgreSQL connection established")

            # Execute schema transactionally
            with conn.transaction():
                conn.execute(schema_sql)

                # Verify required tables inside transaction
                with conn.cursor() as cur:
                    cur.execute("SELECT current_database()")
                    database_name = cur.fetchone()[0]

                    for table in REQUIRED_TABLES:
                        cur.execute(
                            "SELECT to_regclass(%s)",
                            (f"public.{table}",),
                        )

                        if cur.fetchone()[0] is None:
                            raise RuntimeError(
                                f"Required table missing: {table}"
                            )

                        print(f"[PASS] Verified table: {table}")

        # Connection context commits on successful exit
        print("\n========== INITIALIZATION SUCCESS ==========")
        print(f"Database: {database_name}")
        print(f"Verified tables: {len(REQUIRED_TABLES)}")
        print("[SUCCESS] Database initialized successfully.")
        print("[INFO] Existing records have been preserved.")

        return 0

    except Exception as exc:
        print("\n========== INITIALIZATION FAILED ==========")
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 1


# --------------------------------------------------
# Entry point
# --------------------------------------------------

def main():
    sys.exit(initialize_database())


if __name__ == "__main__":
    main()
