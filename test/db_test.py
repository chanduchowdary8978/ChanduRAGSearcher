
from app.db import connection, audit


def main():
    print("========== POSTGRESQL TEST ==========")

    with connection() as conn:

        result = conn.execute(
            "SELECT version(), current_database()"
        ).fetchone()

        print("[PASS] PostgreSQL connection established")
        print("Database:", result["current_database"])
        print("Version:", result["version"].split(",")[0])

        audit(
            conn,
            actor="system",
            tenant="test-tenant",
            action="database_connection_test",
            detail={
                "status": "success",
                "component": "ChanduRAGSearcher",
            },
        )

        print("[PASS] Audit event inserted")

    print("[PASS] Transaction committed")


if __name__ == "__main__":
    main()
