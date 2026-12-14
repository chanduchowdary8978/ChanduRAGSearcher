
from pathlib import Path

folders = [
    "app",
    "app/templates",
    "app/static",
    "app/static/css",
    "app/static/js",
    "worker",
    "infra",
    "scripts",
    "docs",
    "storage",
    "storage/documents",
]

files = [
    # Backend
    "app/__init__.py",
    "app/main.py",
    "app/config.py",
    "app/db.py",
    "app/llm.py",
    "app/vector.py",
    "app/rag.py",
    "app/memory.py",
    "app/guardrails.py",
    "app/graph.py",
    "app/observability.py",
    "app/storage.py",

    # Frontend
    "app/templates/index.html",
    "app/static/css/style.css",
    "app/static/js/app.js",

    # Document ingestion
    "worker/__init__.py",
    "worker/ingest.py",

    # Database
    "infra/schema.sql",
    "scripts/init_db.py",

    # Documentation
    "docs/SETUP.md",
    "docs/RIUS_OBSERVABILITY.md",
    "docs/ARCHITECTURE.md",

    # Project configuration
    ".env",
    ".env.example",
    ".gitignore",
    "requirements.txt",
    "README.md",
]


def create_structure():
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)

    for file in files:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

    print("ChanduRAGSearcher project structure created successfully")
    print(f"Total folders: {len(folders)}")
    print(f"Total files: {len(files)}")


if __name__ == "__main__":
    create_structure()
