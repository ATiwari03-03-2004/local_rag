from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
import json

from bs4 import BeautifulSoup
import pandas as pd
from sqlalchemy import create_engine, inspect, text


@dataclass(slots=True)
class DocumentRecord:
    """Standardized internal representation for any ingested data source."""
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _flatten_json(obj: Any, prefix: str = "") -> list[str]:
    """Recursively converts nested JSON into readable 'key.subkey: value' lines."""
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{prefix}.{k}" if prefix else str(k)
            lines.extend(_flatten_json(v, new_key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            lines.extend(_flatten_json(item, f"{prefix}[{idx}]"))
    else:
        if obj is not None and str(obj).strip():
            lines.append(f"{prefix}: {obj}")
    return lines


def load_json(file_path: Path) -> Iterator[DocumentRecord]:
    """Parses standard JSON arrays, nested dicts, and JSONL files."""
    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return

    # Handle JSON Lines (.jsonl) vs standard JSON
    if file_path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        records = parsed if isinstance(parsed, list) else [parsed]

    for idx, record in enumerate(records):
        flattened_text = "\n".join(_flatten_json(record))
        if flattened_text:
            yield DocumentRecord(
                content=flattened_text,
                metadata={"source": str(file_path), "type": "json", "record_index": idx},
            )


def load_html(file_path: Path) -> Iterator[DocumentRecord]:
    """Extracts clean semantic text from HTML while removing boilerplate tags."""
    soup = BeautifulSoup(file_path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else file_path.name
    body_text = "\n".join(
        line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()
    )
    if body_text:
        yield DocumentRecord(
            content=f"Title: {title}\n\n{body_text}",
            metadata={"source": str(file_path), "type": "html", "title": title},
        )


def load_csv(file_path: Path) -> Iterator[DocumentRecord]:
    """Converts each CSV row into a structured key-value text block."""
    df = pd.read_csv(file_path).fillna("")
    for idx, row in df.iterrows():
        row_text = "\n".join(f"{col}: {val}" for col, val in row.items() if str(val).strip())
        if row_text:
            yield DocumentRecord(
                content=row_text,
                metadata={"source": str(file_path), "type": "csv", "row": int(idx)},
            )


def load_text(file_path: Path) -> Iterator[DocumentRecord]:
    """Loads plain text or Markdown files."""
    content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if content:
        yield DocumentRecord(
            content=content,
            metadata={"source": str(file_path), "type": file_path.suffix.lstrip(".") or "txt"},
        )


def load_sql_database(connection_uri: str, tables: list[str] | None = None) -> Iterator[DocumentRecord]:
    """
    Ingests rows from any SQLAlchemy-compatible database (SQLite, Postgres, MySQL).
    Example URI: 'sqlite:///./my_data.db' or 'postgresql://user:pass@localhost/db'
    """
    engine = create_engine(connection_uri)
    inspector = inspect(engine)
    target_tables = tables or inspector.get_table_names()

    with engine.connect() as conn:
        for table in target_tables:
            result = conn.execute(text(f'SELECT * FROM "{table}"'))
            columns = list(result.keys())
            for idx, row in enumerate(result):
                row_text = f"Table: {table}\n" + "\n".join(
                    f"{col}: {val}" for col, val in zip(columns, row) if val is not None
                )
                yield DocumentRecord(
                    content=row_text,
                    metadata={"source": connection_uri, "type": "sql", "table": table, "row": idx},
                )


def load_directory(input_dir: Path) -> Iterator[DocumentRecord]:
    """Recursively routes files in a directory to their respective format loaders."""
    dispatch = {
        ".json": load_json,
        ".jsonl": load_json,
        ".html": load_html,
        ".htm": load_html,
        ".csv": load_csv,
        ".txt": load_text,
        ".md": load_text,
    }
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in dispatch:
            yield from dispatch[path.suffix.lower()](path)