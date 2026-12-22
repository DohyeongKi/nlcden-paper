from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import requests


TAP_ENDPOINT = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
COLUMNS = (
    "pl_name",
    "pl_radj",
)
QUERY = (
    f"select {','.join(COLUMNS)} "
    "from pscomppars "
    "order by pl_name"
)
DOI = "10.26133/NEA13"
REQUEST_TIMEOUT_SECONDS = 60

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "exoplanet"


def main() -> None:
    try:
        data_path, metadata_path = download()
    except FileExistsError as error:
        raise SystemExit(str(error)) from error

    print(f"Data saved to {data_path}")
    print(f"Metadata saved to {metadata_path}")


def download() -> tuple[Path, Path]:
    accessed_at = datetime.now(timezone.utc)
    data_path, metadata_path = _snapshot_paths(accessed_at)

    existing_paths = [
        path for path in (data_path, metadata_path) if path.exists()
    ]
    if existing_paths:
        paths = ", ".join(str(path) for path in existing_paths)
        raise FileExistsError(
            "Refusing to overwrite an immutable snapshot: " + paths
        )

    content, rows, request_url = _download_snapshot()
    metadata = _metadata(
        data_path=data_path, content=content, rows=rows,
        accessed_at=accessed_at, request_url=request_url,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with data_path.open("xb") as file:
        file.write(content)

    try:
        with metadata_path.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
            file.write("\n")
    except Exception:
        data_path.unlink(missing_ok=True)
        raise

    return data_path, metadata_path


def _snapshot_paths(accessed_at: datetime) -> tuple[Path, Path]:
    snapshot_date = accessed_at.date().isoformat()
    stem = f"exoplanet_radius_{snapshot_date}"
    return (
        DATA_DIR / f"{stem}.csv",
        DATA_DIR / f"{stem}.metadata.json",
    )


def _download_snapshot() -> tuple[bytes, list[dict[str, str]], str]:
    response = requests.get(
        TAP_ENDPOINT,
        params={"query": QUERY, "format": "csv"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    content = response.content
    rows = _parse_and_validate_csv(content)
    return content, rows, response.url


def _parse_and_validate_csv(content: bytes) -> list[dict[str, str]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The archive response is not valid UTF-8.") from error

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames != list(COLUMNS):
        raise ValueError(
            "Unexpected CSV header: "
            f"expected {list(COLUMNS)!r}, received {reader.fieldnames!r}."
        )

    rows = list(reader)
    if not rows:
        raise ValueError("The archive returned no data rows.")
    if any(
        None in row or None in row.values()
        for row in rows
    ):
        raise ValueError("The archive returned a malformed CSV row.")

    planet_names = [row["pl_name"] for row in rows]
    if any(not name.strip() for name in planet_names):
        raise ValueError("The archive returned a row without a planet name.")
    if len(set(planet_names)) != len(planet_names):
        raise ValueError("The archive returned duplicate planet names.")
    if planet_names != sorted(planet_names):
        raise ValueError(
            "The archive response is not sorted by pl_name as requested."
        )

    return rows


def _metadata(
    *, data_path: Path, content: bytes, rows: list[dict[str, str]],
    accessed_at: datetime, request_url: str,
) -> dict[str, object]:
    return {
        "source": "NASA Exoplanet Archive",
        "table": "pscomppars",
        "doi": DOI,
        "accessed_at": accessed_at.isoformat().replace("+00:00", "Z"),
        "query": QUERY,
        "request_url": request_url,
        "filename": data_path.name,
        "columns": list(COLUMNS),
        "row_count": len(rows),
        "nonmissing_counts": {
            column: sum(bool(row[column].strip()) for row in rows)
            for column in COLUMNS
        },
        "sha256": hashlib.sha256(content).hexdigest(),
    }


if __name__ == "__main__":
    main()
