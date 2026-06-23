from pathlib import Path
from typing import Any

import yaml


def split_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """
    Extracts YAML frontmatter from a Markdown document.

    Expected format:
      ---
      employee_id: EMP001
      employee_name: Juan Perez
      department: Engineering
      birthday: 1985-08-15
      ---
      # Employee Profile
    """
    text = content.lstrip()
    if not text.startswith("---"):
        return {}, content

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, content

    raw_yaml = parts[1].strip()
    body = parts[2].lstrip()
    metadata = yaml.safe_load(raw_yaml) or {}

    if not isinstance(metadata, dict):
        return {}, body

    return metadata, body


def normalize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        # Qdrant metadata should be simple and serializable.
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        else:
            normalized[key] = str(value)

    if "employee_id" in normalized:
        normalized["employee_id"] = str(normalized["employee_id"]).upper()

    return normalized


def build_markdown_metadata(file_path: str | Path, frontmatter: dict[str, Any]) -> dict[str, Any]:
    path = Path(file_path)
    metadata: dict[str, Any] = {
        "source_file": path.name,
        "source_path": str(path),
        "document_name": path.stem,
        "document_type": "employee_profile",
        "source_format": "markdown",
    }

    metadata.update(normalize_metadata(frontmatter))

    # Fallback: EMP001.md -> employee_id EMP001
    if "employee_id" not in metadata and path.stem.upper().startswith("EMP"):
        metadata["employee_id"] = path.stem.upper()

    return metadata
