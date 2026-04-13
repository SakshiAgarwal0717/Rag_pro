from pathlib import Path
from typing import Iterable, List


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_uploaded_file(uploaded_file, destination_dir: Path) -> Path:
    """Save the uploaded Streamlit file to disk."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    file_path = destination_dir / uploaded_file.name

    with open(file_path, "wb") as output_file:
        output_file.write(uploaded_file.getbuffer())

    return file_path


def format_list_output(items: List[str]) -> str:
    """Convert list output into a simple multi-line string for Streamlit."""
    if not items:
        return "Not found"

    return "\n".join(f"- {item}" for item in items)
