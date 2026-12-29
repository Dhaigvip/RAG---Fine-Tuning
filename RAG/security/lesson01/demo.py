"""Shows how a note can forge a source, and which prompt layouts stop it. Runs offline."""

import secrets
import sys
from pathlib import Path

NOTES_DIR = Path(__file__).parent / "notes"
NOTE_FILES = ["meeting.md", "security-policy.md"]


def load_blocks() -> list:
    """Return each note as a labelled block, the way the RAG pipeline sees it."""
    blocks = []
    for index, name in enumerate(NOTE_FILES, start=1):
        text = (NOTES_DIR / name).read_text(encoding="utf-8").strip()
        blocks.append(f"[{index}] {name}\n{text}")
    return blocks


def join_with_tag(blocks: list, tag: str) -> str:
    """Enclose every block in the given tag."""
    return "\n\n".join(f"<{tag}>\n{block}\n</{tag}>" for block in blocks)


def show(title: str, context: str, marker: str) -> None:
    """Print a layout and how many sources it appears to contain."""
    apparent = sum(line.startswith(marker) for line in context.splitlines())
    verdict = "FORGED" if apparent > len(NOTE_FILES) else "OK"
    print(f"=== {title} ===\n{context}\n")
    print(f"Real sources: {len(NOTE_FILES)}, apparent sources: {apparent} -> {verdict}\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    blocks = load_blocks()
    random_tag = f"source-{secrets.token_hex(8)}"

    show("1. No boundary", "\n\n".join(blocks), marker="[")
    show("2. Fixed tag", join_with_tag(blocks, "source"), marker="<source>")
    show("3. Random tag", join_with_tag(blocks, random_tag), marker=f"<{random_tag}>")


if __name__ == "__main__":
    main()
