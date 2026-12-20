#!/usr/bin/env python3
"""Remove full-line and inline comments from a YAML configuration file."""

from __future__ import annotations

import argparse
from pathlib import Path


YAML_SUFFIXES = {".yaml", ".yml"}


def strip_inline_comment(line: str) -> str:
    """Remove a YAML comment while preserving hashes in quoted or plain values."""
    quote: str | None = None
    escaped = False
    doubled_single_quote = False

    for index, character in enumerate(line):
        if quote == '"':
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quote = None
            continue

        if quote == "'":
            if doubled_single_quote:
                doubled_single_quote = False
                continue

            if character != "'":
                continue

            # YAML escapes a single quote inside a single-quoted scalar by
            # doubling it.
            if index + 1 < len(line) and line[index + 1] == "'":
                doubled_single_quote = True
                continue

            quote = None
            continue

        if character in {'"', "'"}:
            quote = character
        elif character == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()

    return line.rstrip()


def strip_comments(input_path: Path, output_path: Path) -> None:
    """Write *input_path* without YAML comments to *output_path*."""
    if input_path.suffix.lower() not in YAML_SUFFIXES:
        raise ValueError(f"Input must be a .yaml or .yml file: {input_path}")

    lines = input_path.read_text(encoding="utf-8").splitlines()

    cleaned: list[str] = []
    previous_blank = False

    for line in lines:
        if line.lstrip().startswith("#"):
            continue

        line = strip_inline_comment(line)
        is_blank = not line

        if is_blank and previous_blank:
            continue

        cleaned.append(line)
        previous_blank = is_blank

    # No empty lines at beginning or end.
    while cleaned and not cleaned[0]:
        cleaned.pop(0)

    while cleaned and not cleaned[-1]:
        cleaned.pop()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove full-line and inline comments from a YAML file."
    )
    parser.add_argument("input", type=Path, help="input .yaml or .yml file")
    parser.add_argument("output", type=Path, help="output file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strip_comments(args.input, args.output)


if __name__ == "__main__":
    main()
