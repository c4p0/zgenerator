# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Both READMEs say the same, and what they say exists."""

import re
from pathlib import Path

from zgenerator import __version__, jobs

ROOT = Path(__file__).parents[1]
EN, ES = ((ROOT / f).read_text() for f in ("README.md", "README.es.md"))


def commands(text):
    """Code blocks without comments, whose text is translated."""
    blocks = re.findall(r"```(\w+)\n(.*?)```", text, re.S)
    return [(lang, [re.sub(r"\s+#( |$).*", "", x) for x in code.splitlines()]) for lang, code in blocks]


def shape(text):
    """Kind of each block, in order: headings, lists and code."""
    text = re.sub(r"```.*?```", "```", text, flags=re.S)
    return [m[0].strip() for m in re.finditer(r"^(#+ |- |\d\. |```)", text, re.M)]


def test_same_sections_and_commands():
    assert shape(EN) == shape(ES)
    assert commands(EN) == commands(ES)
    options = [sorted(set(re.findall(r"--[a-z][a-z-]+", t))) for t in (EN, ES)]
    assert options[0] == options[1]
    numbers = [sorted(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\(.*?\)", "", t))) for t in (EN, ES)]
    assert numbers[0] == numbers[1]


def test_links_and_buttons_exist():
    for text in (EN, ES):
        assert "README.md" in text and "README.es.md" in text
        for target in re.findall(r"\]\(([^)]+)\)|(?:src|href)=\"([^\"]+)\"", text):
            target = target[0] or target[1]
            if target.startswith("#"):
                titles = [re.sub(r"[^\w -]", "", t).lower().replace(" ", "-") for t in re.findall(r"^#+ (.*)", text, re.M)]
                assert target[1:] in titles
            elif not target.startswith("https://"):
                assert (ROOT / target).exists(), target
        if "b" not in __version__:  # the README keeps pointing to the last final version
            assert f"zgenerator_{__version__}_amd64.deb" in text


def test_queue_commands_are_valid(tmp_path):
    lines = [x for _, code in commands(EN) for x in code]
    found = [x.split()[3:] for x in lines if x.startswith("uv run zgen-queue")]
    assert len(found) >= 7
    for line in found:
        jobs.build_parser().parse_args(line[: line.index("--")] if "--" in line else line)
