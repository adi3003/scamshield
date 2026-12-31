"""Check a message from the terminal:

    python -m scamshield "Your electricity will be disconnected tonight, call 9876543210"
"""

from __future__ import annotations

import html
import re
import sys

from .config import Settings
from .messages import format_verdict


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the Windows console cannot show Hindi without this
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    if not text.strip():
        print(__doc__)
        return 2
    engine, _ = Settings().build_engine()
    verdict = engine.check(text)
    rendered = re.sub(r'<a href="([^"]+)">([^<]+)</a>', r"\2 (\1)", format_verdict(verdict))
    plain = html.unescape(re.sub(r"<[^>]+>", "", rendered))
    print(plain)
    return 0


if __name__ == "__main__":
    sys.exit(main())
