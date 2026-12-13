"""Copy every image and GIF out of a .pptx deck, named by the slide it appears on.

    python3 website/scripts/extract_deck_media.py "path/to/deck.pptx" website/raw/deck

A .pptx is a zip; its pictures live in ppt/media/ under names like image14.gif. This writes
them as slide10_image14.gif (one copy per slide that uses it) plus an index.txt listing each
slide's text, so the clips can be matched to their captions. Standard library only.
"""
from __future__ import annotations

import html
import re
import sys
import zipfile
from pathlib import Path


def slide_number(name: str) -> int:
    return int(re.findall(r"\d+", name)[-1])


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    deck, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(deck)
    names = set(z.namelist())
    slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=slide_number)
    index = []
    for s in slides:
        k = slide_number(s)
        text = " / ".join(t for t in (html.unescape(t).strip() for t in re.findall(r"<a:t>(.*?)</a:t>", z.read(s).decode(), re.S)) if t)
        rels = f"ppt/slides/_rels/slide{k}.xml.rels"
        media = re.findall(r'Target="\.\./media/([^"]+)"', z.read(rels).decode()) if rels in names else []
        for m in media:
            (out / f"slide{k:02d}_{m}").write_bytes(z.read(f"ppt/media/{m}"))
        index.append(f"slide {k}: {', '.join(media) or '-'}\n    {text[:300]}")
    (out / "index.txt").write_text("\n".join(index) + "\n")
    print(f"wrote {sum(1 for _ in out.iterdir()) - 1} files and index.txt to {out}")


if __name__ == "__main__":
    main()
