#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write mybrahma.com/guide/ from the guide in the app (native/dataplane/src/pages/help/). Run it when a
release is out, so the website describes the version people download:

    python scripts/site_guide.py ../mybrahma 0.7.3121b

It fills the website's guide/index.html between its form and </main>, and copies guide.js, guide.css and
the pictures. Then run `npm run nav && npm test` there, and look at the page before it goes live.
"""
import pathlib
import re
import sys

HELP = pathlib.Path(__file__).resolve().parents[1] / "native/dataplane/src/pages/help"


def site_page(page: str, app: str, version: str) -> str:
    """The website's guide page, with the app's text in it."""
    body = app[app.index("<form "):app.index("</main>")]
    body = body.replace("/help/img/", "/img/guide/")
    body = re.sub(r'href="https://mybrahma\.com(/[^"]*)" target="_blank" rel="noopener"', r'href="\1"', body)
    body = re.sub(r'data-from="[^"]*"', f'data-from="mybrahma.com/guide · Brahma {version}"', body)
    page = page[:page.index("<form ")] + body + page[page.index("</main>"):]
    return re.sub(r"from version [\w.]+,", f"from version {version},", page)


def main(site: str, version: str) -> None:
    out = pathlib.Path(site)
    page = out / "guide/index.html"
    page.write_text(site_page(page.read_text(encoding="utf-8"), (HELP / "index.html").read_text(encoding="utf-8"),
                              version), encoding="utf-8")
    for name in ("guide.js", "guide.css"):
        (out / "guide" / name).write_bytes((HELP / name).read_bytes())
    pictures = out / "img/guide"
    pictures.mkdir(parents=True, exist_ok=True)
    for p in (HELP / "img").iterdir():
        (pictures / p.name).write_bytes(p.read_bytes())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
