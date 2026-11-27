"""Check every pinned size and SHA-256 in text2model_forge.model_installer against the live source.

    python scripts/verify_model_catalog.py

Hugging Face publishes a file's LFS digest and size in the ``X-Linked-ETag`` / ``X-Linked-Size`` headers of its first
response, so this needs no download. The Blender archives are checked against the mirror's published ``.sha256``
list. Exit status is non-zero if anything differs, so a scheduled job can notice when an upstream file changes.
"""
from __future__ import annotations

import sys

import httpx

from text2model_forge.model_installer import CATALOG, TOOLS


def hf_facts(client: httpx.Client, url: str) -> tuple[str | None, int | None]:
    # Some repositories answer with a 307 to their canonical URL first; the digest is on the response that then
    # redirects to the CDN. Follow only huggingface.co hops so the CDN's own ETag is never mistaken for it.
    for _ in range(4):
        response = client.head(url, follow_redirects=False)
        etag = (response.headers.get("x-linked-etag") or "").strip('"') or None
        size = response.headers.get("x-linked-size")
        if etag or not response.is_redirect:
            return etag, int(size) if size else None
        url = str(response.next_request.url) if response.next_request else response.headers["location"]
        if "huggingface.co" not in url:
            return None, None
    return None, None


def mirror_facts(client: httpx.Client, url: str) -> tuple[str | None, int | None]:
    base = url.rsplit("/", 1)[0]
    name = url.rsplit("/", 1)[1]
    version = name.split("-")[1]
    listing = client.get(f"{base}/blender-{version}.sha256", follow_redirects=True).text
    digest = next((line.split()[0] for line in listing.splitlines() if line.endswith(name)), None)
    head = client.head(url, follow_redirects=True)
    length = head.headers.get("content-length")
    return digest, int(length) if length else None


def main() -> int:
    problems = 0
    with httpx.Client(headers={"User-Agent": "Mozilla/5.0 text2model-forge-catalog-check"}, timeout=60) as client:
        for model in (*CATALOG, *TOOLS):
            for item in model.files:
                lookup = mirror_facts if "huggingface.co" not in item.url else hf_facts
                try:
                    digest, size = lookup(client, item.url)
                except httpx.HTTPError as exc:
                    print(f"?? {item.destination}: could not check ({type(exc).__name__}: {exc})")
                    problems += 1
                    continue
                issues = []
                if digest != item.sha256:
                    issues.append(f"sha256 pinned {item.sha256[:16]}… but source says {str(digest)[:16]}…")
                if size != item.size:
                    issues.append(f"size pinned {item.size:,} but source says {size}")
                status = "ok" if not issues else "MISMATCH " + "; ".join(issues)
                print(f"{status:60.60s} {item.destination}" if not issues else f"{status} :: {item.destination}")
                problems += bool(issues)
    print("catalog matches upstream" if not problems else f"{problems} file(s) need attention")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
