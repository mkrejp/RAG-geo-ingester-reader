"""RAG secese building markdown aligned with Trails ``test_object_images_sync``."""

from __future__ import annotations

# (doc_id stem, commons human name, author, licence)
_SECESE_STAVBA_ROWS: tuple[tuple[str, str, str | None, str | None], ...] = (
    (
        "secese_stavba_Q20851803",
        "Půlpecen, Vila Löw-Beer (1).jpg",
        "Jana Batelková",
        "Public domain",
    ),
    (
        "secese_stavba_Q12039406",
        "Pardubice, Východočeské divadlo Pardubice.jpg",
        "Stanislav Dusík",
        "CC BY-SA 4.0",
    ),
    (
        "secese_stavba_Q11863302",
        "Praha dům u Vejvodů 1.jpg",
        "VitVit",
        "CC BY-SA 4.0",
    ),
    (
        "secese_stavba_Q36860639",
        "Český Brod Prokop Holý.jpg",
        "VitVit",
        "CC BY-SA 4.0",
    ),
)


def sample_markdown(commons_file: str, author: str | None, licence: str | None) -> str:
    """Building markdown in the reader Commons attribution format."""
    page = "https://commons.wikimedia.org/wiki/File:" + commons_file.replace(" ", "_")
    lines = [
        "# Stavba",
        "",
        "## Obrázek (atribuce, nenahráváno v této dávce)",
        f"- Commons: {commons_file}",
        f"- URL: {page}",
    ]
    if author or licence:
        lines.append(
            f"- Autor / licence: {' / '.join(p for p in (author, licence) if p)}"
        )
    return "\n".join(lines) + "\n"


SECESE_STAVBA_MARKDOWN: dict[str, str] = {
    stem: sample_markdown(commons, author, licence)
    for stem, commons, author, licence in _SECESE_STAVBA_ROWS
}

CSWIKI_NOISE = (
    "\n\n## Shrnutí (cswiki)\n"
    "Licence textu na Wikipedii: CC BY-SA 3.0 (toto nesmí být foto licence).\n"
)


def _build_qa_expected() -> dict[str, dict[str, str | None]]:
    """Build expected forward rows using the same URL helpers as production."""
    from rag.trails_commons_images import commons_file_page_url, licence_url

    rows = (
        (
            "secese_stavba_Q20851803",
            "Půlpecen,_Vila_Löw-Beer_(1).jpg",
            "Public domain",
            "Jana Batelková",
        ),
        (
            "secese_stavba_Q12039406",
            "Pardubice,_Východočeské_divadlo_Pardubice.jpg",
            "CC BY-SA 4.0",
            "Stanislav Dusík",
        ),
        (
            "secese_stavba_Q11863302",
            "Praha_dům_u_Vejvodů_1.jpg",
            "CC BY-SA 4.0",
            "VitVit",
        ),
        (
            "secese_stavba_Q36860639",
            "Český_Brod_Prokop_Holý.jpg",
            "CC BY-SA 4.0",
            "VitVit",
        ),
    )
    out: dict[str, dict[str, str | None]] = {}
    for stem, commons_file, license_text, author in rows:
        out[stem] = {
            "commons_file": commons_file,
            "license": license_text,
            "author": author,
            "source_url": commons_file_page_url(commons_file),
            "license_url": licence_url(license_text),
        }
    return out


QA_EXPECTED: dict[str, dict[str, str | None]] = _build_qa_expected()
