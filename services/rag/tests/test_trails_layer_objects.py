"""Trails curated layer_objects forward: qualify, fingerprint, outbox, hooks."""

from __future__ import annotations

import ast
import multiprocessing
import threading
from pathlib import Path
from queue import Empty
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from rag.storage import DocumentMeta, ImageMeta, RagStorage
from rag.trails_layer_objects import (
    PR_STAV_BUDOVA,
    PR_STAV_FASADA,
    _document_aliases,
    ack_key,
    build_layer_object_ops,
    classify_catalog_response,
    doc_ids_from_mutate_result,
    drain_objects_outbox,
    enqueue_objects_outbox,
    geo_qualifies,
    has_secese_signal,
    layer_object_display_name,
    maybe_forward_layer_objects,
    object_fingerprint,
    objects_outbox_lock,
    sync_layer_objects_to_trails,
)
from rag.verification_meta import MAX_ALIAS_LEN, MAX_ALIASES


def _geo(**overrides: object) -> dict[str, Any]:
    """Valid high-confidence building geo_refined."""
    payload: dict[str, Any] = {
        "lat": 50.087,
        "lon": 14.421,
        "precision": "building",
        "precision_m": 15.0,
        "confidence": 0.91,
        "confidence_level": "high",
        "status": "overeno",
        "needs_refinement": False,
        "verified": True,
        "sources": [{"type": "manual"}],
    }
    payload.update(overrides)
    return payload


def _meta_dict(
    tmp_path: Path,
    *,
    doc_id: str = "doc-1",
    geo: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Minimal ``meta.json`` shape with optional top-level overrides."""
    payload: dict[str, Any] = {
        "doc_id": doc_id,
        "filename": "plain.pdf",
        "mime": "application/pdf",
        "sha256": "abc",
        "uploaded_at": "2026-01-01T00:00:00+00:00",
        "chunk_count": 1,
        "status": "ready",
        "original_path": str(tmp_path / doc_id / "original.pdf"),
        "fulltext_path": str(tmp_path / doc_id / "fulltext.txt"),
        "chunks_path": str(tmp_path / doc_id / "chunks.json"),
        "images": [],
        "extra": {},
        "geo_refined": geo or _geo(),
    }
    payload.update(overrides)
    return payload


def _meta(
    tmp_path: Path,
    *,
    doc_id: str = "doc-1",
    tags: list[str] | None = None,
    geo: dict[str, Any] | None = None,
    images: list[ImageMeta] | None = None,
    doc_status: str = "active",
) -> DocumentMeta:
    """Build a DocumentMeta with optional secese tags and geo."""
    extra: dict[str, Any] = {"tags": tags or [], "doc_status": doc_status}
    return DocumentMeta(
        doc_id=doc_id,
        filename="secese-facade.pdf",
        mime="application/pdf",
        sha256="abc",
        uploaded_at="2026-01-01T00:00:00+00:00",
        chunk_count=1,
        status="ready",
        original_path=str(tmp_path / doc_id / "original.pdf"),
        fulltext_path=str(tmp_path / doc_id / "fulltext.txt"),
        chunks_path=str(tmp_path / doc_id / "chunks.json"),
        images=images or [],
        geo_refined=geo,
        extra=extra,
    )


def _enable_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn on Trails layer_objects forward env (no Diff Push required)."""
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "secret")
    monkeypatch.setenv("TRAILS_LAYER_OBJECTS_FORWARD", "1")


def _store_secese(tmp_path: Path, storage: RagStorage) -> DocumentMeta:
    """Write one qualifying secese building meta to storage."""
    storage.ensure_layout()
    meta = _meta(tmp_path, tags=["secese"], geo=_geo())
    storage.processed_doc_dir(meta.doc_id).mkdir(parents=True, exist_ok=True)
    storage.write_meta(meta)
    return meta


def _http_ok(items: list[dict[str, Any]]) -> Any:
    """Build a MagicMock 200 response with Trails #44 ``items`` payload."""
    payload = {"items": items}
    raw = str(payload).encode("utf-8")
    resp = MagicMock()
    resp.status_code = 200
    resp.content = raw
    resp.text = raw.decode("utf-8")
    resp.json.return_value = payload
    return resp


def _item_status(
    *,
    op: str = "upsert",
    rag_doc_id: str = "doc-1",
    status: str,
    rag_image_id: str | None = None,
) -> dict[str, Any]:
    """One Trails #44 response item."""
    return {
        "op": op,
        "rag_doc_id": rag_doc_id,
        "rag_image_id": rag_image_id,
        "status": status,
        "id": "uuid-1",
        "updated_at": "2026-11-21T12:00:00Z",
        "detail": None if status != "invalid" else "missing lon",
    }


def test_geo_qualifies_gate() -> None:
    """Status/confidence/precision gates for v1."""
    assert geo_qualifies(_geo())
    assert geo_qualifies(_geo(status="zpresneno", confidence=0.8))
    assert not geo_qualifies(_geo(status="priblizne"))
    assert not geo_qualifies(_geo(confidence=0.79))
    assert not geo_qualifies(_geo(precision="municipality"))
    assert not geo_qualifies(None)


def test_has_secese_signal() -> None:
    """Secese gate: tags, title, or filename (folded, diacritic-insensitive)."""
    assert has_secese_signal({"tags": ["secese", "praha"]})
    assert has_secese_signal({"tags": ["Art Nouveau"]})
    assert has_secese_signal({"tags": []}, title="Secesní budova Praha")
    assert has_secese_signal({"tags": []}, filename="report-Jugendstil-scan.pdf")
    assert has_secese_signal({}, title="SECESE", filename="plain.pdf")
    assert has_secese_signal({}, filename="facade-art-nouveau-photo.jpg")
    assert has_secese_signal({"tags": ["praha"]}, filename="artnouveau-plans.pdf")
    assert not has_secese_signal({"tags": ["funkcionalismus"]})
    assert not has_secese_signal({"tags": []}, title="Gotická kaple")
    assert not has_secese_signal({}, filename="brutalism-monograph.pdf")
    assert has_secese_signal(meta_root={"tags": ["sezession"]})
    assert has_secese_signal(meta_root={"tags": ["Architektura", "SEZESSION"]})


def test_build_ops_top_level_tags_empty_extra(tmp_path: Path) -> None:
    """RAG stores tags on meta.json root; ``extra`` is often empty on disk."""
    meta = DocumentMeta.from_dict(
        _meta_dict(
            tmp_path,
            doc_id="doc-root-tags",
            tags=["sezession"],
            extra={},
        )
    )
    ops = build_layer_object_ops(meta, previously_acked={})
    assert any(
        op["op"] == "upsert" and op["pr_stav_nazev"] == PR_STAV_BUDOVA for op in ops
    )


def test_has_secese_signal_top_level_tags_without_extra_mapping() -> None:
    """Top-level tags count even when the explicit ``extra`` mapping is empty."""
    assert has_secese_signal(
        {},
        meta_root={"tags": ["secese"], "extra": {}},
    )


def test_hlavni_prvek_from_markdown_not_filename_stem(tmp_path: Path) -> None:
    """Wikidata-style filename stem defers to markdown heading for Trails title."""
    doc_id = "doc-markdown-title"
    processed = tmp_path / doc_id
    processed.mkdir(parents=True, exist_ok=True)
    fulltext_path = processed / "fulltext.txt"
    fulltext_path.write_text(
        "# Obchodní dům U Černé Matky Boží\n\n**Název:** jiný\n",
        encoding="utf-8",
    )
    meta = _meta(
        tmp_path,
        doc_id=doc_id,
        tags=["secese"],
        geo=_geo(),
    )
    meta.filename = "secese_stavba_Q23817763.md"
    meta.fulltext_path = str(fulltext_path)
    ops = build_layer_object_ops(meta, previously_acked={})
    building = next(op for op in ops if op.get("rag_image_id") is None)
    assert building["hlavni_prvek"] == "Obchodní dům U Černé Matky Boží"
    assert building["hlavni_prvek"] != "secese_stavba_Q23817763"


def test_hlavni_prvek_metadata_czech_title_prefers_cs(tmp_path: Path) -> None:
    """Czech title wins over English when metadata stores a language map."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo())
    meta.filename = "secese_stavba_Q1.md"
    meta.extra = {
        "tags": ["secese"],
        "doc_status": "active",
        "title": {"en": "Art Nouveau house", "cs": "Secesní dům v Praze"},
    }
    assert layer_object_display_name(meta) == "Secesní dům v Praze"
    ops = build_layer_object_ops(meta, previously_acked={})
    assert ops[0]["hlavni_prvek"] == "Secesní dům v Praze"


def test_hlavni_prvek_missing_title_falls_back_to_doc_id(tmp_path: Path) -> None:
    """Placeholder-only filenames fall back to doc_id, not Wikidata slug text."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo(), doc_id="doc-fallback")
    meta.filename = "secese_stavba_Q999.md"
    meta.fulltext_path = str(tmp_path / "missing-fulltext.txt")
    assert layer_object_display_name(meta) == "doc-fallback"


def test_build_ops_title_only_no_tags(tmp_path: Path) -> None:
    """Building qualifies when title matches secese gate without tags."""
    meta = _meta(tmp_path, tags=[], geo=_geo())
    meta.extra = {"tags": [], "doc_status": "active", "title": "Secesní nároží"}
    ops = build_layer_object_ops(meta, previously_acked={})
    assert any(op["pr_stav_nazev"] == PR_STAV_BUDOVA for op in ops)


def test_build_ops_filename_only_no_tags(tmp_path: Path) -> None:
    """Building qualifies when filename matches secese gate without tags."""
    meta = _meta(tmp_path, doc_id="doc-fn", tags=[], geo=_geo())
    meta.filename = "Jugendstil-Haus-Brno.pdf"
    meta.extra = {"tags": [], "doc_status": "active"}
    ops = build_layer_object_ops(meta, previously_acked={})
    assert any(op["pr_stav_nazev"] == PR_STAV_BUDOVA for op in ops)


def test_build_ops_secese_term_but_geo_fails(tmp_path: Path) -> None:
    """Title match without qualifying geo does not upsert."""
    meta = _meta(tmp_path, tags=[], geo=_geo(confidence=0.5))
    meta.extra = {"tags": [], "doc_status": "active", "title": "art-nouveau"}
    ops = build_layer_object_ops(meta, previously_acked={})
    assert not any(op["op"] == "upsert" for op in ops)


def test_build_ops_facade_filename_only(tmp_path: Path) -> None:
    """Facade qualifies via image file name when geo and doc title lack secese."""
    image = ImageMeta(
        image_id="img-fn",
        sha256="img",
        file_path="figures/SECESE-detail-east.jpg",
        page_number=1,
        width=10,
        height=10,
        mime="image/jpeg",
        geo_refined=_geo(lat=50.1, lon=14.5),
        extra={"tags": []},
    )
    meta = _meta(tmp_path, tags=[], geo=_geo(), images=[image])
    meta.filename = "plain.pdf"
    meta.extra = {"tags": [], "doc_status": "active"}
    ops = build_layer_object_ops(meta, previously_acked={})
    kinds = {op.get("rag_image_id") for op in ops if op["op"] == "upsert"}
    assert "img-fn" in kinds


def test_build_ops_building_and_facade(tmp_path: Path) -> None:
    """Doc-level → budova; image-level → fasáda; both need secese."""
    image = ImageMeta(
        image_id="img-1",
        sha256="img",
        file_path="img.jpg",
        page_number=1,
        width=10,
        height=10,
        mime="image/jpeg",
        geo_refined=_geo(lat=50.1, lon=14.5),
        extra={"tags": ["secese"]},
    )
    meta = _meta(
        tmp_path,
        tags=["secese"],
        geo=_geo(),
        images=[image],
    )
    ops = build_layer_object_ops(meta, previously_acked={})
    kinds = {(op["op"], op["pr_stav_nazev"], op.get("rag_image_id")) for op in ops}
    assert ("upsert", PR_STAV_BUDOVA, None) in kinds
    assert ("upsert", PR_STAV_FASADA, "img-1") in kinds
    for op in ops:
        assert "fingerprint" in op
        assert "source" not in op
        assert op["fingerprint"] == object_fingerprint(op)


def test_upsert_body_forwards_nonempty_aliases(tmp_path: Path) -> None:
    """Non-empty extra.aliases are sent on Trails upsert and hashed."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo())
    meta.extra["aliases"] = ["Mahlerova vila", "Vila bratrů Mahlerových"]
    ops = build_layer_object_ops(meta, previously_acked={})
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert upserts
    body = upserts[0]
    assert body["aliases"] == ["Mahlerova vila", "Vila bratrů Mahlerových"]
    assert body["fingerprint"] == object_fingerprint(body)
    without = dict(body)
    without.pop("aliases")
    without.pop("fingerprint")
    assert object_fingerprint(body) != object_fingerprint(without)


def test_upsert_body_omits_empty_aliases(tmp_path: Path) -> None:
    """Empty aliases stay off the Trails body for backward compatibility."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo())
    meta.extra["aliases"] = []
    ops = build_layer_object_ops(meta, previously_acked={})
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert upserts
    assert "aliases" not in upserts[0]


def test_document_aliases_caps_count_and_length(tmp_path: Path) -> None:
    """Oversized stored aliases are trimmed to Trails 20×200 before upsert."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo())
    meta.extra["aliases"] = [
        f"alias-{index:02d}-" + ("x" * 250) for index in range(MAX_ALIASES + 5)
    ]
    capped = _document_aliases(meta)
    assert len(capped) == MAX_ALIASES
    assert all(len(item) == MAX_ALIAS_LEN for item in capped)
    assert capped[0].startswith("alias-00-")
    ops = build_layer_object_ops(meta, previously_acked={})
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert upserts
    assert upserts[0]["aliases"] == capped


def test_build_ops_absent_when_hidden(tmp_path: Path) -> None:
    """Retracted docs soft-absent previously acked keys."""
    meta = _meta(tmp_path, tags=["secese"], geo=_geo(), doc_status="retracted")
    key = ack_key("doc-1")
    ops = build_layer_object_ops(meta, previously_acked={key: "oldfp"})
    assert len(ops) == 1
    assert ops[0]["op"] == "absent"
    assert ops[0]["rag_doc_id"] == "doc-1"


def test_maybe_forward_disabled_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flag default off → no HTTP."""
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "secret")
    monkeypatch.delenv("TRAILS_LAYER_OBJECTS_FORWARD", raising=False)
    storage = RagStorage(tmp_path)
    storage.ensure_layout()
    with patch("rag.trails_layer_objects.requests.request") as mocked:
        result = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert result["enabled"] is False
    mocked.assert_not_called()


def test_maybe_forward_runs_when_push_env_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Layer objects forward must not depend on Diff Push env; uses items[]."""
    _enable_forward(monkeypatch)
    monkeypatch.delenv("RAG_SYNC_URL", raising=False)
    monkeypatch.delenv("RAG_SYNC_PUSH_ENABLED", raising=False)
    monkeypatch.delenv("RAG_SYNC_PUSH_ON_INGEST", raising=False)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)

    def fake_request(method: str, url: str, **kwargs: Any) -> Any:
        assert method == "POST"
        assert url.endswith("/catalog/objects")
        body = kwargs["json"]
        assert "items" in body
        assert "objects" not in body
        assert body["items"][0]["op"] == "upsert"
        assert body["items"][0]["pr_stav_nazev"] == PR_STAV_BUDOVA
        assert "fingerprint" in body["items"][0]
        assert "source" not in body["items"][0]
        return _http_ok([_item_status(status="inserted")])

    with (
        patch("rag.trails_layer_objects.requests.request", side_effect=fake_request),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        result = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert result["enabled"] is True
    assert result.get("ok") is True
    assert result.get("forwarded") == 1


def test_mixed_response_acks_only_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 200 with mixed items[].status: ack success, drop invalid, retry unknown."""
    sent = [
        {"op": "upsert", "rag_doc_id": "a", "fingerprint": "fa"},
        {"op": "upsert", "rag_doc_id": "b", "fingerprint": "fb"},
        {"op": "upsert", "rag_doc_id": "c", "fingerprint": "fc"},
    ]
    response = {
        "items": [
            _item_status(rag_doc_id="a", status="inserted"),
            _item_status(rag_doc_id="b", status="invalid"),
            _item_status(rag_doc_id="c", status="weird"),
        ]
    }
    acked, retry, invalid = classify_catalog_response(sent, response)
    assert [row["rag_doc_id"] for row in acked] == ["a"]
    assert [row["rag_doc_id"] for row in invalid] == ["b"]
    assert [row["rag_doc_id"] for row in retry] == ["c"]

    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)

    def fake_request(method: str, url: str, **kwargs: Any) -> Any:
        items = kwargs["json"]["items"]
        statuses = []
        for idx, item in enumerate(items):
            if idx == 0:
                statuses.append(
                    _item_status(rag_doc_id=str(item["rag_doc_id"]), status="inserted")
                )
            else:
                statuses.append(
                    _item_status(rag_doc_id=str(item["rag_doc_id"]), status="invalid")
                )
        return _http_ok(statuses)

    with (
        patch("rag.trails_layer_objects.requests.request", side_effect=fake_request),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        result = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert result.get("forwarded") == 1
    assert result.get("dropped_invalid", 0) >= 0
    acks = storage.trails_objects_ack_path
    assert acks.is_file()


def test_maybe_forward_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP failures queue to outbox; wrapper returns ok=False."""
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)

    with (
        patch(
            "rag.trails_layer_objects.requests.request",
            side_effect=RuntimeError("down"),
        ),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        result = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert result["enabled"] is True
    assert result.get("ok") is False
    assert result.get("queued", 0) >= 1
    assert storage.trails_objects_outbox_path.is_file()


def test_fingerprint_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unchanged fingerprint must not POST again."""
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)
    calls = {"n": 0}

    def fake_request(method: str, url: str, **kwargs: Any) -> Any:
        calls["n"] += 1
        return _http_ok([_item_status(status="inserted")])

    with (
        patch("rag.trails_layer_objects.requests.request", side_effect=fake_request),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        first = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
        second = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert first.get("forwarded") == 1
    assert second.get("forwarded") == 0
    assert calls["n"] == 1


def test_outbox_drain_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Queued ops drain on a later successful call."""
    _enable_forward(monkeypatch)
    outbox = tmp_path / "trails_objects_outbox.json"
    ack = tmp_path / "trails_objects_ack.json"
    body = {
        "op": "upsert",
        "rag_doc_id": "doc-1",
        "rag_image_id": None,
        "lon": 14.4,
        "lat": 50.0,
        "hlavni_prvek": "x",
        "pr_stav_nazev": PR_STAV_BUDOVA,
        "geo_status": "overeno",
        "geo_confidence": 0.9,
        "geo_precision": "building",
    }
    body["fingerprint"] = object_fingerprint(body)
    enqueue_objects_outbox(outbox, [body], error="boom")

    with (
        patch(
            "rag.trails_layer_objects.requests.request",
            side_effect=lambda *a, **k: _http_ok([_item_status(status="inserted")]),
        ),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        drained = drain_objects_outbox(outbox_path=outbox, ack_path=ack)
    assert drained["drained"] == 1
    assert drained["remaining"] == 0


def test_drain_merges_enqueue_during_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outbox drain must not overwrite items enqueued while HTTP is in flight."""
    _enable_forward(monkeypatch)
    outbox = tmp_path / "trails_objects_outbox.json"
    ack = tmp_path / "trails_objects_ack.json"
    body_a: dict[str, Any] = {
        "op": "upsert",
        "rag_doc_id": "doc-a",
        "rag_image_id": None,
        "lon": 14.4,
        "lat": 50.0,
        "hlavni_prvek": "a",
        "pr_stav_nazev": PR_STAV_BUDOVA,
        "geo_status": "overeno",
        "geo_confidence": 0.9,
        "geo_precision": "building",
        "fingerprint": "fp-a",
    }
    body_b: dict[str, Any] = {
        **body_a,
        "rag_doc_id": "doc-b",
        "hlavni_prvek": "b",
        "fingerprint": "fp-b-new",
    }
    enqueue_objects_outbox(outbox, [body_a], error="seed")
    http_started = threading.Event()
    allow_finish = threading.Event()

    def slow_request(method: str, url: str, **kwargs: Any) -> Any:
        http_started.set()
        assert allow_finish.wait(timeout=5)
        return _http_ok([_item_status(rag_doc_id="doc-a", status="inserted")])

    result_box: dict[str, Any] = {}

    def run_drain() -> None:
        with patch("rag.trails_layer_objects.time.sleep"):
            result_box["drain"] = drain_objects_outbox(outbox_path=outbox, ack_path=ack)

    with patch("rag.trails_layer_objects.requests.request", side_effect=slow_request):
        worker = threading.Thread(target=run_drain)
        worker.start()
        assert http_started.wait(timeout=5)
        enqueue_objects_outbox(outbox, [body_b], error="during-http")
        allow_finish.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    remaining = outbox.read_text(encoding="utf-8")
    assert "doc-b" in remaining
    assert "fp-b-new" in remaining


def test_reader_mode_never_forwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """APP_MODE=reader disables forward even with flag on."""
    monkeypatch.setenv("APP_MODE", "reader")
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    with patch("rag.trails_layer_objects.requests.request") as mocked:
        result = maybe_forward_layer_objects(storage, doc_ids=["doc-1"])
    assert result["enabled"] is False
    assert result.get("reason") == "reader_mode"
    mocked.assert_not_called()


def test_sync_dry_run_lists_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backfill dry_run reports would_forward without HTTP."""
    monkeypatch.delenv("TRAILS_LAYER_OBJECTS_FORWARD", raising=False)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)
    with patch("rag.trails_layer_objects.requests.request") as mocked:
        report = sync_layer_objects_to_trails(storage, dry_run=True)
    assert report["dry_run"] is True
    assert report["would_forward"] >= 1
    mocked.assert_not_called()


def test_post_mutate_hooks_parallel_while_push_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forward must finish while Diff Push is still blocked (true concurrency)."""
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)
    push_entered = threading.Event()
    push_release = threading.Event()
    forward_done = threading.Event()

    def hanging_push(*_a: object, **_k: object) -> dict[str, Any]:
        push_entered.set()
        assert push_release.wait(timeout=5)
        return {"pushed": True}

    def fake_request(method: str, url: str, **kwargs: Any) -> Any:
        assert "items" in kwargs["json"]
        return _http_ok([_item_status(status="inserted")])

    def tracking_forward(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = maybe_forward_layer_objects(*args, **kwargs)
        forward_done.set()
        return result

    from rag.mcp_tools import _safe_post_mutate_hooks

    result_box: dict[str, Any] = {}

    def run_hooks() -> None:
        with (
            patch(
                "rag.publish.diff_push.maybe_push_after_ingest",
                side_effect=hanging_push,
            ),
            patch(
                "rag.trails_sync.maybe_forward_layer_objects",
                side_effect=tracking_forward,
            ),
            patch(
                "rag.trails_layer_objects.requests.request",
                side_effect=fake_request,
            ),
            patch("rag.trails_layer_objects.time.sleep"),
        ):
            result_box["out"] = _safe_post_mutate_hooks(
                storage, MagicMock(), doc_ids=["doc-1"]
            )

    worker = threading.Thread(target=run_hooks)
    worker.start()
    assert push_entered.wait(timeout=5)
    assert forward_done.wait(timeout=3)
    assert push_release.is_set() is False
    push_release.set()
    worker.join(timeout=5)
    out = result_box["out"]
    assert out["trails_objects"]["enabled"] is True
    assert out["trails_objects"].get("forwarded") == 1
    assert out["sync_push"].get("pushed") is True


def test_post_mutate_hooks_when_push_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Objects forward still runs when Diff Push raises."""
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)
    from rag.mcp_tools import _safe_post_mutate_hooks

    with (
        patch(
            "rag.publish.diff_push.maybe_push_after_ingest",
            side_effect=RuntimeError("push failed"),
        ),
        patch(
            "rag.trails_layer_objects.requests.request",
            side_effect=lambda *a, **k: _http_ok([_item_status(status="inserted")]),
        ),
        patch("rag.trails_layer_objects.time.sleep"),
    ):
        out = _safe_post_mutate_hooks(storage, MagicMock(), doc_ids=["doc-1"])
    assert out["sync_push"].get("error") == "sync_hook_crashed"
    assert out["trails_objects"].get("forwarded") == 1


def test_doc_ids_from_figure_payload() -> None:
    """verify_image_record results expose doc_id under ``figure``."""
    assert doc_ids_from_mutate_result(
        {"status": "ok", "figure": {"doc_id": "fig-doc", "image_id": "i1"}}
    ) == ["fig-doc"]


def test_merge_mutate_hooks_uses_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_merge_mutate_hooks`` forwards with fallback doc ids when result lacks them."""
    _enable_forward(monkeypatch)
    storage = RagStorage(tmp_path)
    _store_secese(tmp_path, storage)
    from rag.mcp_tools import _merge_mutate_hooks

    calls: list[list[str] | None] = []

    def capture(
        _storage: RagStorage,
        _qdrant: Any,
        *,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        calls.append(doc_ids)
        return {"trails_objects": {"enabled": True, "forwarded": 0}}

    with patch("rag.mcp_tools._safe_post_mutate_hooks", side_effect=capture):
        out = _merge_mutate_hooks(
            {"status": "updated"},
            storage,
            MagicMock(),
            fallback_doc_ids=["doc-1"],
        )
    assert calls == [["doc-1"]]
    assert out["trails_objects"]["enabled"] is True


def test_mcp_tools_wire_hooks_for_update_unsupersede_verify() -> None:
    """AST: update_document / unsupersede_document / verify_image_record call hooks."""
    source = Path("rag/mcp_tools.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {
        "update_document",
        "unsupersede_document",
        "verify_image_record",
    }
    found: dict[str, bool] = {name: False for name in wanted}

    class Visitor(ast.NodeVisitor):
        """Find nested tool defs and whether they call ``_merge_mutate_hooks``."""

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            """Record hook calls inside the three MCP write tools."""
            if node.name in wanted:
                text = ast.dump(node)
                found[node.name] = "_merge_mutate_hooks" in text
            self.generic_visit(node)

    Visitor().visit(tree)
    assert found == {name: True for name in wanted}


def _cross_process_hold_lock(outbox_str: str, ready: Any, release: Any) -> None:
    """Child: hold the outbox fcntl lock until told to release."""
    path = Path(outbox_str)
    with objects_outbox_lock(path):
        ready.put("held")
        release.get()


def _cross_process_enqueue(
    outbox_str: str, started: Any, finished: Any, body: dict[str, Any]
) -> None:
    """Child: enqueue one op (blocks while lock is held by peer)."""
    started.put("start")
    enqueue_objects_outbox(Path(outbox_str), [body], error="cross-process")
    finished.put("done")


def test_outbox_lock_blocks_second_process(tmp_path: Path) -> None:
    """Two processes: second enqueue waits until the first releases fcntl lock."""
    outbox = tmp_path / "trails_objects_outbox.json"
    body: dict[str, Any] = {
        "op": "upsert",
        "rag_doc_id": "doc-x",
        "rag_image_id": None,
        "lon": 14.4,
        "lat": 50.0,
        "hlavni_prvek": "x",
        "pr_stav_nazev": PR_STAV_BUDOVA,
        "geo_status": "overeno",
        "geo_confidence": 0.9,
        "geo_precision": "building",
        "fingerprint": "fp-x",
    }
    ctx = multiprocessing.get_context("spawn")
    ready: Any = ctx.Queue()
    release: Any = ctx.Queue()
    started: Any = ctx.Queue()
    finished: Any = ctx.Queue()
    holder = ctx.Process(
        target=_cross_process_hold_lock, args=(str(outbox), ready, release)
    )
    enqueuer = ctx.Process(
        target=_cross_process_enqueue,
        args=(str(outbox), started, finished, body),
    )
    holder.start()
    assert ready.get(timeout=10) == "held"
    enqueuer.start()
    assert started.get(timeout=10) == "start"
    with pytest.raises(Empty):
        finished.get(timeout=0.4)
    release.put("go")
    assert finished.get(timeout=10) == "done"
    holder.join(timeout=10)
    enqueuer.join(timeout=10)
    assert holder.exitcode == 0
    assert enqueuer.exitcode == 0
    assert "doc-x" in outbox.read_text(encoding="utf-8")
    assert Path(str(outbox) + ".lock").is_file()
