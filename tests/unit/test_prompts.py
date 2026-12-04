from __future__ import annotations

import pytest
from jinja2.exceptions import SecurityError, UndefinedError

from geokit_core.pack import load_pack
from geokit_core.pack.prompts import PROMPT_VARIABLES, prompt_context, render, template_variables
from tests.conftest import DEMO


@pytest.fixture(scope="module")
def pack():
    return load_pack(DEMO)


def test_every_demo_prompt_renders_in_every_language(pack):
    for name in ("answer_synthesis", "figure_caption", "entity_extract"):
        source = pack.prompt_source(name)
        assert template_variables(source) <= PROMPT_VARIABLES
        for lang in pack.manifest.languages:
            text = render(source, pack.manifest, lang)
            assert "{{" not in text and "{%" not in text


def test_labels_follow_language(pack):
    source = pack.prompt_source("entity_extract")
    assert "fountain: kašna" in render(source, pack.manifest, "cs")
    assert "fountain: fountain" in render(source, pack.manifest, "en")


def test_missing_translation_falls_back_to_primary(pack):
    ctx = prompt_context(pack.manifest, "de")
    assert ctx["domain"]["title"] == "Public fountains (demo)"
    assert ctx["language"] == "de"


def test_undefined_variable_fails_loudly(pack):
    with pytest.raises(UndefinedError):
        render("{{ secret }}", pack.manifest)


def test_sandbox_blocks_attribute_escape(pack):
    with pytest.raises(SecurityError):
        render("{{ domain.__class__.__mro__ }}", pack.manifest)
