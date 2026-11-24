"""The compose file wires the app to its own Qdrant, pinned to a fixed version."""

import yaml

from crosscheck.config import PROJECT_ROOT

COMPOSE = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))


def test_qdrant_image_is_pinned():
    image = COMPOSE["services"]["qdrant"]["image"]
    assert image.startswith("qdrant/qdrant:v") and not image.endswith(":latest")


def test_app_reaches_qdrant_by_service_name_and_waits_for_it():
    app = COMPOSE["services"]["app"]
    assert app["environment"]["QDRANT_URL"] == "http://qdrant:6333"
    assert app["depends_on"]["qdrant"]["condition"] == "service_healthy"
