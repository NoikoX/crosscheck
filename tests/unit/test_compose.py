"""The compose file wires the app to its own Qdrant, pinned to a fixed version."""

import yaml

from crosscheck.config import PROJECT_ROOT

COMPOSE = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))


def test_images_are_pinned():
    services = COMPOSE["services"]
    assert services["qdrant"]["image"].startswith("qdrant/qdrant:v")
    assert services["phoenix"]["image"].startswith("arizephoenix/phoenix:version-")


def test_phoenix_without_login_is_reachable_from_this_computer_only():
    phoenix = COMPOSE["services"]["phoenix"]
    assert phoenix["environment"]["PHOENIX_ENABLE_AUTH"] == "false"
    assert all(p.startswith("127.0.0.1:") for p in phoenix["ports"])
    assert phoenix["environment"]["PHOENIX_TELEMETRY_ENABLED"] == "false"


def test_app_sends_traces_to_the_phoenix_service():
    app = COMPOSE["services"]["app"]
    assert app["environment"]["PHOENIX_COLLECTOR_ENDPOINT"] == "http://phoenix:6006"
    assert "phoenix" in app["depends_on"]


def test_app_reaches_qdrant_by_service_name_and_waits_for_it():
    app = COMPOSE["services"]["app"]
    assert app["environment"]["QDRANT_URL"] == "http://qdrant:6333"
    assert app["depends_on"]["qdrant"]["condition"] == "service_healthy"
