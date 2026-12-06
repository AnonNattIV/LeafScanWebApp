import io
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402


@pytest.fixture()
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def sample_leaf() -> Path:
    return ROOT / "tests" / "fixtures" / "tomato_healthy.jpg"


def test_index_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"viewport" in res.data


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["classes"] == 16


def test_missing_field(client):
    assert client.post("/predict", data={}).status_code == 400


def test_non_image_is_400_not_500(client):
    res = client.post("/predict", data={"image": (io.BytesIO(b"not an image"), "x.jpg")})
    assert res.status_code == 400
    assert "image" in res.get_json()["error"]


def test_too_large_is_413(client, monkeypatch):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 100)
    res = client.post("/predict", data={"image": (io.BytesIO(b"x" * 1000), "x.jpg")})
    assert res.status_code == 413


def test_predicts_known_leaf(client):
    with sample_leaf().open("rb") as fh:
        res = client.post("/predict", data={"image": (fh, "leaf.jpg")})
    body = res.get_json()
    assert res.status_code == 200
    assert body["label"] == "Tomato_healthy"
    assert "display_label" in body
    confs = [p["confidence"] for p in body["probabilities"]]
    assert confs == sorted(confs, reverse=True)
    assert sum(confs) == pytest.approx(1.0, abs=1e-4)


def test_png_with_alpha(client):
    buf = io.BytesIO()
    Image.new("RGBA", (300, 200), (0, 128, 0, 128)).save(buf, "PNG")
    buf.seek(0)
    assert client.post("/predict", data={"image": (buf, "a.png")}).status_code == 200


def test_example_images_exist(client):
    html = client.get("/").get_data(as_text=True)
    for src in re.findall(r'src="(/static/[^"]+)"', html):
        assert client.get(src).status_code == 200, src


def test_non_leaf_is_unknown(client):
    with (ROOT / "tests" / "fixtures" / "texture_not_leaf.jpg").open("rb") as fh:
        body = client.post("/predict", data={"image": (fh, "t.jpg")}).get_json()
    assert body["label"] == "Unknown"


def test_unknown_not_listed_as_supported(client):
    html = client.get("/").get_data(as_text=True)
    section = html.split("ชนิดโรคพืชที่สามารถตรวจสอบได้")[1]
    assert "Unknown" not in section.split("</section>")[0]


def test_disease_info_keys_match_classes():
    assert set(app_module.DISEASE_INFO) <= set(app_module.CLASS_NAMES)
