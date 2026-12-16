"""The README's screenshots: every image exists, none is shown twice or left unused."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _image_paths(text: str) -> list[str]:
    html = re.findall(r'<img[^>]*\bsrc="([^"]+)"', text)
    markdown = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)
    return html + markdown


def _local_images() -> list[str]:
    return [p for p in _image_paths(README) if not p.startswith("http")]


def test_every_image_in_the_readme_exists():
    images = _local_images()
    assert images
    missing = [p for p in images if not (ROOT / p).exists()]
    assert not missing, missing


def test_every_image_has_alt_text():
    html = re.findall(r'<img[^>]*\balt="([^"]*)"', README)
    markdown = re.findall(r"!\[([^\]]*)\]\([^)]+\)", README)
    assert html and all(alt.strip() for alt in html + markdown)


def test_every_screenshot_file_is_used_in_the_readme():
    shots = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "screenshots").rglob("*.png"))
    used = set(_local_images())
    unused = [s for s in shots if s not in used]
    assert shots and not unused, unused


def test_the_dashboard_image_is_shown_once_and_there_is_no_gallery_section():
    assert README.count("metabase_dashboard.png") == 1
    assert "## Screenshots" not in README


def test_each_screenshot_sits_in_the_section_it_illustrates():
    def section_of(image: str) -> str:
        position = README.index(image)
        return re.findall(r"^## (.+)$", README[:position], re.M)[-1]

    expected = {
        "screenshots/metabase_dashboard.png": "Dashboard (Metabase)",
        "screenshots/airflow_dag_run.png": "Orchestration (Airflow)",
        "screenshots/mlflow_runs.png": "Experiment tracking (stage 5)",
        "screenshots/deploy/04_docs.png": "Model serving (stage 6)",
        "screenshots/api/04_predict_validation_error.png": "Model serving (stage 6)",
        "screenshots/api/06_model_info.png": "Model serving (stage 6)",
        "screenshots/deploy/05_docker_images.png": "Packaging and deployment (stage 7)",
        "screenshots/deploy/01_health.png": "Packaging and deployment (stage 7)",
    }
    for image, section in expected.items():
        assert section_of(image) == section, image
