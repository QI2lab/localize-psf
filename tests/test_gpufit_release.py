"""Unit tests of release metadata and artifact integrity checks."""

import hashlib
import runpy
import tomllib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.cpu]


@pytest.fixture
def release():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "pin_gpufit_release.py"
    if not script.exists():
        pytest.skip("Release tooling is not part of the runtime wheel")
    return runpy.run_path(str(script)), (root / "pyproject.toml").read_text()


def test_release_pins_both_platforms_without_changing_other_dependencies(release):
    functions, original = release
    metadata = functions["release_metadata"](original)
    digests = {
        metadata["linux-wheel"]: "1" * 64,
        metadata["windows-wheel"]: "2" * 64,
    }
    result = functions["pin_release"](original, metadata["release-tag"], digests)
    before, after = tomllib.loads(original), tomllib.loads(result)
    assert after["project"]["dependencies"] == before["project"]["dependencies"]
    assert after["tool"] == before["tool"]
    original_gpu = before["project"]["optional-dependencies"]["gpu"]
    updated_gpu = after["project"]["optional-dependencies"]["gpu"]
    assert updated_gpu[0] == original_gpu[0]
    for original_dependency, dependency in zip(original_gpu[1:], updated_gpu[1:], strict=True):
        assert dependency.split(";", 1)[1] == original_dependency.split(";", 1)[1]
        assert f"/releases/download/{metadata['release-tag']}/" in dependency
        assert any(f"/{name}#sha256={digest}" in dependency for name, digest in digests.items())


def test_release_rejects_a_tag_other_than_the_declared_release(release):
    functions, project = release
    with pytest.raises(ValueError, match="does not match"):
        functions["pin_release"](project, "gpufit-wheels-v1.2.0-r999", {})


@pytest.mark.parametrize("digest", ["", "invalid", "0" * 63])
def test_release_requires_complete_sha256_digests(release, digest):
    functions, project = release
    metadata = functions["release_metadata"](project)
    with pytest.raises(ValueError, match="SHA256 digest"):
        functions["pin_release"](
            project,
            metadata["release-tag"],
            {metadata["linux-wheel"]: digest, metadata["windows-wheel"]: "0" * 64},
        )


def test_artifact_checksums_are_verified_against_the_actual_bytes(release, tmp_path):
    functions, _ = release
    artifact = tmp_path / "payload.whl"
    artifact.write_bytes(b"artifact integrity input")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    checksums = tmp_path / "SHA256SUMS-platform"
    checksums.write_text(f"{digest}  {artifact.name}\n", encoding="utf-8-sig")
    assert functions["verified_digests"](tmp_path, {artifact.name}) == {artifact.name: digest}
    artifact.write_bytes(b"corrupted artifact input")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        functions["verified_digests"](tmp_path, {artifact.name})
