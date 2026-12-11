"""Pin the tested release wheels after checking their recorded SHA256 digests."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path


def release_metadata(project: str) -> dict[str, str]:
    """Read the release tag and portable platform filenames from pyproject."""
    release = tomllib.loads(project)["tool"]["localize-psf"]["gpufit-wheels"]
    if re.fullmatch(r"gpufit-wheels-v1\.2\.0-r[1-9][0-9]*", release["release-tag"]) is None:
        raise ValueError("Invalid GPUfit release tag.")
    expected = {
        "linux-wheel": "pygpufit-1.2.0-py3-none-manylinux_2_28_x86_64.whl",
        "windows-wheel": "pygpufit-1.2.0-py3-none-win_amd64.whl",
    }
    for platform, filename in expected.items():
        if release[platform] != filename:
            raise ValueError(f"Unsupported {platform}: {release[platform]}")
    return release


def pin_release(project: str, tag: str, digests: dict[str, str]) -> str:
    """Update both dependency URLs, retaining their installation markers."""
    release = release_metadata(project)
    if tag != release["release-tag"]:
        raise ValueError(f"Release tag {tag} does not match {release['release-tag']}.")
    filenames = {release["linux-wheel"], release["windows-wheel"]}
    if digests.keys() != filenames or any(
        re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in digests.values()
    ):
        raise ValueError("Expected a SHA256 digest for each configured platform wheel.")

    dependencies = tomllib.loads(project)["project"]["optional-dependencies"]["gpu"]
    native = [value for value in dependencies if value.lower().startswith("pygpufit @")]
    if len(native) != 2:
        raise ValueError("Expected exactly two platform-specific GPUfit dependencies.")
    selected = set()
    for dependency in native:
        _, separator, marker = dependency.partition(";")
        if not separator:
            raise ValueError("GPUfit dependencies require platform markers.")
        if "sys_platform == 'linux'" in marker:
            filename = release["linux-wheel"]
        elif "sys_platform == 'win32'" in marker:
            filename = release["windows-wheel"]
        else:
            raise ValueError(f"Unsupported GPUfit platform marker: {marker}")
        selected.add(filename)
        url = f"https://github.com/QI2lab/localize-psf/releases/download/{tag}/{filename}"
        replacement = f"pyGpufit @ {url}#sha256={digests[filename]} ; {marker.strip()}"
        original = json.dumps(dependency)
        if project.count(original) != 1:
            raise ValueError("Expected one quoted occurrence of each GPUfit dependency.")
        project = project.replace(original, json.dumps(replacement), 1)
    if selected != filenames:
        raise ValueError("Expected one GPUfit dependency for each supported platform.")
    tomllib.loads(project)
    return project


def verified_digests(wheelhouse: Path, filenames: set[str]) -> dict[str, str]:
    """Verify actual wheel bytes against the checksums emitted by the build jobs."""
    if {wheel.name for wheel in wheelhouse.glob("*.whl")} != filenames:
        raise ValueError("Release artifacts do not match the configured platform wheels.")
    recorded = {}
    for checksum in wheelhouse.glob("SHA256SUMS-*"):
        for line in checksum.read_text(encoding="utf-8-sig").splitlines():
            digest, filename = line.split()
            if filename in recorded:
                raise ValueError(f"Duplicate wheel checksum: {filename}")
            recorded[filename] = digest
    if recorded.keys() != filenames:
        raise ValueError("Expected recorded checksums for both platform wheels.")
    for filename in filenames:
        with (wheelhouse / filename).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != recorded[filename]:
            raise ValueError(f"SHA256 mismatch: {filename}")
    return recorded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    arguments = parser.parse_args()
    project = arguments.project.read_text(encoding="utf-8")
    release = release_metadata(project)
    digests = verified_digests(
        arguments.wheelhouse, {release["linux-wheel"], release["windows-wheel"]}
    )
    updated = pin_release(project, arguments.tag, digests)
    arguments.project.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
