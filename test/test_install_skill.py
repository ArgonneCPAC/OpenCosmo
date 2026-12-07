from __future__ import annotations

import importlib
import io
import tarfile
import urllib.error
from pathlib import Path

import opencosmo
import pytest
from click.testing import CliRunner
from opencosmo.cli import cli

# opencosmo.analysis.__getattr__ blocks `from opencosmo.analysis import skill`
skill = importlib.import_module("opencosmo.analysis.skill")


def __archive(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def __fake_urlopen(archives: dict[str, bytes]):
    def urlopen(request, timeout=None):
        url = request.full_url
        tag = url.rsplit("/", 2)[-2]
        if not url.endswith(skill.ASSET_NAME) or tag not in archives:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore
        return io.BytesIO(archives[tag])

    return urlopen


GOOD = {
    "opencosmo-library/SKILL.md": "new",
    "opencosmo-library/references/a.md": "ref",
}


def test_installs_local_and_replaces_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        skill.urllib.request, "urlopen", __fake_urlopen({"1.0.0": __archive(GOOD)})
    )
    dest = skill.resolve_destination("pi", True, tmp_path)
    dest.mkdir(parents=True)
    (dest / "stale.md").write_text("old")

    result = skill.install_skill("pi", local=True, version="1.0.0", cwd=tmp_path)

    assert result == skill.SkillInstalled(path=dest, tag="1.0.0")
    assert (dest / "SKILL.md").read_text() == "new"
    assert (dest / "references" / "a.md").read_text() == "ref"
    assert not (dest / "stale.md").exists()
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]


@pytest.mark.parametrize(
    ("agent", "global_rel", "local_rel"),
    [
        ("pi", ".agents/skills", ".agents/skills"),
        ("opencode", ".agents/skills", ".agents/skills"),
        ("codex", ".agents/skills", ".agents/skills"),
        ("claude", ".claude/skills", ".claude/skills"),
    ],
)
def test_destinations(agent, global_rel, local_rel, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert skill.resolve_destination(agent, False) == (
        tmp_path / "home" / global_rel / skill.SKILL_NAME
    )
    assert skill.resolve_destination(agent, True, tmp_path) == (
        tmp_path / local_rel / skill.SKILL_NAME
    )


def test_missing_tag_fails_without_touching_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(skill.urllib.request, "urlopen", __fake_urlopen({}))
    dest = skill.resolve_destination("pi", True, tmp_path)
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_text("keep")

    result = skill.install_skill("pi", local=True, version="9.9.9", cwd=tmp_path)

    assert isinstance(result, skill.SkillInstallFailed)
    assert "404" in result.reason
    assert (dest / "SKILL.md").read_text() == "keep"


def test_tag_without_skill_folder_fails(tmp_path, monkeypatch):
    archive = __archive({"other/README.md": "x"})
    monkeypatch.setattr(
        skill.urllib.request, "urlopen", __fake_urlopen({"1.0.0": archive})
    )
    result = skill.install_skill("pi", local=True, version="1.0.0", cwd=tmp_path)
    assert isinstance(result, skill.SkillInstallFailed)
    assert "SKILL.md" in result.reason


def test_unknown_agent():
    assert isinstance(skill.install_skill("nope"), skill.SkillInstallFailed)


def test_cli_rejects_unknown_agent():
    result = CliRunner().invoke(cli, ["install-skill", "nope"])
    assert result.exit_code != 0


def test_cli_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tag = skill.release_tag(opencosmo.__version__)
    monkeypatch.setattr(
        skill.urllib.request, "urlopen", __fake_urlopen({tag: __archive(GOOD)})
    )
    result = CliRunner().invoke(cli, ["install-skill", "pi", "--local"])
    assert result.exit_code == 0, result.output
    assert (Path(".agents/skills") / skill.SKILL_NAME / "SKILL.md").is_file()


def test_asset_url():
    assert skill.asset_url("1.2.3") == (
        "https://github.com/ArgonneCPAC/OpenCosmo/releases/download/1.2.3/"
        "opencosmo-skill.tar.gz"
    )


def test_prerelease_version_maps_to_tag():
    assert skill.release_tag("1.5.0-b1") == "1.5.0b1"
    assert skill.release_tag("1.5.0") == "1.5.0"
    assert skill.asset_url("1.5.0-b1").split("/")[-2] == "1.5.0b1"
