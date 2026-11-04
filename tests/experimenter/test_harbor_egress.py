# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage for the Harbor egress sidecar read-timeout override.

Nothing here starts Docker. The unit under test is a file transformation over a
build context, so the tests build fake contexts on disk and assert on what comes
out -- including the parts that must *not* change, since the whole reason this
override copies Harbor's context instead of vendoring one is that the other four
files have to keep tracking upstream byte for byte.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
import yaml

from experimenter.experimenter.components.evaluator import harbor_egress
from experimenter.experimenter.components.evaluator.harbor_egress import (
    READ_TIMEOUT,
    EgressSidecarLayoutError,
    build_patched_sidecar_context,
    has_read_timeout,
    install_egress_sidecar_override,
    patch_gost_config,
    verify_egress_sidecar_override,
)

# Harbor 0.20.0's gost.yaml, verbatim. Copied rather than imported so a change in
# the shape this override depends on shows up as a test failure here.
UPSTREAM_GOST_CONFIG = """\
# addr, so_mark, and file.path must stay in sync with the constants in
# bin/network-policy (GOST_PORT, GOST_MARK, ALLOWLIST); the `reload` interval
# must stay below RELOAD_WAIT there.
services:
  - name: transparent-egress
    addr: ":12345"
    bypass: allowlist
    metadata:
      so_mark: 114514
    handler:
      type: red
      metadata:
        sniffing: true
        sniffing.timeout: 5s
        sniffing.fallback: true
    listener:
      type: red

bypasses:
  - name: allowlist
    whitelist: true
    reload: 1s
    file:
      path: /opt/egress-sidecar/allowlist.txt
"""


OTHER_CONTEXT_FILES = {
    "Dockerfile": "FROM gogost/gost:3.2.7\nCOPY gost.yaml allowlist.txt /opt/egress-sidecar/\n",
    "entrypoint.sh": "#!/bin/sh\nset -eu\nexec /bin/gost -C /opt/egress-sidecar/gost.yaml\n",
    "allowlist.txt": "",
    "bin/network-policy": "#!/bin/sh\nset -eu\nGOST_PORT=12345\n",
}


@pytest.fixture
def sidecar_context(tmp_path: Path) -> Path:
    """A stand-in for the build context Harbor ships, with realistic file modes."""
    source = tmp_path / "harbor-docker-egress-control-sidecar"
    (source / "bin").mkdir(parents=True)
    (source / harbor_egress.GOST_CONFIG_NAME).write_text(UPSTREAM_GOST_CONFIG)
    for name, content in OTHER_CONTEXT_FILES.items():
        path = source / name
        path.write_text(content)
    (source / "entrypoint.sh").chmod(0o755)
    (source / "bin" / "network-policy").chmod(0o755)
    return source


@pytest.fixture(autouse=True)
def _reset_install_state() -> None:
    """Undo the module-level install memo so each test starts uninstalled."""
    harbor_egress._installed = False
    harbor_egress._override_context = None
    harbor_egress._context_root = None


def _red_metadata(config_text: str) -> dict:
    document = yaml.safe_load(config_text)
    handler = document["services"][0]["handler"]
    assert handler["type"] == "red"
    return handler["metadata"]


def test_patch_inserts_read_timeout_into_red_handler() -> None:
    patched = patch_gost_config(UPSTREAM_GOST_CONFIG)

    assert patched is not None
    assert _red_metadata(patched)["readTimeout"] == READ_TIMEOUT


def test_patch_changes_nothing_but_the_timeout() -> None:
    """The override is one key. Anything else it touched would be a silent fork."""
    patched = patch_gost_config(UPSTREAM_GOST_CONFIG)
    assert patched is not None

    before = yaml.safe_load(UPSTREAM_GOST_CONFIG)
    after = yaml.safe_load(patched)
    removed = after["services"][0]["handler"]["metadata"].pop("readTimeout")

    assert removed == READ_TIMEOUT
    assert after == before
    assert len(patched.splitlines()) == len(UPSTREAM_GOST_CONFIG.splitlines()) + 1


def test_patch_is_a_noop_once_upstream_sets_a_timeout() -> None:
    """The override retires itself rather than fighting an upstream fix."""
    already_fixed = UPSTREAM_GOST_CONFIG.replace(
        "        sniffing: true\n",
        "        sniffing: true\n        readTimeout: 300s\n",
    )

    assert has_read_timeout(already_fixed)
    assert patch_gost_config(already_fixed) is None


def test_patch_rejects_a_config_without_a_red_handler() -> None:
    """A restructured upstream must fail loudly, not run with the 15s ceiling back."""
    restructured = UPSTREAM_GOST_CONFIG.replace("      type: red\n      metadata:", "      type: tcp\n      metadata:")

    with pytest.raises(EgressSidecarLayoutError, match="no 'red' handler"):
        patch_gost_config(restructured)


def test_patch_rejects_a_handler_with_no_anchor_key() -> None:
    without_sniffing = """\
services:
  - name: transparent-egress
    handler:
      type: red
      metadata:
        someOtherKey: true
"""

    with pytest.raises(EgressSidecarLayoutError, match="no sniffing metadata"):
        patch_gost_config(without_sniffing)


def test_built_context_bounds_the_timeout(sidecar_context: Path, tmp_path: Path) -> None:
    context = build_patched_sidecar_context(sidecar_context, tmp_path / "dest")

    assert context is not None
    assert has_read_timeout((context / harbor_egress.GOST_CONFIG_NAME).read_text())


def test_built_context_leaves_every_other_file_untouched(sidecar_context: Path, tmp_path: Path) -> None:
    """Including bin/network-policy, which is what enforces the allowlist."""
    context = build_patched_sidecar_context(sidecar_context, tmp_path / "dest")
    assert context is not None

    for name in OTHER_CONTEXT_FILES:
        source_file = sidecar_context / name
        copied = context / name
        assert copied.read_bytes() == source_file.read_bytes(), name
        # Harbor's context hash covers st_mode, and the Dockerfile relies on the
        # executable bit surviving the copy.
        assert stat.S_IMODE(copied.stat().st_mode) == stat.S_IMODE(source_file.stat().st_mode), name

    assert sorted(p.name for p in context.iterdir()) == sorted(p.name for p in sidecar_context.iterdir())


def test_built_context_leaves_harbor_own_copy_alone(sidecar_context: Path, tmp_path: Path) -> None:
    """The whole point of copying: the installed Harbor is never mutated."""
    build_patched_sidecar_context(sidecar_context, tmp_path / "dest")

    assert (sidecar_context / harbor_egress.GOST_CONFIG_NAME).read_text() == UPSTREAM_GOST_CONFIG


def test_built_context_is_reused_on_a_second_call(sidecar_context: Path, tmp_path: Path) -> None:
    dest_root = tmp_path / "dest"

    first = build_patched_sidecar_context(sidecar_context, dest_root)
    second = build_patched_sidecar_context(sidecar_context, dest_root)

    assert second is not None
    assert first == second
    assert has_read_timeout((second / harbor_egress.GOST_CONFIG_NAME).read_text())


def test_no_context_is_built_when_upstream_already_bounds_the_timeout(sidecar_context: Path, tmp_path: Path) -> None:
    config = sidecar_context / harbor_egress.GOST_CONFIG_NAME
    config.write_text(
        config.read_text().replace(
            "        sniffing: true\n",
            "        sniffing: true\n        readTimeout: 300s\n",
        )
    )
    dest_root = tmp_path / "dest"

    assert build_patched_sidecar_context(sidecar_context, dest_root) is None
    assert not dest_root.exists()


def test_built_context_rejects_a_source_without_a_gost_config(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(EgressSidecarLayoutError, match="config not found"):
        build_patched_sidecar_context(empty, tmp_path / "dest")


def test_install_points_harbor_at_the_patched_context(sidecar_context: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harbor_egress, "EGRESS_CONTROL_SIDECAR_CONTEXT_PATH", sidecar_context)
    monkeypatch.setattr(
        harbor_egress.DockerEnvironment,
        "_EGRESS_CONTROL_SIDECAR_CONTEXT_PATH",
        sidecar_context,
    )

    context = install_egress_sidecar_override()

    assert context is not None
    assert harbor_egress.DockerEnvironment._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH == context
    assert has_read_timeout((context / harbor_egress.GOST_CONFIG_NAME).read_text())


def test_install_is_idempotent(sidecar_context: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harbor_egress, "EGRESS_CONTROL_SIDECAR_CONTEXT_PATH", sidecar_context)
    monkeypatch.setattr(
        harbor_egress.DockerEnvironment,
        "_EGRESS_CONTROL_SIDECAR_CONTEXT_PATH",
        sidecar_context,
    )

    assert install_egress_sidecar_override() == install_egress_sidecar_override()


def test_verify_passes_once_the_override_is_installed(sidecar_context: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harbor_egress, "EGRESS_CONTROL_SIDECAR_CONTEXT_PATH", sidecar_context)
    monkeypatch.setattr(
        harbor_egress.DockerEnvironment,
        "_EGRESS_CONTROL_SIDECAR_CONTEXT_PATH",
        sidecar_context,
    )

    assert verify_egress_sidecar_override() == install_egress_sidecar_override()


def test_verify_fails_when_the_resolved_sidecar_is_unbounded(
    sidecar_context: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guards against an override that stopped applying, not just one never installed."""
    monkeypatch.setattr(harbor_egress, "EGRESS_CONTROL_SIDECAR_CONTEXT_PATH", sidecar_context)
    monkeypatch.setattr(
        harbor_egress.DockerEnvironment,
        "_EGRESS_CONTROL_SIDECAR_CONTEXT_PATH",
        sidecar_context,
    )
    monkeypatch.setattr(harbor_egress, "install_egress_sidecar_override", lambda: None)

    with pytest.raises(EgressSidecarLayoutError, match="does not bound readTimeout"):
        verify_egress_sidecar_override()


def test_installed_harbor_still_has_the_shape_the_override_expects() -> None:
    """Fails on a Harbor upgrade that moved the sidecar config out from under us."""
    config = harbor_egress.EGRESS_CONTROL_SIDECAR_CONTEXT_PATH / harbor_egress.GOST_CONFIG_NAME
    assert config.is_file(), f"harbor egress sidecar config missing at {config}"

    # Either we can bound it or upstream already did; both are fine, a third
    # outcome is not.
    text = config.read_text()
    assert has_read_timeout(text) or patch_gost_config(text) is not None
