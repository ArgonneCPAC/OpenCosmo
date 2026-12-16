from __future__ import annotations

import subprocess
import sys
import textwrap

import opencosmo.analysis
import pytest


def _run_python(source: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        capture_output=True,
        check=False,
        text=True,
    )


def test_analysis_submodules_import_from_package():
    result = _run_python(
        """
        import opencosmo.analysis.plotting
        import opencosmo.analysis.statistics
        from opencosmo.analysis import plotting, statistics

        assert plotting.hist1d.__module__ == "opencosmo.analysis.plotting"
        assert statistics.hist1d.__module__ == "opencosmo.analysis.statistics"
        """
    )
    assert result.returncode == 0, result.stderr


def test_statistics_tools_are_available_at_package_level():
    result = _run_python(
        """
        from opencosmo.analysis import binned_statistic, hist1d, hist2d

        assert binned_statistic.__module__ == "opencosmo.analysis.statistics"
        assert hist1d.__module__ == "opencosmo.analysis.statistics"
        assert hist2d.__module__ == "opencosmo.analysis.statistics"
        """
    )
    assert result.returncode == 0, result.stderr


def test_statistics_tools_do_not_require_yt():
    result = _run_python(
        """
        import builtins

        real_import = builtins.__import__
        blocked = {"pyxsim", "unyt", "yt"}

        def import_without_yt(name, *args, **kwargs):
            if name.split(".")[0] in blocked:
                raise ModuleNotFoundError(f"No module named {name!r}")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = import_without_yt

        from opencosmo.analysis import binned_statistic, hist1d, hist2d

        assert binned_statistic.__module__ == "opencosmo.analysis.statistics"
        assert hist1d.__module__ == "opencosmo.analysis.statistics"
        assert hist2d.__module__ == "opencosmo.analysis.statistics"
        """
    )
    assert result.returncode == 0, result.stderr


def test_unknown_analysis_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="not_a_tool"):
        _missing_tool = opencosmo.analysis.not_a_tool
