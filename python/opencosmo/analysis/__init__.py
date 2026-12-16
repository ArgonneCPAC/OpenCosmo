from importlib import import_module
from typing import Any

from .mpi import gather, reduce

__all__ = [
    "binned_statistic",
    "gather",
    "hist1d",
    "hist2d",
    "reduce",
]

_STATISTICS_TOOLS = frozenset({"binned_statistic", "hist1d", "hist2d"})
_YT_VIZ_TOOLS = frozenset(
    {
        "ProjectionPlot",
        "SlicePlot",
        "ParticleProjectionPlot",
        "ProfilePlot",
        "PhasePlot",
        "visualize_halo",
        "halo_projection_array",
        "animate_halos",
    }
)
_YT_UTILS_TOOLS = frozenset({"create_yt_dataset"})
_SUBMODULES = frozenset({"plotting", "statistics"})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return import_module(f".{name}", package=__name__)
    if name in _STATISTICS_TOOLS:
        module = import_module(".statistics", package=__name__)
    elif name in _YT_VIZ_TOOLS:
        module = import_module(".yt_viz", package=__name__)
    elif name in _YT_UTILS_TOOLS:
        module = import_module(".yt_utils", package=__name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)


def __dir__() -> list[str]:
    lazy_names = _STATISTICS_TOOLS | _YT_VIZ_TOOLS | _YT_UTILS_TOOLS | _SUBMODULES
    return sorted(set(globals()) | lazy_names)
