from ._lazy import list_attributes as _list_attributes
from ._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
    "common": (".common", None),
    "experimental": (".experimental", None),
    "feature_extraction": (".feature_extraction", None),
    "measurement": (".measurement", None),
    "plotting": (".plotting", None),
    "slm_calcs": (".slm_calcs", None),
    "spatial": (".spatial", None),
    "weighting_filters": (".weighting_filters", None),
}

__all__ = ["feature_extraction", "common", "experimental"]


def __getattr__(name):
    return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
    return _list_attributes(globals(), _EXPORTS)
