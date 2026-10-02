from .._lazy import list_attributes as _list_attributes
from .._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
	"critical_bands": (".critical_bands", None),
	"spectral_features": (".spectral_features", None),
	"time_domain_features": (".time_domain_features", None),
	"tonality": (".tonality", None),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
	return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
	return _list_attributes(globals(), _EXPORTS)
