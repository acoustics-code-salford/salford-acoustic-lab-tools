from .._lazy import list_attributes as _list_attributes
from .._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
	"hearing_models": (".hearing_models", None),
	"loudness": (".hearing_models.loudness", None),
	"layered_earth_model" : (".layered_earth_model.layered_earth", None)
}

__all__ = ["loudness", "layered_earth_model"]


def __getattr__(name):
	return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
	return _list_attributes(globals(), _EXPORTS)
