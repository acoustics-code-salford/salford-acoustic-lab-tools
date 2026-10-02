from .._lazy import list_attributes as _list_attributes
from .._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
	"AWeighting": (".weighting_filters_functions", "AWeighting"),
	"A_WEIGHTING": (".weightings", "A_WEIGHTING"),
	"AuditoryFilter": (".weighting_filters_functions", "AuditoryFilter"),
	"CWeighting": (".weighting_filters_functions", "CWeighting"),
	"C_WEIGHTING": (".weightings", "C_WEIGHTING"),
	"C_weighting": (".weighting_filters_functions", "C_weighting"),
	"CriticalBandFilter": (".weighting_filters_functions", "CriticalBandFilter"),
	"DOG_WEIGHTING": (".weightings", "DOG_WEIGHTING"),
	"DogWeighting": (".weighting_filters_functions", "DogWeighting"),
	"ThirdOctaveAuditoryFilter": (".weighting_filters_functions", "ThirdOctaveAuditoryFilter"),
	"ThirdOctaveFilterbank": (".weighting_filters_functions", "ThirdOctaveFilterbank"),
	"WeightingFilter": (".weighting_filters_functions", "WeightingFilter"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
	return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
	return _list_attributes(globals(), _EXPORTS)