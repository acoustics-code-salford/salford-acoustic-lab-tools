from .._lazy import list_attributes as _list_attributes
from .._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
	"dB": (".common_functions", "dB"),
	"dBspl": (".common_functions", "dBspl"),
	"dBw": (".common_functions", "dBw"),
	"loadmat": (".common_functions", "loadmat"),
	"pad": (".common_functions", "pad"),
	"rms": (".common_functions", "rms"),
	"spectrum_to_third_octave": (".common_functions", "spectrum_to_third_octave"),
	"unwrap": (".common_functions", "unwrap"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
	return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
	return _list_attributes(globals(), _EXPORTS)
