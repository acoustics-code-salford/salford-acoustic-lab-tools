from .._lazy import list_attributes as _list_attributes
from .._lazy import resolve_attribute as _resolve_attribute

_EXPORTS = {
	"deconvolve": (".farina", "deconvolve"),
	"delta_t": (".farina", "delta_t"),
	"find_nearest": (".farina", "find_nearest"),
	"generate_fft_inverse": (".sine_sweeps", "generate_fft_inverse"),
	"generate_forward_sine_sweep": (".sine_sweeps", "generate_forward_sine_sweep"),
	"generate_inverse_filter": (".sine_sweeps", "generate_inverse_filter"),
	"generate_inverse_sine_sweep": (".sine_sweeps", "generate_inverse_sine_sweep"),
	"lin2log": (".farina", "lin2log"),
	"plot_magnitude": (".farina", "plot_magnitude"),
	"recursive_first_element": (".farina", "recursive_first_element"),
	"separate_impulses": (".farina", "separate_impulses"),
	"shift_spectrum": (".farina", "shift_spectrum"),
	"signed_max": (".farina", "signed_max"),
	"stretch_spectrum": (".farina", "stretch_spectrum"),
	"thd": (".farina", "thd"),
	"taylor_convolve": (".farina", "taylor_convolve"),
	"volterra_convolve": (".farina", "volterra_convolve"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
	return _resolve_attribute(__name__, name, _EXPORTS)


def __dir__():
	return _list_attributes(globals(), _EXPORTS)
