## ECMA418-1 (2025) Tonality
## TODO: reference dBs to slt.common.dB
import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import windows

from .critical_bands import (
    critical_band,
    critical_band_width,
    lower_band_limit,
    upper_band_limit,
)

# def discrete_tone_level(x):
#    pass


def prominence(L, f):
    if f < 1000:
        return L >= 8 + 8.33 * np.log(1000 / f)
    if f >= 1000:
        return L >= 8


def tnr(x, freqs, method="integral", tone_width=1):
    Lt = []
    Ln = []
    x *= x
    valid_freqs = []
    for i, f in enumerate(freqs):
        if f < 89.1 or f > 11200:
            continue
        if i >= (len(freqs) - 1):
            break
        # use for bandwidth calculation (f2 - f1 should be >15% of critical_band_width(f))
        delta_f = freqs[i + tone_width] - freqs[i - tone_width]

        try:
            f1, f2 = lower_band_limit(f), upper_band_limit(f)
        except Exception as e:
            if type(e) == ValueError:
                break

        band = (freqs >= f1) * (freqs <= f2)
        spectrum_band = x[band]
        k = (
            np.where(band)[0][len(spectrum_band) // 2]
            if len(spectrum_band) % 2 == 0
            else np.where(band)[0][len(spectrum_band) // 2 + 1]
        )
        k -= np.where(band)[0][0]
        l = spectrum_band[(k - tone_width) : (k + tone_width + 1)]

        fb = freqs[(i - tone_width) : (i + tone_width + 1)]

        fn = np.concatenate(
            [spectrum_band[: (k - tone_width)], spectrum_band[(k + tone_width + 1) :]]
        )
        if method == "integral":
            n = np.concatenate(
                [
                    spectrum_band[: (k - tone_width)],
                    spectrum_band[(k + tone_width + 1) :],
                ]
            )
            try:
                L_n = np.trapezoid(n) / (len(n))
            except AttributeError:
                L_n = np.trapz(n) / len(n)
            if len(l) == len(fb):
                try:
                    l_t = np.trapezoid(l) / len(l)
                except AttributeError:
                    l_t = np.trapz(l) / len(l)
                # l_t = np.clip(l_t, a_min=2e-32, a_max = None)
                Lt.append(l_t)
                Ln.append(L_n)
                valid_freqs.append(f)
        elif method == "log":
            raise NotImplementedError("log method not implemented")
            try:
                l_t = (np.sum(l) - (l[0] + l[-1])) * (len(band) / 2.0)
                l_t = np.clip(l_t, a_min=2e-32, a_max=None)
                L_n = (np.sum(spectrum_band) * (len(spectrum_band) / 2) - l_t) + (
                    critical_band_width(f) / (np.max(freqs) - np.min(freqs))
                )
                L_n = np.clip(L_n, a_min=2e-32, a_max=None)
                print(L_n, l_t)
                Lt.append(l_t)
                Ln.append(L_n)
                valid_freqs.append(f)
            except:
                continue
        else:
            raise ValueError(f"method {method} not implemented")

    return ((10 * np.log10(Lt)) - (10 * np.log10(Ln))), np.array(valid_freqs)


def prominent_tones(tone_to_noise, freqs):
    p = [prominence(v, f) for v, f in zip(tone_to_noise, freqs)]
    return list(freqs[p]), list(tone_to_noise[p])


def f_prox(fs, fp):
    delta_f_sp = np.abs(fs - fp)
    return (
        delta_f_sp < 21 * 10 ** (1.2 * np.log(fp / 212) ** 1.8) if fp <= 1000 else False
    )


def primary_and_secondary_tones(f_list):
    try:
        assert type(f_list) == list
        assert type(f_list[0]) == tuple
    except:
        raise ValueError("input must be a list of tuples")
    # this looks ugly but the extra cast to array means not needing to sort

    f_ps = []
    for i in range(2):
        f_ps.append(
            f_list.pop(
                np.where(np.array(f_list)[:, 1] == np.max(np.array(f_list)[:, 1]))[0][0]
            )
        )
    return f_ps


def proximate_tones(f_list):
    try:
        assert type(f_list) == tuple
        assert type(f_list[0]) == list
    except:
        # this is confusing - REFACTOR THIS!
        raise ValueError("input must be a tuple of lists")
    f_list = np.array(f_list)
    f, l = f_list[0, :], f_list[1, :]
    assert len(f) == len(l)
    tones = []
    for i in np.arange(len(f) - 1):
        lbl, ubl = lower_band_limit(f[i]), upper_band_limit(f[i])

        # needs clarification, if a tone is Nth highest in a band (N>2) is it ignored?
        # if not then use the following
        # in_band_frequencies = [
        #    (f_, l_) for f_, l_ in zip(f, l) if (f_ > lbl and f_ < ubl) and not f_==f[i]
        # ]
        # if N>2th tones are omitted then
        in_band_frequencies = [
            (f_, l_) for f_, l_ in zip(f, l) if (f_ > lbl and f_ < ubl)
        ]

        if (len(in_band_frequencies)) > 1:
            for ii in range(len(in_band_frequencies) - 1):
                ps = primary_and_secondary_tones(in_band_frequencies[ii : (ii + 2)])
                is_prox = (
                    f_prox(ps[0][0], ps[1][0])
                    if ps[0][0] < ps[1][0]
                    else f_prox(ps[1][0], ps[0][0])
                )
                if is_prox:
                    f_primary = ps[0][0] if ps[0][0] > ps[1][0] else ps[1][0]
                    combined_level = 10 * np.log10(
                        10 ** (0.1 * ps[0][1]) + 10 ** (0.1 * ps[1][1])
                    )
                    tones.append((f_primary, combined_level))
                else:
                    tones.append((f[i], l[i]))
        else:
            tones.append((f[i], l[i]))
    tones = np.array(tones)
    try:
        unique_tones = np.unique(tones[:, 0])
    except:
        return (0, 0)
    output = []
    for ut in unique_tones:
        output.append(
            (
                float(ut),
                float(
                    10 * np.log10(np.sum(10 ** (0.1 * tones[:, 1][tones[:, 0] == ut])))
                ),
            )
        )
    return list(output)


def tonality_ecma(s, fs=16000, fft="real"):
    if not fft == "real":
        raise NotImplementedError("Full FFT not implemented yet")
    x = np.abs(np.fft.rfft(s * windows.hann(len(s))))

    t, freqs = tnr(x, np.fft.rfftfreq(len(s), 1 / fs))

    f_p = prominent_tones(t, freqs)

    if len(f_p) == 0:
        return f_p
    f_p = proximate_tones(f_p)
    return f_p


if __name__ == "__main__":
    print("testing critical bands")
    print("freq\t|lower\t|range\t|upper\t|")
    print("------------------------------")
    for fr in np.fft.rfftfreq(256, 1 / 44100):
        if fr > 89.1 and fr < 11200:
            print(
                f"{fr:.0f}\t|{lower_band_limit(fr):.0f}\t|{critical_band_width(fr):.0f}\t|{upper_band_limit(fr):.0f}\t|"
            )

    print("testing tone level")
    fs = 8000
    L = 0.25
    s = (
        0  # np.random.normal(0, 0.000002, int(fs * L))
        + +np.sin(np.linspace(0, L * 1000 * 2 * np.pi, int(fs * L))) * 0.125
        + np.sin(np.linspace(0, L * 3000 * 2 * np.pi, int(fs * L))) * 0.125
    ) + np.sin(np.linspace(0, L * 250 * 2 * np.pi, int(fs * L))) * 10 ** (0.05 * 0.06)

    x = np.abs(np.fft.rfft(s * windows.hann(len(s))))
    t, freqs = tnr(x, np.fft.rfftfreq(len(s), 1 / fs))
    f, a = plt.subplots(2, 1)
    a[0].semilogx(20 * np.log10(x))
    a[1].semilogx(freqs, t)
    p = [prominence(v, f) for v, f in zip(t, freqs)]
    # a[1].scatter(np.array(freqs)[p], t[p])
    tecma = tonality_ecma(s, fs=fs)
    for tn in tecma:
        a[1].scatter(tn[0], tn[1])
    plt.show()
