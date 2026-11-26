"""Find extrema for individual cycles."""

import numpy as np

from neurodsp.filt import filter_signal
from neurodsp.filt.fir import compute_filter_length

from bycycle.utils.checks import check_param_range
from bycycle.cyclepoints.zerox import find_flank_zerox

###################################################################################################
###################################################################################################

def find_extrema(sig, fs, f_range, boundary=0, first_extrema='peak',
                 filter_kwargs=None, pass_type='bandpass', pad=True):
    """Identify peaks and troughs in a time series.

    Parameters
    ----------
    sig : 1d array
        Time series.
    fs : float
        Sampling rate, in Hz.
    f_range : tuple of (float, float)
        Frequency range, in Hz, to narrowband filter the signal, used to find zero-crossings.
    boundary : int, optional, default: 0
        Number of samples from edge of the signal to ignore.
    first_extrema: {'peak', 'trough', None}
        If 'peak', then force the output to begin with a peak and end in a trough.
        If 'trough', then force the output to begin with a trough and end in peak.
        If None, force nothing.
    filter_kwargs : dict, optional, default: None
        Keyword arguments to :func:`~neurodsp.filt.filter.filter_signal`,
        such as 'n_cycles' or 'n_seconds' to control filter length.
    pass_type : str, optional, default: 'bandpass'
        Which kind of filter pass_type is consistent with the frequency definition provided.
    pad : bool, optional, default: True
        Whether to pad ``sig`` with zeros to prevent missed cyclepoints at the edges.

    Returns
    -------
    peaks : 1d array
        Indices at which oscillatory peaks occur in the input ``sig``.
    troughs : 1d array
        Indices at which oscillatory troughs occur in the input ``sig``.

    Notes
    -----
    This function assures that there are the same number of peaks and troughs
    if the first extrema is forced to be either peak or trough.

    Examples
    --------
    Find the locations of peaks and burst in a signal:

    >>> from neurodsp.sim import sim_bursty_oscillation
    >>> fs = 500
    >>> sig = sim_bursty_oscillation(10, fs, freq=10)
    >>> peaks, troughs = find_extrema(sig, fs, f_range=(8, 12))
    """

    # Ensure arguments are within valid range
    check_param_range(fs, 'fs', (0, np.inf))

    # Set default filtering parameters
    if filter_kwargs is None:
        filter_kwargs = {}
        # If not defined, set default filter length (ndsp defaults to n_cycles of 3)
        filter_kwargs['n_cycles'] = 3

    # Get the original signal and filter lengths
    sig_len = len(sig)
    filt_len = 0

    # Pad beginning of signal with zeros to prevent missing cyclepoints
    if pad:

        filt_len = compute_filter_length(fs, pass_type, f_range[0], f_range[1],
                                         n_seconds=filter_kwargs.get('n_seconds', None),
                                         n_cycles=filter_kwargs.get('n_cycles', None))

        # Pad the signal
        sig = np.pad(sig, int(np.ceil(filt_len/2)), mode='constant')

    # Narrowband filter signal
    sig_filt = filter_signal(sig, fs, pass_type, f_range, remove_edges=False, **filter_kwargs)

    # Find rising and decaying zero-crossings (narrowband)
    rise_xs = find_flank_zerox(sig_filt, 'rise')
    decay_xs = find_flank_zerox(sig_filt, 'decay')

    # A window with no alternating rise and decay has no cycle to mark.
    if len(rise_xs) == 0 or len(decay_xs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    def _next_crossing(crossings, after):
        for idx, sample in enumerate(crossings):
            if sample > after:
                return sample, crossings[idx:]
        return None, crossings

    # Peaks sit between a rise and the next decay. Stop when a rise has no later decay:
    # the old code took argmax of that empty slice and crashed the score step.
    peak_list = []
    remaining_decays = decay_xs
    for last_rise in rise_xs:
        next_decay, remaining_decays = _next_crossing(remaining_decays, last_rise)
        if next_decay is None:
            break
        segment = sig[last_rise:next_decay]
        if segment.size == 0:
            break
        peak_list.append(int(np.argmax(segment) + last_rise))

    trough_list = []
    remaining_rises = rise_xs
    for last_decay in decay_xs:
        next_rise, remaining_rises = _next_crossing(remaining_rises, last_decay)
        if next_rise is None:
            break
        segment = sig[last_decay:next_rise]
        if segment.size == 0:
            break
        trough_list.append(int(np.argmin(segment) + last_decay))

    peaks = np.asarray(peak_list, dtype=int)
    troughs = np.asarray(trough_list, dtype=int)

    # Remove padding
    peaks = peaks - int(np.ceil(filt_len/2))
    troughs = troughs - int(np.ceil(filt_len/2))

    # Remove peaks and trough outside the boundary limit
    peaks = peaks[np.logical_and(peaks > boundary, peaks < sig_len - boundary)]
    troughs = troughs[np.logical_and(troughs > boundary, troughs < sig_len - boundary)]

    # Force the first extrema to be as desired & assure equal # of peaks and troughs
    if len(peaks) == 0 or len(troughs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if first_extrema == 'peak':
        troughs = troughs[1:] if peaks[0] > troughs[0] else troughs
        peaks = peaks[:-1] if peaks[-1] > troughs[-1] else peaks
    elif first_extrema == 'trough':
        peaks = peaks[1:] if troughs[0] > peaks[0] else peaks
        troughs = troughs[:-1] if troughs[-1] > peaks[-1] else troughs
    elif first_extrema is None:
        pass
    else:
        raise ValueError('Parameter "first_extrema" is invalid')

    return peaks, troughs
