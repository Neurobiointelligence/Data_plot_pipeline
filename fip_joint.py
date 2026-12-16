"""FIP 415 nm 보정 — GUI 와 같은 Joint 방식 (3_FIP_preprocessing 이 사용).

출처: GUI 의 foraging_gui/Preprocessing.py (2026-11-17 최종본). FIP_Photometry_Pipeline_Guide_2026-12-08.md 의
부록 A 에 실린 코드를 그대로 옮겼고, 설정값 (photometry_settings) 만 아래 상수로 바꿨다. GUI 의 보정이 바뀌면
이 파일도 같이 바꾼다.

GUI 와 다른 점 (2026-12-16): 세션 처음 JOINT_EVENT_KEEP_START_S (120 s) 는 이벤트 후보로 빼지 않고 항상 fit 에
넣는다. 맨 앞을 빼면 그 구간의 기준선이 외삽이 되는데, 초반 표백 항 exp(-t/60 s) 와 415 의 초반 감소가 서로
구분되지 않아 fitted 가 크게 어긋났다 (470 dF/F 시작부 −10 %). 그래서 세션 시작부 dF/F 는 GUI 결과와 다를 수
있다. 0 으로 두면 GUI 와 같다.

    log(target) = 완만한 표백 곡선 (spline + exp) + 415 nm (느림 / 움직임 / 빠름 대역마다 gain)

300 초 창을 5 초씩 옮기며 맞춰 이어 붙이고, 큰 반응 구간은 빼고 다시 맞춘다 (2 회).
dF/F (%) = (target − fitted) / fitted × 100. target 과 415 는 맞추기 전에 5 Hz 저역 통과한다.
"""
import logging

import numpy as np
import pandas as pd

_log = logging.getLogger('fip_joint')

# ── 설정 (GUI photometry_settings 와 같은 값) ─────────────────────────────
FPS = 20
LOWPASS_HZ = 5.0
IRLS_CONSTANT = 4.685
JOINT_KNOT_S = 900.0
JOINT_WINDOW_S = 300.0
JOINT_EXCLUDE_EVENTS = True

# Fixed design of the joint fit (joint_dff); only the spline knot spacing is
# a shared setting (JOINT_KNOT_S). One segment, not two,
# for sessions under 1350 s: on the short sessions it kept 2% slow events of
# 3 min at 34-60% instead of 18-37%, with slow error and coupling unchanged.
JOINT_FIT_MIN_SEGMENTS = 1
JOINT_FIT_EXP_TAUS_S = (60.0,)
JOINT_FIT_ISO_BANDS_HZ = (0.05, 1.0)
JOINT_FIT_BAND_ORDER = 2
JOINT_FIT_MAX_ITER = 100
JOINT_FIT_TOL = 1e-4
JOINT_FIT_MIN_SAMPLES = 200
# QC warnings only; they do not change the fit. A 415 nm trace this close to
# the camera's 1.0 floor, or a gain this large, means 415 cannot describe the
# artifact (any 415-based correction is unreliable on such a session).
JOINT_FIT_FLOOR_MARGIN = 0.05
JOINT_FIT_MAX_ABS_GAIN = 5.0
# Candidate events left out of the joint fit (joint_dff exclude_events): a
# stretch where the dF/F is more than JOINT_EVENT_Z robust SDs from its median,
# either sign, for at least JOINT_EVENT_MIN_S, widened by JOINT_EVENT_PAD_S on
# each side. Found on a whole-session fit, then re-read after each refit.
# Benchmarked on 61 real sessions with known events injected (2026-11-17): a
# 15 s peak of 10 % kept 98 % of its height instead of 93 %, a 60 s one 97-99 %
# instead of 82-96 %, and the trace beside a peak was pushed below zero by
# under 1 % of the peak height instead of about 4 %. The refit is skipped
# when the candidates would leave less than JOINT_EVENT_MIN_KEEP of the samples.
# A stretch longer than JOINT_EVENT_MAX_SHARE of the fit's window (of the knot
# spacing for a whole-session fit) stays in: the window absorbs a change that
# slow anyway, and a window left with a few seconds of data extrapolated its
# baseline by a factor of e^29 on a real 75-minute session. A refit that moves
# the reference by more than JOINT_EVENT_MAX_REF_CHANGE times the first fit's
# anywhere is discarded as unstable, and the previous fit is kept.
JOINT_EVENT_Z = 2.0
JOINT_EVENT_MIN_S = 1.0
JOINT_EVENT_PAD_S = 5.0
JOINT_EVENT_PASSES = 2
JOINT_EVENT_MIN_KEEP = 0.4
JOINT_EVENT_MAX_SHARE = 0.5
JOINT_EVENT_MAX_REF_CHANGE = 1.5
# Not in the GUI: the first JOINT_EVENT_KEEP_START_S seconds of the recording
# always stay in the fit. Left out, the start is extrapolated, and there the
# early-bleaching term exp(-t/60 s) and the early fall of 415 cannot be told
# apart, which pushed the reference ~10 % off on a real session. About 2 x the
# exp tau, so the term is pinned by data. 0 = the GUI's behavior.
JOINT_EVENT_KEEP_START_S = 120.0


def _robust_sd(values):
    """MAD-based SD estimate, unaffected by a few artifact frames."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    mad = np.median(np.abs(values - np.median(values)))
    return float(1.4826 * mad)


def _clean_channel_dataframe(df):
    """Whole-row version of _clean_time_signal: numeric-coerce every column,
    drop rows with any non-finite value, sort by timestamp (column 0), and
    drop duplicate timestamps. Keeps all signal columns aligned to the same
    row set so the shared display/export time grid stays consistent.
    """
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[np.isfinite(df.to_numpy(dtype=float)).all(axis=1)]
    df = df.sort_values(0, kind="mergesort")
    df = df.drop_duplicates(subset=0, keep="first")
    df = df.reset_index(drop=True)
    df = _trim_leading_startup_placeholder(df)
    return df


def _trim_leading_startup_placeholder(df, roi_col=1, placeholder_value=1.0, tol=1e-3, max_trim=50):
    """Drop leading rows where the ROI column is stuck at the acquisition's
    null/placeholder value (exactly ~1.0), before the LED/sensor has produced
    a real reading.

    Only scans forward from the very start of the recording and stops at the
    first row that looks like real fluorescence, so genuine mid-session data
    is never touched. max_trim is a safety cap: if more than that many
    leading rows look like placeholders, something else is wrong and the
    rows are left in place rather than silently eating the whole session.
    """
    values = df.iloc[:, roi_col].to_numpy(dtype=float)
    n = len(values)
    cut = 0
    while cut < n and cut < max_trim and abs(values[cut] - placeholder_value) <= tol:
        cut += 1
    if cut == max_trim and cut < n and abs(values[cut] - placeholder_value) <= tol:
        _log.warning(
            f"Leading placeholder run exceeds {max_trim} samples; leaving rows in place "
            "(likely a real acquisition problem, not just startup lag)."
        )
        return df
    if cut > 0:
        _log.info(f"Trimmed {cut} leading startup-placeholder sample(s) (value~={placeholder_value}).")
        df = df.iloc[cut:]
    return df.reset_index(drop=True)


def _channel_is_placeholder_only(df, roi_col=1, placeholder_value=1.0, tol=1e-3,
                                 min_fraction=0.5):
    """True when most of a channel sits at the acquisition's null/placeholder
    value (~1.0), i.e. its excitation LED was off for the recording.

    Bonsai still writes the channel's CSV in that case, so the file exists and
    looks well-formed; it just holds the placeholder plus the odd saturated
    frame, with no fluorescence to fit a reference against.
    """
    values = df.iloc[:, roi_col].to_numpy(dtype=float)
    if values.size == 0:
        return False
    at_placeholder = np.abs(values - placeholder_value) <= tol
    return float(np.mean(at_placeholder)) >= min_fraction


def _align_iso_to_target(t_iso, iso, t_target, target):
    """Interpolate the 415nm reference onto the target (470/565) channel's own
    native timestamps, restricted to the true absolute-time overlap.

    The target's observed (t, y) pairs are kept exactly as measured -- only
    the 415 reference is interpolated. Extrapolating past the measured 415
    interval would fabricate a reference value that was never observed, so
    any target sample outside the overlap is dropped instead.
    """
    t_iso = np.asarray(t_iso, dtype=float)
    t_target = np.asarray(t_target, dtype=float)
    if len(t_iso) < 2 or len(t_target) < 2:
        raise ValueError("too few samples for timestamp alignment")
    overlap_start = max(float(t_iso[0]), float(t_target[0]))
    overlap_end = min(float(t_iso[-1]), float(t_target[-1]))
    if overlap_end <= overlap_start:
        raise ValueError("415 and target channel do not overlap")
    target_mask = (t_target >= overlap_start) & (t_target <= overlap_end)
    t = t_target[target_mask]          # keep observed target timestamps
    y = np.asarray(target, dtype=float)[target_mask]   # keep observed 470/565 values
    x = np.interp(t, t_iso, iso)       # interpolate only the 415 reference
    return t, x, y, target_mask


def _build_fit_mask(t, iso, exp, *,
                     iso_min=None, iso_max=None,
                     exp_min=None, exp_max=None,
                     max_gap_factor=5.0):
    """Rows to include in the IRLS fit: finite, within optional saturation
    bounds, and not spanning an abnormally long acquisition gap.

    iso/exp_min/max are None by default because ADC saturation limits are
    hardware-specific; pass them in from acquisition metadata when known.
    """
    t = np.asarray(t, dtype=float)
    iso = np.asarray(iso, dtype=float)
    exp = np.asarray(exp, dtype=float)
    valid = np.isfinite(t) & np.isfinite(iso) & np.isfinite(exp)
    if iso_min is not None:
        valid &= iso > iso_min
    if iso_max is not None:
        valid &= iso < iso_max
    if exp_min is not None:
        valid &= exp > exp_min
    if exp_max is not None:
        valid &= exp < exp_max

    dt = np.diff(t)
    positive_dt = dt[dt > 0]
    if positive_dt.size:
        median_dt = float(np.median(positive_dt))
        bad_gap = np.zeros(len(t), dtype=bool)
        gap_idx = np.flatnonzero(dt > max_gap_factor * median_dt)
        bad_gap[gap_idx] = True
        bad_gap[gap_idx + 1] = True
        valid &= ~bad_gap
    return valid


def _lowpass_filter(data, cutoff_hz, fs, order=3):
    """Zero-phase Butterworth low-pass filter."""
    from scipy import signal as _sp
    arr = np.asarray(data, dtype=float)
    nyq = fs / 2.0
    if cutoff_hz >= nyq:
        _log.warning(
            f"low-pass cutoff {cutoff_hz} Hz is at or above the Nyquist "
            f"frequency ({nyq} Hz at {fs} Hz sampling): the trace is passed "
            "through unfiltered"
        )
        return arr.copy()
    b, a = _sp.butter(order, cutoff_hz / nyq, btype='low')
    return _sp.filtfilt(b, a, arr)


def _dff_from_fit(exp_signal, fitted_iso, exp_unfiltered=None):
    """Calculate dF/F from a fitted baseline.

    The low-pass runs on the two raw channels before the fit, so nothing is
    filtered here: dff is (exp - fit)/fit on the same band-limited trace the
    regression saw. exp_unfiltered, when given, is that channel before the
    pre-fit low-pass; it produces the unfiltered dF/F the per-window QC uses
    (it is not written to the CSV), and it keeps
    raw = fitted * (1 + dFF_unfiltered/100) exact for the true raw trace.

    A non-positive fitted reference means the fit/alignment/coefficients are
    wrong, not just a numerically awkward denominator -- clamping it to a
    tiny epsilon (the old behavior) can flip the sign and blow up dF/F. Raise
    instead so the failure surfaces as a fit/QC problem.
    """
    exp_arr = np.asarray(exp_signal, dtype=float)
    fit_arr = np.asarray(fitted_iso, dtype=float)
    finite = np.isfinite(exp_arr) & np.isfinite(fit_arr)
    scale = max(float(np.nanmedian(np.abs(fit_arr[finite]))), 1.0) if finite.any() else 1.0
    eps = np.finfo(float).eps * scale * 100.0
    valid_denom = finite & (fit_arr > eps)
    if not np.all(valid_denom):
        bad = int(np.count_nonzero(~valid_denom))
        raise ValueError(f"fitted reference is non-positive/invalid at {bad} samples")
    dff = (exp_arr - fit_arr) / fit_arr * 100.0
    if exp_unfiltered is None:
        dff_unfiltered = dff.copy()
    else:
        raw_arr = np.asarray(exp_unfiltered, dtype=float)
        dff_unfiltered = (raw_arr - fit_arr) / fit_arr * 100.0
    return dff, dff_unfiltered


def _time_spline_basis(time_s, knot_s, min_segments=JOINT_FIT_MIN_SEGMENTS,
                       degree=3):
    """Clamped cubic B-spline basis on [0, T] with uniform knots.

    Returns (basis, n_segments). Every row sums to one, so the basis already
    carries the intercept.
    """
    from scipy.interpolate import BSpline

    duration = float(time_s[-1])
    n_segments = max(int(min_segments), int(round(duration / float(knot_s))), 1)
    inner = np.linspace(0.0, duration, n_segments + 1)
    knots = np.concatenate(
        [np.full(degree, 0.0), inner, np.full(degree, duration)]
    )
    basis = BSpline.design_matrix(np.clip(time_s, 0.0, duration), knots, degree)
    return basis.toarray(), n_segments


def _complementary_bands(values, fs, edges_hz, order=JOINT_FIT_BAND_ORDER):
    """Split a trace into zero-phase bands that add back up to it exactly."""
    from scipy import signal as _sp

    edges = sorted(float(f) for f in edges_hz if 0.0 < float(f) < 0.5 * fs)
    if not edges:
        return [values]
    lows = [
        _sp.sosfiltfilt(_sp.butter(order, f, btype='low', fs=fs, output='sos'), values)
        for f in edges
    ]
    bands = [lows[0]]
    for lower, upper in zip(lows[:-1], lows[1:]):
        bands.append(upper - lower)
    bands.append(values - lows[-1])
    return bands


def _tukey_irls_design(design, target, tuning_constant=IRLS_CONSTANT,
                       max_iter=JOINT_FIT_MAX_ITER, tol=JOINT_FIT_TOL):
    """Tukey-bisquare IRLS of target on the columns of design.

    The weight function, MAD scale and constant are those of _irls_fit, for a
    design with more than one regressor. The leverage correction is left out:
    with about ten columns and 10^4 or more samples every leverage is below
    1e-3. Iteration stops once no fitted value moves by more than tol robust
    SDs. Returns (beta, diagnostics).
    """
    tiny = 1e-15
    n_rows, n_cols = design.shape
    column_scale = np.sqrt(np.mean(design ** 2, axis=0))
    column_scale[~np.isfinite(column_scale) | (column_scale <= 0)] = 1.0
    scaled = design / column_scale

    def weighted_solve(weights):
        weighted = scaled * weights[:, None]
        normal = scaled.T @ weighted
        rhs = weighted.T @ target
        normal[np.diag_indices(n_cols)] += 1e-12 * max(np.trace(normal) / n_cols, tiny)
        return np.linalg.solve(normal, rhs)

    beta = weighted_solve(np.ones(n_rows))
    fit = scaled @ beta
    converged = False
    scale = np.nan
    weights = np.ones(n_rows)
    iteration = 0
    for iteration in range(1, int(max_iter) + 1):
        residual = target - fit
        center = np.median(residual)
        scale = float(np.median(np.abs(residual - center)) / 0.67448975)
        if not np.isfinite(scale) or scale <= tiny:
            scale = float(np.sqrt(np.mean(residual ** 2)))
        if not np.isfinite(scale) or scale <= tiny:
            converged = True
            break
        u = residual / (float(tuning_constant) * scale)
        weights = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if np.count_nonzero(weights) < max(20, n_cols + 1):
            # Same fallback as _irls_fit: a trace stuck at the camera floor
            # takes a handful of values, so its MAD understates the spread.
            scale = max(scale, float(np.sqrt(np.mean(residual ** 2))))
            u = residual / (float(tuning_constant) * scale)
            weights = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if np.count_nonzero(weights) < max(20, n_cols + 1):
            raise RuntimeError("too few nonzero-weight IRLS samples")
        beta = weighted_solve(weights)
        new_fit = scaled @ beta
        delta = float(np.max(np.abs(new_fit - fit)))
        fit = new_fit
        if delta <= float(tol) * scale:
            converged = True
            break
    if not np.all(np.isfinite(beta)):
        raise RuntimeError("non-finite IRLS coefficients")
    diagnostics = {
        "iterations": int(iteration),
        "converged": bool(converged),
        "robust_scale": float(scale),
        "zero_weight_fraction": float(np.mean(weights == 0)),
        "effective_n": float(np.sum(weights) ** 2 / max(np.sum(weights ** 2), tiny)),
    }
    return beta / column_scale, diagnostics


def _joint_reference(exp_proc, iso_proc, time_s, selected, knot_s, model,
                     tuning_constant):
    """One joint fit of the low-passed target; returns (fitted, f0, info).

    model 'log' fits log(target) and is the normal path; 'add' fits the same
    design in raw units. Raises ValueError or RuntimeError when the model
    cannot be fitted, so the caller can try the next one.
    """
    rel_time = time_s - time_s[0]
    duration = float(rel_time[-1])
    dt = np.diff(time_s)
    if duration <= 0 or not np.any(dt > 0):
        raise ValueError("timestamps do not increase")
    # Knots, the exponential and the band split follow the timestamps, so a
    # 10 Hz recording processed with fps=20 is fitted on its true time scale.
    fs = 1.0 / float(np.median(dt[dt > 0]))
    fit_n = int(selected.sum())
    if fit_n < JOINT_FIT_MIN_SAMPLES:
        raise ValueError(f"only {fit_n} usable samples")
    if model == "log":
        # 415 enters the reference at every sample, the target only where fitted.
        if np.min(iso_proc) <= 0 or np.min(exp_proc[selected]) <= 0:
            raise ValueError("non-positive low-passed values: log model impossible")
        y = np.zeros_like(exp_proc)
        y[selected] = np.log(exp_proc[selected])
        x = np.log(iso_proc)
    else:
        y = np.asarray(exp_proc, dtype=float)
        x = np.asarray(iso_proc, dtype=float)
    x = x - np.median(x[selected])
    if np.ptp(x[selected]) <= 1e-12 * max(1.0, float(np.max(np.abs(x[selected])))):
        raise ValueError("415 signal has no usable variation")

    spline, n_segments = _time_spline_basis(rel_time, knot_s)
    slow = np.column_stack(
        [spline]
        + [np.exp(-rel_time / float(tau))[:, None] for tau in JOINT_FIT_EXP_TAUS_S]
    )
    iso_terms = np.column_stack(_complementary_bands(x, fs, JOINT_FIT_ISO_BANDS_HZ))
    design = np.column_stack([slow, iso_terms])
    if fit_n < 10 * design.shape[1]:
        raise ValueError("too few samples for the design")

    beta, diagnostics = _tukey_irls_design(
        design[selected], y[selected], tuning_constant=tuning_constant,
    )
    n_slow = slow.shape[1]
    baseline = slow @ beta[:n_slow]
    gains = beta[n_slow:]
    motion = iso_terms @ gains
    if model == "log":
        fitted = np.exp(baseline + motion)
        f0 = np.exp(baseline)
    else:
        fitted = baseline + motion
        f0 = baseline
    if not np.all(np.isfinite(fitted)) or np.any(fitted <= 0):
        raise RuntimeError("fitted reference is non-finite or non-positive")

    info = dict(diagnostics)
    info.update({
        "model": model,
        "knot_s": float(knot_s),
        "n_segments": int(n_segments),
        "fit_n": fit_n,
    })
    if iso_terms.shape[1] == 3:
        names, motion_index = ["k_slow", "k_motion", "k_fast"], 1
    else:
        names, motion_index = [f"k_band{j}" for j in range(iso_terms.shape[1])], 0
    for name, gain in zip(names, gains):
        info[name] = float(gain)
    exp_median = float(np.median(exp_proc[selected]))
    iso_median = float(np.median(iso_proc[selected]))
    if model == "log":
        # F/F0 gain -> the raw-unit convention of the global fit's slope
        info["k_motion_raw"] = float(gains[motion_index] * exp_median / iso_median)
    else:
        info["k_motion_raw"] = float(gains[motion_index])
        info["k_motion"] = float(gains[motion_index] * iso_median / exp_median)
    info["f0_drop_frac"] = float(1.0 - f0[-1] / f0[0]) if f0[0] > 0 else float("nan")
    return fitted, f0, info


def _rolling_joint_reference(exp_proc, iso_proc, time_s, selected, knot_s,
                             tuning_constant, window_s, step_s=5.0):
    """Refit the full Joint model in complete, overlapping time windows.

    Only the two nearest accepted windows contribute at each interior sample.
    Their predictions (including the fast 415 component) are blended rather
    than downsampled. Edges retain the first/last complete window prediction.
    No global IRLS line is substituted inside the rolling calculation.
    """
    t = np.asarray(time_s, dtype=float)
    if t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("rolling Joint requires increasing finite timestamps")
    rel = t - t[0]
    duration = float(rel[-1])
    half = float(window_s) / 2.0

    def fit_window(a, b, require_convergence=True):
        failures = []
        for model in ("log", "add"):
            try:
                fitted, f0, info = _joint_reference(
                    exp_proc[a:b], iso_proc[a:b], t[a:b], selected[a:b],
                    knot_s, model, tuning_constant,
                )
                if require_convergence and not info["converged"]:
                    raise ValueError("Joint window did not converge")
                return fitted, f0, info
            except (ValueError, RuntimeError, np.linalg.LinAlgError,
                    FloatingPointError) as exc:
                failures.append(f"{model}: {exc}")
        raise ValueError("; ".join(failures))

    if duration <= window_s:
        fitted, f0, info = fit_window(0, len(t), require_convergence=False)
        info.update(window_s=float(window_s), rolling=False, window_count=1,
                    accepted_windows=1, rejected_window_fraction=0.0,
                    window_note="recording fits inside one Joint window")
        return fitted, f0, info

    centers = np.arange(half, duration - half + 1e-9, float(step_s))
    if centers[-1] < duration - half - 1e-8:
        centers = np.r_[centers, duration - half]
    windows, failures = [], []
    for center in centers:
        a = int(np.searchsorted(rel, center - half, side="left"))
        b = int(np.searchsorted(rel, center + half, side="right"))
        try:
            fitted, f0, info = fit_window(a, b)
            windows.append((float(center), a, b, fitted, f0, info))
        except ValueError as exc:
            failures.append(f"{center:.1f}s: {exc}")
    if len(windows) < 2:
        raise ValueError("fewer than two converged complete Joint windows")

    reference = np.zeros_like(exp_proc, dtype=float)
    baseline = np.zeros_like(exp_proc, dtype=float)
    total_weight = np.zeros_like(exp_proc, dtype=float)
    for i, (center, a, b, fitted, f0, _) in enumerate(windows):
        local_t = rel[a:b]
        left = windows[i - 1][0] if i else 0.0
        right = windows[i + 1][0] if i + 1 < len(windows) else duration
        rising = np.ones_like(local_t) if i == 0 else (local_t - left) / (center - left)
        falling = (np.ones_like(local_t) if i + 1 == len(windows)
                   else (right - local_t) / (right - center))
        weight = np.clip(np.where(local_t <= center, rising, falling), 0.0, 1.0)
        reference[a:b] += weight * fitted
        baseline[a:b] += weight * f0
        total_weight[a:b] += weight
    if np.any(total_weight < 1e-10):
        raise ValueError("failed Joint windows leave part of the recording uncovered")
    reference /= total_weight
    baseline /= total_weight
    if not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("rolling Joint produced an invalid reference")

    models = {w[-1]["model"] for w in windows}
    info = {"model": next(iter(models)) if len(models) == 1 else "mixed",
            "converged": True, "knot_s": float(knot_s),
            "window_s": float(window_s), "step_s": float(step_s),
            "rolling": True, "fit_n": int(selected.sum()),
            "window_count": len(centers), "accepted_windows": len(windows),
            "rejected_window_fraction": len(failures) / len(centers),
            "iterations": max(w[-1]["iterations"] for w in windows),
            "n_segments": max(w[-1]["n_segments"] for w in windows)}
    for key in ("robust_scale", "zero_weight_fraction", "effective_n",
                "k_slow", "k_motion", "k_fast", "k_motion_raw"):
        values = [w[-1][key] for w in windows if key in w[-1]]
        if values:
            info[key] = float(np.median(values))
    raw_gains = [w[-1]["k_motion_raw"] for w in windows]
    info.update(slope_min=float(min(raw_gains)), slope_max=float(max(raw_gains)),
                f0_drop_frac=float(1.0 - baseline[-1] / baseline[0]) if baseline[0] > 0 else float("nan"))
    if failures:
        _log.warning("Rejected %d/%d Joint windows; neighboring accepted predictions were blended",
                        len(failures), len(centers))
    return reference, baseline, info


def _event_free_mask(dff, fs, z=JOINT_EVENT_Z, min_s=JOINT_EVENT_MIN_S,
                     pad_s=JOINT_EVENT_PAD_S, max_s=None, keep_start_s=None):
    """Samples of a dF/F trace that lie outside candidate events (True = keep).

    A candidate is a stretch at least min_s long where the trace is more than
    z robust SDs (1.4826 x MAD) from its median, upward or downward, widened
    by pad_s on both sides so the flanks of the event are left out as well.
    Shorter excursions are noise and stay in, and so does a stretch longer
    than max_s (None: no limit). The first keep_start_s seconds (None: the
    module's JOINT_EVENT_KEEP_START_S, read at call time) are always kept.
    Durations are in seconds at the sampling rate fs.
    """
    if keep_start_s is None:
        keep_start_s = JOINT_EVENT_KEEP_START_S
    from scipy.ndimage import binary_dilation, binary_opening, label

    dff = np.asarray(dff, dtype=float)
    keep = np.ones(dff.size, dtype=bool)
    finite = np.isfinite(dff)
    if finite.sum() < 3:
        return keep
    center = float(np.median(dff[finite]))
    spread = _robust_sd(dff[finite])
    if not np.isfinite(spread) or spread <= 0:
        return keep
    away = np.zeros(dff.size, dtype=bool)
    away[finite] = np.abs(dff[finite] - center) > float(z) * spread
    run = max(1, int(round(float(min_s) * fs)))
    away = binary_opening(away, structure=np.ones(run, dtype=bool))
    if max_s is not None and away.any():
        stretches, _ = label(away)
        lengths = np.bincount(stretches)
        too_long = np.flatnonzero(lengths > float(max_s) * fs)
        away &= ~np.isin(stretches, too_long[too_long > 0])
    pad = int(round(float(pad_s) * fs))
    if pad > 0:
        away = binary_dilation(away, structure=np.ones(2 * pad + 1, dtype=bool))
    away[:max(0, int(round(float(keep_start_s) * fs)))] = False
    return ~away


def joint_dff(exp_signal, iso_signal, time_s,
              tuning_constant=IRLS_CONSTANT,
              fps=FPS, lowpass_hz=LOWPASS_HZ,
              fit_mask=None, knot_s=JOINT_KNOT_S,
              window_s=JOINT_WINDOW_S,
              exclude_events=JOINT_EXCLUDE_EVENTS):
    """dF/F against a joint robust fit of the target's own slow drift and the
    415 nm reference. Used for both 470 and 565 nm, so the two channels are
    corrected the same way.

    The global fit (irls_dff) explains the target with one line a + b*415.
    When the target bleaches at a different rate from 415 -- 565 nm can lose
    40% over a session while 415 loses 14% -- that slope is set by the
    bleaching ratio rather than by motion, which leaves a U-shaped slow error,
    turns shared motion spikes into dips and imports any 415-only drift
    several times over. Here one Tukey IRLS (the global fit's weights and
    constant) fits

        log target = S(t) + k_slow*X0 + k_motion*X1 + k_fast*X2

    By default the same Joint model is refitted in window_s-second windows,
    moving every 5 seconds and blending neighboring predictions. Set
    window_s=0 to fit the whole session. A recording shorter than the requested
    window uses one Joint fit. The whole-session measurements below refer to
    window_s=0; shortening the window can absorb target-only responses.

    S(t) is the target's own slow baseline: a cubic B-spline in time with a
    knot every knot_s seconds plus exp(-t/60 s) for the fast early bleaching.
    X0..X2 are log 415 split at 0.05 and 1 Hz into bands that add back up to
    log 415, so 415 enters whole with one gain per band. Because S takes the
    bleaching, the gains are set by co-fluctuation. The spline is stiff
    enough that a target-only event of a few minutes, or one large next to
    the robust scale, stays in the dF/F instead of being absorbed into the
    baseline. fitted = exp(S + sum k*X) is positive by construction.

    Measured on 565 nm over 36 sessions (18 held out from the tuning),
    against the global fit: slow error 1.5 vs 2.9 %dF/F, edge error 0.17 vs
    1.96 %dF/F, motion coupling 0.29 vs 1.22, and 3-minute 565-only events
    kept at 99.8% (the 200 s detrend_before_fit option keeps 36%). On 470 nm
    (8 sessions) it was better than the global fit on all 8 for slow error
    (1.1 vs 2.4), edge error (0.25 vs 1.74) and coupling (0.21 vs 0.41).
    Limits: small (1-3%) slow events are partly absorbed -- 70% of a 3-minute
    one kept in mid-session against 91% for the global fit -- and slow
    changes in the first and last ~5 minutes, or in sessions under ~12
    minutes, are mostly absorbed. Fast event-locked responses are not
    affected.

    exclude_events=True leaves candidate events out of the fit: a first fit
    over the whole session (it absorbs the least of a slow event) marks the
    stretches where the dF/F leaves its own noise band (_event_free_mask), the
    model is fitted again with window_s on the other samples, and the marks
    are re-read from that refit and the model fitted once more. The reference
    is still predicted across the events from 415 and the slow baseline, so a
    large peak no longer pulls the fit up and the trace beside it is not
    pushed below zero. Only what stands out of the noise is protected: a small
    slow event is still absorbed by a short window. The first
    JOINT_EVENT_KEEP_START_S seconds are never left out (not in the GUI): an
    event there is treated like one with exclude_events=False. The refit is skipped, with
    the reason in metrics['event_note'], when the marks would leave less than
    JOINT_EVENT_MIN_KEEP of the samples or the refit fails;
    metrics['event_excluded_frac'] is the share of samples left out.

    The additive model (same design, raw units) is tried when the log model
    cannot run. ValueError is raised when neither can, and the caller falls
    back to irls_dff. Returns the same tuple as irls_dff.
    """
    exp_raw = np.asarray(exp_signal, dtype=float)
    iso_raw = np.asarray(iso_signal, dtype=float)
    t = np.asarray(time_s, dtype=float)
    if not exp_raw.shape == iso_raw.shape == t.shape:
        raise ValueError("target, 415 and timestamps must have the same shape")
    exp_proc = _lowpass_filter(exp_raw, lowpass_hz, fps)
    iso_proc = _lowpass_filter(iso_raw, lowpass_hz, fps)
    selected = np.isfinite(exp_proc) & np.isfinite(iso_proc)
    if fit_mask is not None:
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.shape != t.shape:
            raise ValueError("fit_mask shape does not match signals")
        selected &= fit_mask

    if not np.isfinite(window_s) or window_s < 0:
        raise ValueError("Joint window must be finite and nonnegative (0 = whole session)")

    def fit(rows, window):
        """One joint reference fitted on `rows`: (fitted, f0, info, failures)."""
        failures = []
        if window > 0:
            fitted, f0, info = _rolling_joint_reference(
                exp_proc, iso_proc, t, rows, knot_s, tuning_constant, window,
            )
            return fitted, f0, info, failures
        for model in ("log", "add"):
            try:
                fitted, f0, info = _joint_reference(
                    exp_proc, iso_proc, t, rows, knot_s, model, tuning_constant,
                )
                return fitted, f0, info, failures
            except (ValueError, RuntimeError, np.linalg.LinAlgError,
                    FloatingPointError) as e:
                failures.append(f"{model} model: {e}")
        raise ValueError("joint fit failed: " + "; ".join(failures))

    def fit_without_events():
        """(result or None, share of samples left out, note) -- see docstring."""
        steps = np.diff(t)
        fs = (1.0 / float(np.median(steps[steps > 0]))
              if np.any(steps > 0) else float(fps))
        try:
            first = fit(selected, 0.0)
        except ValueError as exc:
            return None, 0.0, f"not applied: the whole-session fit failed ({exc})"
        current, best, share, note = first, None, 0.0, None
        n_selected = max(int(selected.sum()), 1)
        longest = JOINT_EVENT_MAX_SHARE * (window_s if window_s > 0 else knot_s)
        for _ in range(JOINT_EVENT_PASSES):
            dff_now = (exp_proc - current[0]) / current[0] * 100.0
            rows = selected & _event_free_mask(dff_now, fs, max_s=longest)
            kept = float(rows.sum()) / n_selected
            if kept < JOINT_EVENT_MIN_KEEP:
                note = f"stopped: the candidates would leave {kept:.0%} of the samples"
                break
            try:
                refit = fit(rows, window_s)
            except ValueError as exc:
                note = f"stopped: the fit without the candidates failed ({exc})"
                break
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                change = float(np.nanmax(np.abs(np.log(refit[0] / first[0]))))
            if not np.isfinite(change) or change > np.log(JOINT_EVENT_MAX_REF_CHANGE):
                note = (f"stopped: the fit without the candidates moved the reference "
                        f"{np.exp(min(change, 700.0)):.3g}-fold (unstable)")
                break
            current = refit
            best, share = current, 1.0 - kept
        if best is None and window_s == 0:
            # nothing was left out: the first fit is the plain one
            return first, 0.0, note
        return best, share, note

    result, excluded_frac, event_note = None, 0.0, None
    if exclude_events:
        result, excluded_frac, event_note = fit_without_events()
    if result is None:
        result = fit(selected, window_s)
    fitted, f0, info, failures = result
    if exclude_events:
        _log.info(
            f"Joint fit: {excluded_frac:.1%} of the samples left out as candidate events"
            + (f" ({event_note})" if event_note else "")
        )
    if failures:
        _log.warning(f"Joint fit fell back to the additive model ({failures[0]})")
    if not info["converged"]:
        _log.warning("Joint IRLS reached max_iter without convergence")
    qc_flags = []
    if float(np.median(iso_proc[selected])) - 1.0 < JOINT_FIT_FLOOR_MARGIN:
        qc_flags.append("415 nm is at the 1.0 camera floor")
    if info["model"] == "log":
        gains = [info[k] for k in ("k_slow", "k_motion", "k_fast") if k in info]
        if any(abs(g) > JOINT_FIT_MAX_ABS_GAIN for g in gains):
            qc_flags.append(f"a 415 gain exceeds {JOINT_FIT_MAX_ABS_GAIN:g}")
        if info.get("k_motion", 0.0) < 0:
            qc_flags.append("the motion gain is negative")
    if qc_flags:
        _log.warning(
            "Joint fit QC: " + "; ".join(qc_flags)
            + " -- the 415 nm correction is unreliable for this channel"
        )

    dff, dff_unfiltered = _dff_from_fit(exp_proc, fitted, exp_raw)
    fit_y = exp_proc[selected]
    ss_res = float(np.sum((fit_y - fitted[selected]) ** 2))
    ss_tot = float(np.sum((fit_y - np.mean(fit_y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    motion_gain = info["k_motion_raw"]
    metrics = dict(info)
    metrics.update({
        'mode': 'joint',
        # The raw-unit motion gain, comparable with the global fit's slope.
        # There is no single intercept: the spline carries it.
        'slope': motion_gain,
        'intercept': float('nan'),
        'r2': r2,
        'tuning_constant': tuning_constant,
        'lowpass_hz': lowpass_hz,
        'lowpass_stage': 'pre_fit',
        'nullz': False,
        'fit_mode': f"joint_rolling_{info['model']}" if info.get('rolling') else f"joint_{info['model']}",
        'rolling_window_s': float(window_s) if info.get('rolling') else None,
        'rolling_step_s': 5.0 if info.get('rolling') else None,
        'slope_min': info.get('slope_min', motion_gain),
        'slope_max': info.get('slope_max', motion_gain),
        'intercept_min': float('nan'),
        'intercept_max': float('nan'),
        'fitted_min': float(np.nanmin(fitted)),
        'fitted_max': float(np.nanmax(fitted)),
        'nonpositive_fitted_n': int(np.sum(fitted <= 0)),
        'detrend_before_fit': False,
        'f0_window_s': None,
        'r2_band': 'raw',
        # The motion gain in F/F0 units, the same quantity as irls_dff's
        # normalized_slope: 1.0 means a purely multiplicative artifact.
        'normalized_slope': info.get('k_motion'),
        'joint_model_failures': "; ".join(failures) or None,
        'qc_flags': "; ".join(qc_flags) or None,
        'event_exclusion': bool(exclude_events),
        'event_excluded_frac': float(excluded_frac),
        'event_note': event_note,
    })
    return dff, dff_unfiltered, fitted, exp_proc, exp_raw, iso_proc, metrics
