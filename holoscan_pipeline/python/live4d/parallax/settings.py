"""Parallax YAML settings; validation requires no GPU or PyTorch installation."""
import math

DEFAULTS = dict(
    enabled=False, energy=None, semiangle=None, angular_sampling=None, scan_sampling=None,
    defocus=None, rotation=None, rotation_prior=None, center=None, c12=None, phi12=None,
    c21=None, phi21=None, c23=None, phi23=None, c30=None, upsampling=1,
    flip_cols=False, detector_layout=None, subtract_frame_mean=False,
    phase_flip=True, dc_correct=True, normalize=False, coverage=False,
    lowpass=None, highpass=None, butterworth_order=12, suppress_nyquist="auto", band_limit=False,
    accumulate="scan", pass_average=1.0, save_passes=False, save_passes_dtype="float32",
    out_dir="out", live_endpoint="", live_every=0.2, live_every_rows=0,
    viewer_port=0, viewer_host="127.0.0.1",
    compute_direct_ptycho=False, precompute_direct_ptycho_weights=False, direct_ptycho_share=0.4,
    sync=None, render_bin=1, phase_flip_polarity="phase", phase_flip_keep_amplitude=None,
    higher_orders=False, autotune="off",
    autotune_params=("c10", "c12", "rotation", "c21", "c23", "c30"), autotune_share=0.25,
    autotune_every=2.0, autotune_rows=0, corrector_reports=False, corrector_response="")

#: the higher-order aberrations, which direct ptychography corrects and parallax does not: Å, and
#: degrees for the angles
HIGHER_ORDERS = ("c21", "phi21", "c23", "phi23", "c30")
#: what autotune's follow mode may apply; c21, c23 and c30 (each with its angle) come from the
#: transfer fit, which runs with `higher_orders`
AUTOTUNE_PARAMS = ("c10", "c12", "rotation", "c21", "c23", "c30")

#: settings renamed since a release: the old names still load (their flags too), with a message
RENAMED = dict(compute_obf="compute_direct_ptycho", obf_share="direct_ptycho_share",
               precompute_obf_weights="precompute_direct_ptycho_weights")


def _deprecated(old, new):
    print(f"[parallax] {old} is deprecated: use {new}", flush=True)


def rename_settings(settings):
    """`settings` with the deprecated names (`RENAMED`) replaced; giving both names is an error."""
    settings = dict(settings)
    for old, new in RENAMED.items():
        if old in settings:
            if new in settings:
                raise ValueError(f"parallax.{old} is the old name of parallax.{new}: give one")
            _deprecated(f"parallax.{old}", f"parallax.{new}")
            settings[new] = settings.pop(old)
    return settings


def rename_flags(argv):
    """`argv` with the flags of the deprecated names (`--compute-obf`, `--obf-share=…`) replaced."""
    flags = {"--" + old.replace("_", "-"): "--" + new.replace("_", "-")
             for old, new in RENAMED.items()}
    out = []
    for arg in argv:
        name, eq, value = arg.partition("=")
        if name in flags:
            _deprecated(name, flags[name])
            arg = flags[name] + eq + value
        out.append(arg)
    return out


def validate(settings):
    settings = rename_settings(settings) if isinstance(settings, dict) else settings
    if not isinstance(settings, dict) or set(settings) - DEFAULTS.keys():
        raise ValueError("Invalid parallax settings")
    values = DEFAULTS | settings
    for key in ("enabled", "flip_cols", "subtract_frame_mean", "phase_flip", "dc_correct",
                "normalize", "coverage", "band_limit", "save_passes", "compute_direct_ptycho",
                "precompute_direct_ptycho_weights", "higher_orders", "corrector_reports"):
        if type(values[key]) is not bool:
            raise ValueError(f"parallax.{key} must be true or false")
    required = ("energy", "semiangle", "angular_sampling", "scan_sampling", "defocus", "rotation")
    if values["enabled"]:
        missing = [key for key in required if values[key] is None]
        if missing:
            raise ValueError("parallax requires acquisition settings: " + ", ".join(missing))
    for key in (*required, "rotation_prior", "c12", "phi12", *HIGHER_ORDERS, "lowpass", "highpass",
                "pass_average", "live_every"):
        value = values[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"parallax.{key} must be finite")
    for key in ("energy", "semiangle", "angular_sampling", "scan_sampling", "lowpass", "highpass"):
        if values[key] is not None and values[key] <= 0:
            raise ValueError(f"parallax.{key} must be positive")
    for key in ("upsampling", "sync"):
        value = values[key]
        if value is None and key == "sync":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 64:
            raise ValueError(f"parallax.{key} must be a number between 1 and 64")
    if values["sync"] is not None and values["enabled"] and not values["defocus"]:
        raise ValueError("parallax.sync keeps the sign of parallax.defocus: give a nonzero defocus")
    if values["phase_flip_polarity"] not in ("phase", "bright_field"):
        raise ValueError("parallax.phase_flip_polarity must be phase or bright_field")
    keep = values["phase_flip_keep_amplitude"]
    if keep is not None and keep != "auto" and (
            type(keep) not in (int, float) or not math.isfinite(keep) or keep <= 0):
        raise ValueError("parallax.phase_flip_keep_amplitude must be auto or a positive q (1/Å)")
    for key, low, high in (("render_bin", 1, 64), ("butterworth_order", 1, 128),
                            ("live_every_rows", 0, 2147483647), ("viewer_port", 0, 65535)):
        if type(values[key]) is not int or not low <= values[key] <= high:
            raise ValueError(f"Invalid parallax.{key}")
    if values["live_every"] is None or values["pass_average"] is None:
        raise ValueError("Parallax live_every and pass_average must be numbers")
    if values["live_every"] < 0 or not 0 < values["pass_average"] <= 1:
        raise ValueError("Invalid parallax snapshot interval or pass_average")
    if values["accumulate"] not in ("scan", "latest", "all", "reset", "swap"):
        raise ValueError("Invalid parallax.accumulate")
    if values["pass_average"] != 1 and values["accumulate"] != "swap":
        raise ValueError("parallax.pass_average requires accumulate: swap")
    if values["save_passes"] and values["accumulate"] == "scan":
        raise ValueError("parallax.save_passes requires repeated accumulation")
    share = values["direct_ptycho_share"]
    if type(share) not in (int, float) or not 0 < share <= 1:
        raise ValueError("parallax.direct_ptycho_share must be in (0, 1]")
    if values["accumulate"] != "latest" and (
            values["compute_direct_ptycho"] or values["precompute_direct_ptycho_weights"]):
        raise ValueError("parallax direct ptychography requires accumulate: latest")
    if values["autotune"] not in ("off", "measure", "follow"):
        raise ValueError("parallax.autotune must be off, measure or follow")
    params = values["autotune_params"]
    if (not isinstance(params, (list, tuple)) or not params
            or set(params) - set(AUTOTUNE_PARAMS) or len(set(params)) != len(params)):
        raise ValueError("parallax.autotune_params: some of " + ", ".join(AUTOTUNE_PARAMS))
    share = values["autotune_share"]
    if type(share) not in (int, float) or not 0 < share <= 1:
        raise ValueError("parallax.autotune_share must be in (0, 1]")
    every = values["autotune_every"]
    if type(every) not in (int, float) or not math.isfinite(every) or every < 0:
        raise ValueError("parallax.autotune_every must be a nonnegative number of seconds")
    if type(values["autotune_rows"]) is not int or values["autotune_rows"] < 0:
        raise ValueError("parallax.autotune_rows must be a nonnegative integer")
    if values["autotune"] != "off" and values["accumulate"] != "latest":
        raise ValueError("parallax autotune requires accumulate: latest")
    if values["corrector_reports"] and values["accumulate"] != "latest":
        raise ValueError("parallax.corrector_reports requires accumulate: latest")
    if not isinstance(values["corrector_response"], str):
        raise ValueError("parallax.corrector_response must be a path (or empty)")
    if values["corrector_response"] and not values["corrector_reports"]:
        raise ValueError("parallax.corrector_response is used by corrector_reports: set it too")
    if values["save_passes_dtype"] not in ("float32", "float16"):
        raise ValueError("Invalid parallax.save_passes_dtype")
    if values["suppress_nyquist"] not in ("auto", "on", "off"):
        raise ValueError("Invalid parallax.suppress_nyquist")
    layouts = ("rows,cols", "rows,-cols", "-rows,cols", "-rows,-cols",
               "cols,rows", "cols,-rows", "-cols,rows", "-cols,-rows")
    if values["detector_layout"] is not None and values["detector_layout"] not in layouts:
        raise ValueError("Invalid parallax.detector_layout")
    if values["detector_layout"] is not None and values["flip_cols"]:
        raise ValueError("parallax.detector_layout already sets the column flip")
    center = values["center"]
    if center is not None and (not isinstance(center, (list, tuple)) or len(center) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in center)):
        raise ValueError("parallax.center must contain two finite pixel coordinates")
    for key in ("out_dir", "live_endpoint", "viewer_host"):
        if not isinstance(values[key], str) or (key != "live_endpoint" and not values[key]):
            raise ValueError(f"Invalid parallax.{key}")
    return values
