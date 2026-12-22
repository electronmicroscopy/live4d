# Validation records

## Corrector reports: measure and recommend, 2026-12-22

`corrector_reports` fits each complete scan's whole field at its end and writes the aberrations
in a corrector's notation, with a recommendation. `tools/corrector` measures the corrector's
response and recommends. Nothing is sent to a corrector: that needs the instrument and its
interface, and is not part of this change.

### Correctness

- **jupiter** (the image, CUDA, A40s): every test in `tests/` and `tests/parallax/`, in parallel
  groups: 548 passed, 47 skipped, 0 failed. That is the 529 before, plus 14 in
  `test_corrector.py` and 5 settings cases.
- **Mac (CPU):** `test_corrector.py` (14), settings (80), autotune (17), live control and the CLI
  reference.

`tests/parallax/test_corrector.py` checks:
- **The notation:** B2 = C21/3, A1 = C12 and A2 = C23 in nm, C3 = C30 in µm, with the sliders'
  angles. The phase at the edge is the transfer fit's own.
- **The response:** a simulated corrector the fit does not see has A1's axes turned 34° and
  scaled 0.92, B2's −50° and 1.1, A2's 120° and 0.8. B2's knobs also move A1 (0.25 nm per nm)
  and C1. From two baselines and each knob stepped both ways twice, every entry is within 4.5
  of its errors, with pulls of unit spread. Each knob's aberration, axis and cross-talk are
  found, by name or, for knobs named k0…k6, from the response. Knobs that cannot be told apart
  are refused.
- **The loop:** from A1 6 nm, B2 30 nm and A2 60 nm, it comes within tolerance in at most 10
  scans. That holds with the response measured with noise, 30% off in scale, and on a corrector
  that is not linear. No knob steps past its limit, the C1 knob is never used, and C3 stays put.
- **The gates:** nothing from an invalid fit, within tolerance, or within 2σ. A knob whose effect
  is lost in its errors is not used. Without a response, the aberration changes come within
  their own limits.
- **The runtime:** service mode, autotune off, two scans of a simulated film with C21, C23 and
  C30:
  - Live, the first report waits for the steps between scans, and the last (`max_scans`) is
    fitted at its end.
  - Both reports agree with the simulation within 0.4 rad at the edge, and give knob changes
    from a response file.
  - Autotune's own fit is untouched.
- **The deferred read:** a report reads the store before it returns. The next scan (zeros)
  overwriting it changes nothing. At most two wait: the next is reported as not fitted at once,
  and closing reports the waiting ones.
- **An incomplete scan** is reported, not fitted.
- **The tool:** steps, response, recommend and show, from a STEPS file and a JSONL log.

### A closed loop on simulated scans

`corrector_loop.py` (in `~/live4d-validation/hoa`) puts the tests' hidden corrector in front of
simulated scans:
- **The scans:** `simulate_4dstem` at 200 kV and 30 mrad, a film with particles, 128² positions
  at 1 Å, C10 −400 Å.
- **The fit:** the tracker's report fit (`AutotuneTracker.report`, as service mode runs it) on an
  A40.
- **The start:** A1 3 nm, B2 30 nm and A2 40 nm, which is 3.35, 2.02 and 0.90 rad at the edge,
  with C3 5 µm held.

| Step | Result |
| --- | --- |
| 16 scans: a baseline, each knob stepped both ways by about 1.5 rad, a second baseline | all valid; each fit within 0.15 rad of the truth at the edge, in 0.6–0.8 s of work |
| The response | pulls of at most 1.2 (rms 0.45: the stated errors are conservative); each knob's scale within 3% and its axis within 2° |
| The loop, gain 0.5, B2 steps of at most 15 nm | A1, B2, A2 in rad: 3.35, 2.02, 0.90 → 1.63, 0.93, 0.46 → 0.83, 0.48, 0.25 → 0.40, 0.19, 0.11 → 0.19, 0.19, 0.11, then "within tolerance" |

C1 moved with B2's knobs, by their cross-talk. It is free by default.

### Stress at 120,000 fps

96×96 at 2×2, over one paced ZMQ connection, a one-pass warm-up first. `stress_rep.yaml` is
the Phase 2 stress settings with `higher_orders`, plus `corrector_reports` and a simulated
corrector's response (`corrector_response_sim.json`).

| Run | Frames processed | Missing | Delivered | Reports | Host RSS | GPU memory |
| --- | ---: | ---: | ---: | --- | --- | --- |
| r02 ×55, one series | 3,604,480 | 0, 0 gaps | 120,008.0 fps | 2, valid: the warm-up's fitted during the main series (2.48 s of work, 5.3 s after its end); the main series' at close (0.37 s) | 2,056.6 → 2,056.7 MiB | 5,007–5,011 MiB |
| −30 nm recording, 55 series of 65,536 | 3,604,480 + warm-up | 0, 0 gaps | 97.8 kHz median per series | 56, all fitted and valid: 0.36 s of work (median; 2.45 s the first), 0.5–5.2 s after each end | 2,057.1 MiB flat | 5,453 MiB flat |
| the same 55 series, no reports | 3,604,480 + warm-up | 0, 0 gaps | 95.4 kHz median per series | — | 2,051.3 MiB flat | 5,013 MiB flat |

All receivers exited with 0.
- **The single series:** autotune made 22 fits and applied 3, direct ptychography was live at
  100%, as in Phase 2. The reports' C21 (343, −438) Å, C23 (−271, 134) Å and C30 8.79 µm are
  autotune's.
- **The short series:** within each 0.55 s series the sender reached about 102 kHz and the
  receiver about 97 kHz, with or without reports (101 and 95 kHz without). So the shortfall is
  not the reports'. It is the cost of starting and ending a series every 1.55 s, and it was not
  investigated further here.
- **Costs of the reports:**
  - 440 MiB of GPU memory: at most two scans' group images, and a second transfer fit's
    workspace.
  - Autotune's own fits: reports run first, so between back-to-back scans it made 15 fits
    instead of 68. It applied 3 in both runs.

Not measured: daqsim, unbinned (192²) throughput, RDMA (jupiter has no verbs device), a real
corrector.

### Reproducing

On jupiter, in `~/live4d-validation/hoa`:
- `suite.sh hoa` and `cal_split.sh hoa 8` run the tests.
- `p3_runs.sh` runs the loop and both stress runs with reports.
- The baseline without reports is `run_paced_build.sh hoa stress_norep_b stress_hoa2.yaml`
  with the −30 nm recording, 55 repeats.

## Higher-order aberrations: live tuning through direct ptychography, 2026-12-22

C21, C23 and C30 as settings (`c21`, `phi21`, `c23`, `phi23`, `c30`) that only direct
ptychography uses:
- `calibrate` writes them from a valid transfer fit, and `simulate_4dstem` prints them as flags.
- The viewer has sliders for them with `accumulate: latest`, shown with `higher_orders` or a
  value set.
- Autotune runs the transfer fit live with `higher_orders` ([the options](#the-options-quadratic-by-default)).
  The runs after that section came before it, and asked for the transfer fit by putting `c21`,
  `c23` and `c30` in `autotune_params`.

Parallax stays quadratic: `defocus` is still the shifts' best quadratic fit. Direct ptychography's
probe takes C10 − b·C30 from it, with b ≈ ⅔α² from the bright-field groups.

### The options: quadratic by default

After review, the higher orders became one setting, `higher_orders` (`--higher-orders`, the
viewer's "higher orders" switch), off by default:
- **Off:** the viewer shows the quadratic sliders, unless one of the higher orders is set, and
  autotune fits the shifts alone.
- **On:** the viewer shows the five higher-order sliders, and autotune adds the transfer fit.
  The switch works at run time: the tracker builds the transfer fit's plan when it is switched
  on and drops the fit under way.
- **`autotune_params`** now says only what follow applies, of what is fitted. Its default is all
  six terms.
- **`calibrate --quadratic`** skips the transfer fit. A valid transfer fit writes
  `higher_orders: true` with its values.
- **The viewer's sliders move when autotune applies a fit.** Before, they kept the old values until
  the page was reloaded. The sidebar is 400 px wide, with one row per parameter.

**Correctness.**
- **jupiter** (the image, CUDA, A40s): every test in `tests/` and `tests/parallax/`, in parallel
  groups: 529 passed, 47 skipped, 0 failed.
- **Mac (CPU):** settings, viewer and live control (104 passed), the new autotune and
  `--quadratic` tests and the calibrate tool's tests at both sizes.

The new checks:
- **Settings:** the defaults, and a `higher_orders` that is not true or false is refused.
- **Live control:** the sliders are listed hidden until the switch or a value shows them, and a
  reset restores the values and the switch. The switch needs `accumulate: latest`, and the flags
  carry it.
- **Autotune:** by default a fit of the whole field runs no transfer fit, whatever
  `autotune_params` lists. Switching the higher orders on drops the fit under way and starts the
  next one at once; switching them off clears the transfer fit's results.
- **`calibrate --quadratic`:** the same geometry as without it, with no transfer fit (under
  10 ms), no C21, C23 or C30 in the settings, and a report, header and flags that say so.

**The viewer** (a smoke test), on the defocused simulated film: an offline replay on an A40 with
the default settings and autotune following, one page in headless Chrome, never reloaded.
1. With the default settings, the page showed four sliders, and follow had applied the shifts'
   C10, C12 and the rotation.
2. "higher orders" on: the five sliders appeared, the quadratic rows kept their fits.
3. 2.7–3.5 s later (three runs), follow had applied C21 (755, −631) Å, C23 (−515, 298) Å and
   C30 5.20 µm, and the sliders had moved to them.
4. "higher orders" off: the sliders stayed, as the values are set, and their fits cleared.

**Stress at 120,000 fps**, as below: 96×96 at 2×2, the r02 recording looped 55 times as one series
after a one-pass warm-up, paced over one ZMQ connection, autotune following from the detuned YAML.

| Settings | Frames processed | Missing | Delivered | Autotune | Direct ptychography | Host RSS | GPU memory |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| default (quadratic) | 3,604,480 | 0, 0 gaps | 120,008.5 fps | 47 fits, 2 applied | live, 100%; 0.5–0.98 | 1,868.4 → 1,868.6 MiB | 4,523–4,527 MiB |
| `higher_orders: true` | 3,604,480 | 0, 0 gaps | 120,014.5 fps | 19 fits, 3 applied: C21 (345, −439) Å, C23 (−273, 136) Å, C30 8.82 µm | live, 100%; 0.25–0.5 | 2,049.3 → 2,049.9 MiB | 5,007–5,011 MiB |

Both receivers exited with 0. The default run matches the quadratic run below (46 fits, 2
applied): with all six terms in `autotune_params` it runs no transfer fit. The higher orders
applied the values of the runs below. Not measured: daqsim, unbinned (192²) throughput, RDMA
(jupiter has no verbs device), and a browser attached during the stress runs.

Reproducing, on jupiter in `~/live4d-validation/hoa`: `stress_options.sh` runs both, with
`stress_quad.yaml` and `stress_hoa2.yaml`. `shots/sequence.mjs` with `shots/steps_options.json`
drives the page.

### Correctness

- **Mac (CPU):** `tests/parallax` and `tests/test_pipeline_settings.py` in six parts: 465 passed,
  8 skipped, 2 failed, of 475.
  - `test_resource_sampler_handles_unsupported_gpu` needs `/proc`, which macOS lacks.
  - `test_runner_viewer_tunes_a_replay_and_saves_it` hung once: its replay did not exit within
    60 s of Ctrl-C, under the six-way load. Its checks had passed, and it passes alone (1.4 s).
    The same sequence then ran 480 times, 12 at a time, without a hang. The code on the hung path
    (`offline.py`, `ParallaxRuntime.close`) is unchanged here, and the cause is not known.
- **jupiter (the image, CUDA, an A40):** every test in `tests/` and `tests/parallax/`, in
  parallel groups: 524 passed, 47 skipped, 0 failed.

The new checks:
- **Settings and flags:** defaults, bad values (NaN, infinite, a string, an unknown parameter),
  degrees to radians, and the CLI reference.
- **Parallax untouched:** changing only the higher orders through the viewer leaves the image
  and the shifts bit-identical and re-renders nothing. The coefficients, `tuned_flags` and the
  snapshot's metadata carry the new values, and a C10 change still re-renders.
- **The probe:** C10 − b·C30 with 0.3α² < b < ⅔α². A change of any one term makes a new setup,
  so the weights are rebuilt.
- **Direct ptychography undoes them**, on a film simulated with C21, C23 and C30, in focus with a
  0.5 Å step and at −2,000 Å with a 2 Å step:
  - with the full χ, the image correlates with the film's phase over 0.6, within 0.02 of the
    correlation on frames simulated without them;
  - that is at least 0.1 more than with C10 and C12 alone.
- **Live retunes:** the tracker follows the higher orders alone and gets the expected image.
  Offline replay with the five flags saves the expected image.
- **Autotune follow** on simulated scans, at −600 Å with a 1.5 Å step and in focus at 0.5 Å:
  - it applies C21, C23 and C30 within 0.4 rad at the aperture's edge, and C10 within a quarter
    of a depth of field of the quadratic value;
  - in focus, where the shifts are not valid, C10, C12 and the rotation come from the transfer fit.
- **Partial regions:** a fit of the rows held so far runs no transfer fit.
- **The sink:** a step past its budget is paid back from the next ones, up to 0.1 s.
- **`calibrate`** writes C21, C23 and C30 only from a valid fit. `simulate_4dstem`'s flags carry
  them, on two detector layouts.

### A scheduling finding, fixed

The first replay through daqsim, of r02 eight times at 40 kHz with the higher orders on, dropped
8,391 of 524,288 frames in 5 gaps. The quadratic run dropped none.

Timing every follower step (`time_steps.py`) found two causes:
- **Queued GPU work:** the transfer fit's spectrum chunks did not synchronise, so one step could
  queue all of them: 420–770 ms of GPU work charged to a single step.
- **Free overruns:** the sink reset a follower's credit to zero after each step. A step that
  overran was never charged, so autotune took several times its share.

The fixes:
- autotune synchronises after each chunk and solve;
- the sink carries an overrun forward as debt, capped at 0.1 s;
- the transfer fit runs only on whole regions. A first fit on the rows held so far had applied
  C21 ≈ 1,340 Å against 557 Å from the whole field.

Timed again after the fixes, over r02 sixteen times at 40 kHz (2,048 batches), only the first
fit's first units ran long:
- the first shift iteration, 0.94 s, as without the higher orders (0.97 s);
- the transfer fit's first spectrum chunk (0.38 s) and first solve (0.60 s), which compile their
  GPU kernels. The image cannot write torch's kernel cache, so each process compiles them again.

Every later autotune unit took under 85 ms; three took over 50 ms. Batches over 50 ms: 20, of
which 11 were direct ptychography filling its image, which takes up to 0.5 s a unit, as before.

### Through daqsim

Live4D in service mode with `upsampling: 2`, `accumulate: latest`, direct ptychography computed
with its weights precomputed, and autotune following every second. No viewer.

The YAML was detuned as on 2026-11-28: C10 −200 Å, rotation 4.0°, no C12, no higher orders. The
frames were the binned Gd₂O₃ r02, 96×96 at 2×2.

| Run | Frames processed | Dropped, gaps | Delivered | Autotune | Direct ptychography |
| --- | ---: | --- | ---: | --- | --- |
| quadratic, r02 ×8, before the fixes | 524,288 | 0, 0 | 40.0 kfps | 13 fits, 2 applied | live; weights in 3.1 s |
| higher orders, the same, before the fixes | 515,897 | 8,391 dropped by daqsim, 5 gaps | 39.4 kfps | 4 fits, 3 applied | still building at the end |
| quadratic, with the debt (the other fixes do not reach it) | 524,288 | 0, 0 | 40.0 kfps | 12 fits, 2 applied | live; weights in 2.7 s |
| higher orders, with the debt and the syncs | 524,288 | 0, 0 | 40.0 kfps | 1 fit, of rows 0–26, applying C21 ≈ 1,340 Å | still building at the end |
| higher orders, after all three fixes | 524,288 | 0, 0 | 39.8 kfps | 1 fit, of rows 0–34, from the shifts | filling, 97% covered |
| higher orders, r02 ×24, after all three | 1,572,864 | 0, 0 | 40,000.8 fps | 15 fits, 3 applied | live from 20.7 s, 100% covered |

In the 24-pass run:
- **2.6 s after the source started:** the first fit, of the rows held so far, applied C10, C12
  and the rotation.
- **14.7 s:** the first fit of the whole field applied C21 (345, −439) Å, C23 (−273, 136) Å and
  C30 8.82 µm. It read frames 10 s old.
- **16.7 s:** a refinement of C10 to −352.8 Å, against −353 Å from `calibrate`.
- **After that:** warm fits came every 1.9 s, with 0.47 s of work each (42 solves).

Direct ptychography's weights were ready at 9.7 s and rebuilt at 14.7 s for the higher orders.
Host memory (2,062.6 MiB) and GPU memory (5,393–5,395 MiB) were flat from 22 s to the end.

The eight-pass run was too short for a fit of the whole field, which took longer than the series.

### Stress at 120,000 fps

96×96 frames at 2×2 binning; BF/ADF; parallax `latest` at ×2; autotune following from the
detuned YAML; direct ptychography with its weights precomputed; batch 512, queue depth 4; one ZMQ
connection; no viewer. The paced sender sent r02 looped 55 times as one series, 3,604,480 frames,
after a one-pass warm-up that is excluded.

| Source and autotune | Frames processed | Missing | Delivered | Autotune | Direct ptychography | Host RSS | GPU memory |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| paced, quadratic, before the fixes | 3,604,480 | 0, 0 gaps | 119,971 fps | 49 fits, 2 applied | live; share scaled 0.5–0.98 | 1,870.5 → 1,870.6 MiB | 4,615 MiB |
| paced, quadratic, after | 3,604,480 | 0, 0 gaps | 119,991.5 fps | 46 fits, 2 applied | live; 0.5–0.98 | 1,869.2 → 1,869.3 MiB | 4,525–4,527 MiB |
| paced, higher orders, before | 3,604,480 | 0, 0 gaps | 120,012 fps | 23 fits, 3 applied | live; down to 0.06 | 2,041.7 → 2,041.9 MiB | 4,889–4,893 MiB |
| paced, higher orders, after | 3,604,480 | 0, 0 gaps | 120,018.5 fps | 24 fits, 3 applied; the higher orders 5.0 s after the first application | live, 100%; 0.25–0.76 | 2,068.7 → 2,068.9 MiB | 5,009 MiB |
| daqsim zeros at 8.334 µs, higher orders, after | 3,600,000 | 0, 0 gaps; daqsim dropped 0 | 119,998.8 fps (daqsim 119,990) | 29 fits, all not valid ("no contrast") | | | |

Every series completed, and every receiver exited with 0. The paced sender blocks rather than
drops, so these runs show that the receiver kept up. They do not show that daqsim would have.

The values applied at 120 kHz were those applied through daqsim. They agree with Phase 1's
`calibrate` on the same recordings: C21 559–745 Å, C23 292–310 Å, C30 8.8–9.6 µm.

daqsim kept up with zeros at 120 kHz this time. On 2026-11-28 it reached 107.2 kfps and dropped
323,718 frames, with autotune on or off. These runs do not show why.

**Not measured:** unbinned (192²) throughput, RDMA (jupiter has no verbs device), a real DCU, and
a browser attached to the viewer.

### Caveats

- **Large stated errors on Gd₂O₃:** about 196 Å for each component of C21 and C23, or 0.45 rad
  at the edge. The fit explains 28% of the signal above shot noise. The values agree across fits
  and with `calibrate`, but a correction this uncertain may not sharpen the image.
- **Slow first fit:** the first fit of the whole field comes 5–12 s after the first application,
  depending on the frame rate and on direct ptychography building at the same time. A larger
  `autotune_share` shortens it.
- **Crystals:** on crystals, C10 from the transfer fit and from the shifts can differ (Phase 1).
  Follow takes C10 from the shifts whenever they are valid.

### Reproducing

On jupiter, in `~/live4d-validation/hoa`:
- `build.sh hoa` builds the working tree (rsynced to `~/git-repos/live4d-hoa`) into `build-hoa`,
  and `in_build.sh` runs a command in the image on that build.
- `suite.sh hoa` and `cal_split.sh hoa 8` run the suite.
- `run_paced_build.sh` with `LIVE_APP=live_app_hoa.py` runs the paced stress. `run_live_build.sh`
  runs daqsim (`make_series.sh` writes its series) with `stress_quad.yaml` or `stress_hoa.yaml`.
- `summarize.py` reads a run; `time_steps.py` and `time_solves.py` time the follower steps and
  the transfer fit's solves.

## Higher-order aberrations: the transfer fit, 2026-12-22

The fit of the direct ptychography transfer (`algorithms/direct_ptycho/aberrations.py`), which
`tools/calibrate` runs after the shift fit: C10, C12, C21, C23, C30 and the rotation, with errors
and a verdict of their own, and its check of the shift fit (`calibration.contradiction`). Live
tuning came next (the entry above).

**Setup:**
- **Simulation:** abTEM 1.1.0 with CuPy 14.2 on jupiter's two A40s, under the home directory
  (`~/live4d-hoa-abtem`). The fits ran this branch's live4d on CUDA.
- **Multislice:**
  - Lobato potentials, 1.95 Å slices.
  - One snapshot of thermal displacements on SrTiO₃ (0.08 Å rms) and the 2D materials
    (0.07 Å). The Au particles are static.
  - The probe: 30 mrad, a soft aperture.
  - The frames: 96 × 96 at 0.998 mrad/px, Poisson at the paper's dose (13,300 e per position)
    and at a tenth of it.
- **Specimens:**
  - amorphous carbon;
  - 3–5 nm Au particles on carbon;
  - SrTiO₃ [001], 4–50 nm thick, on axis and tilted 5 mrad, most with 2 nm amorphised
    layers on each side, as FIB leaves;
  - 2D materials: an AB graphene bilayer, a 3.4° twisted bilayer, and 2H-MoS₂ of 4 and 8 layers.
- **Aberrations:**
  - Three sets: one used while developing the fit, two held back. Their ranges: C21 420–1100 Å,
    C23 150–820 Å, C30 −5 to 12 µm.
  - C10 from −600 Å to focus, compared at mid-thickness.
- **Scans:**
  - 128² positions at 1.98 Å over a 253 Å field that repeats;
  - in focus, steps of 0.17–0.70 Å on smaller fields;
  - 200 kV for every specimen, 80 kV for the 2D materials too.
- **Wrong** means a valid fit with a term off by more than three of its stated errors and by more
  than 0.08 rad at the aperture's edge (35 Å of C21 or C23 at 200 kV).

### Correctness

- **On macOS (CPU), `tests/parallax`:** 383 passed, 8 skipped, 1 failed. The failure is the
  `/proc` test recorded before.
  - `test_live_control.py::test_runner_viewer_tunes_a_replay_and_saves_it` timed out once, run
    beside five other groups. It passes alone and with its own group.
- **New tests:**
  - every detector layout and both frame sizes, noiseless. Bounds at the aperture's edge: 0.02 rad
    for a quadratic probe, 0.1 rad with C21, C23 and C30; C21 and C23 within 5%;
  - shot noise from −600 Å to focus: right to three stated errors, or not valid;
  - the check of the shift fit;
  - autotune from scratch when the shifts are not valid.
- **The taper:**
  - The noiseless tests turn it off (`TAPER = 0`), since their scans repeat.
  - Each pixel's image, moved by the defocus, sees the tapered edges differently. On those 110 Å
    fields that biases the fit by 0.2 rad at the aperture's edge; without the taper it is
    0.013–0.017 rad.
  - The shot-noise test keeps the taper, on an object with an amorphous film (`--film`).

### abTEM gate

256 fits at both doses. **None is valid and wrong.**

Valid fits and rms error of C21 and C23, at the paper's dose, 200 kV:

| Specimen | In focus, fine step | Defocused, 1.98 Å | Near focus, 1.98 Å |
| --- | --- | --- | --- |
| Carbon | 3/3, 11 Å | 13/13, 16 Å | 2/3, 28 Å |
| Au on carbon | 5/5, 15 Å | 12/12, 37 Å | 2/4, 19 Å |
| Graphene bilayer | 1/1, 21 Å | 3/5, 90 Å | 1/2, 99 Å |
| Twisted bilayer | 1/1, 16 Å | 2/5, 120 Å | 1/2, 37 Å |
| MoS₂, 4 layers | 1/1, 41 Å | 6/6, 47 Å | 2/2, 61 Å |

- **Errors:**
  - Carbon, at the paper's dose: 18 of 19 valid; C21/C23 rms 17 Å against a stated error of 35 Å.
  - Au: 19 of 21 valid; rms 31 Å against 91 Å.
  - The jackknife σ is about half the scatter on Au and MoS₂. The stated error, with the model's
    own term, is 2–3 times the scatter.
- **Thickness, not crystallinity, limits it.** MoS₂ of 2.5 nm is fine. SrTiO₃ from 20 nm is always
  refused: 7 of 34 SrTiO₃ fits are valid at the paper's dose and 10 at a tenth.
- **80 kV:**
  - In focus: graphene 9 Å, the twisted bilayer 14 Å, MoS₂ 20 Å.
  - Defocused at 1.98 Å: graphene 2/5 valid (136 Å), the twisted bilayer 3/5 (83 Å), MoS₂ 5/6
    (67 Å).
  - At a tenth of the dose every graphene and twisted-bilayer fit is refused.
- **Probe overlap matters, not strictly Nyquist sampling.** Defocused fits work at 1.98 Å on
  carbon, Au and MoS₂. In focus needs a fine step, and near focus at 1.98 Å is often refused.
- **Direct ptychography with the fitted χ:** the correlation with the projected potential, mean of
  18 scans.

  | Scans | C10 and C12 only | Fitted | True χ |
  | --- | --- | --- | --- |
  | Defocused | 0.67 | 0.82 | 0.83 |
  | In focus | 0.91 | 0.96 | 0.96 |

- **The shift fit near focus:** valid shift fits there were off by half the defocus or more,
  sometimes with the wrong sign: on graphene at −600 Å they gave +130 Å. A valid transfer fit
  that disagrees makes the calibration not valid.

### Real data

The 2026-11-03 Gd₂O₃ recordings: 256² positions at 1.976 Å, 30 mrad, 200 kV, binned 10, 20 and
50 µs, binned 20 µs in focus, and unbinned (192²) 50 µs.

- **The shift fit:** C10, C12, φ12, the rotation and the flip are the same as before to the last
  digit, at both frame sizes. So are the verdicts: the defocused ones are valid, the in-focus one
  is not (rms residual and rotation).
- **The transfer fit** is valid on the four defocused recordings: C21 559–745 Å, C23 292–310 Å,
  C30 8.8–9.6 µm.
- **The two C10s differ.** C10 + b·C30 is 26–59 Å from the shifts' C10 (12–18%), against a
  combined error of 15–17 Å: on a crystal the two fits see different depths.
  - The check's first tolerance, a depth of field or 10% of C10, called three of these
    calibrations not valid.
  - It now needs three errors and a quarter of C10 together.

### Caveats

- `MODEL_RAD` (0.6 rad for C12 to C23) was tuned on one gate case.
- **A mirror:** direct ptychography images with the fitted χ came out mirrored left to right
  against abTEM's potential. The fitted angles match abTEM's, so the detector frame is right.
  Check the scan axes on real data.
- **Repeating scans:** the gate's scans repeat, like the tests'. Real scans do not, so their edges
  add a leakage the gate does not measure.
- **Not stress-tested here:** the live path is unchanged with the default settings. The stress
  runs with live tuning are in the next entry up.
- **Not checked against an instrument:** the corrector notation (C1, A1, B2, A2, C3).

### Reproducing

On jupiter, in `~/live4d-hoa-abtem`, with abTEM's environment: `sim.py` simulates a case (for
example `--specimen carbon --c10 -350 --ab ho`; `--kv 80`, `--fine`, `--layers`, `--twist`).
`eval4.py` runs `calibrate` on cases against their truth, one JSON line each, and `gallery.py`
reconstructs with the quadratic, fitted and true χ. The Mac tests run as above.

## Commissioning, autotune and shadow-montage options, 2026-11-28

The calibration tools (`tools/calibrate`, `tools/commission`), live aberration fitting
(`autotune`), the shadow-montage options (`sync`, `phase_flip_polarity`,
`phase_flip_keep_amplitude`, `render_bin`) and fractional upsampling.

**Setup:**
- **Host:** one A40 on saturn, the same host as on 2026-10-31.
- **Image:** the 2026-10-31 image under Apptainer, with this branch's changed Python bound over
  the installed package. The compiled parts are unchanged.
- **Source:** DECTRIS daqsim `daqsim-and-rdma-26.10.22.48491-g15b27e55d8` on the same host.
- **Data:** the 2026-11-03 Gd₂O₃ recording r02: 256² positions at 1.976 Å, 30 mrad, 200 kV,
  2×2 binned, 2.87 kB per frame.
- **Paths:** everything ran under the home directory. ZMQ only (no verbs device); all same-host.

### Correctness

- **The suite in the image:** 467 passed, 47 skipped and 1 failed. The failure,
  `test_codec.py::test_sample_capture_matches_hdf5_filter`, is the h5py conflict recorded on
  2026-10-31, and it passes alone. On macOS, `tests/parallax` passes except the `/proc` test
  recorded before.
- **New tests:**
  - `test_calibrate.py`: both detector sizes; derived angular sampling; descan; an invalid fit;
    the YAML; commission.
  - `test_shadow_montage.py`: a numpy deposit oracle for whole and fractional U; a port of the
    shadow montage's `process_one` for its four orientation cases at 96² and 192²; its CTF
    correction on its own grid; render_bin; and the runtime at 96²/192²/96² with an empty and
    partial batches and frames that disagree with START.
  - `test_autotune.py`: measure and follow on simulations at both sizes; the queued viewer
    path; invalid, blank and in-focus fits never applied; one follower per batch; the switches.
- **A pre-existing bug fixed:** an empty batch crashed the accumulator.

### Calibration

| Source | C10 (Å) | Rotation (°) | Centre (px) | Verdict |
| --- | --- | --- | --- | --- |
| r02 `.dstream`, `tools/calibrate`, Mac CPU, 11 s | −353.0 ± 0.7 | 4.81 ± 0.08 | (47.44, 47.56) | valid, rms 0.099 px, descan 0.13 px |
| r02 through daqsim at 40 kHz, `tools/commission` recording, A40 | −353.0 ± 0.7 | 4.81 ± 0.08 | (47.44, 47.56) | valid; 0 dropped |
| STO 256², 0.988 Å, `tools/calibrate` | — | — | — | not valid: rms 3.8 px, with what to record instead |

The angular sampling, 0.9983 mrad/px, was derived from the nominal 30 mrad. The offline
calibration of 2026-11 gave −350 Å and 4.81° for r02.

daqsim's START reported `incident_energy` 8000 eV, its own default. The tool warned that it
disagreed with `--energy`, which is why the energy stays a required input.

### Live autotune through daqsim

Live4D in service mode, with `upsampling: 2`, `accumulate: latest`, and the viewer's server on
but no browser. The YAML was detuned: C10 −200 Å (the calibration is −353 Å), rotation 4.0°
(4.81°), no C12. daqsim replayed r02 eight times at 25 µs (40 kHz).

| Run | Frames | Dropped | Branch | Autotune | OBF |
| --- | ---: | ---: | ---: | --- | --- |
| follow | 524,288 | 0 | 40.0 kHz | 13 fits, 3 applied; first applied 1.5 s after the source started; final C10 −352.5 ± 1.3 Å, rotation 4.70 ± 0.17° | off |
| follow + OBF | 524,288 | 0 | 40.0 kHz | the same | weights for −352.5 Å built in 2.5 s, live at 10.6 s, 100% covered, 229 kHz |

A fit of the whole field took 33 ms of work on the A40, spread over about 175 ms of batches. The
first fit took 143 ms, because it builds the FFT plans.

Host memory rose by about 10 MB/s while the viewer server filled its 512 MB snapshot history.
GPU memory was flat (4,063 MiB).

**Focus walk.** r02 re-rendered per pass at another microscope C10 with
`tools/refocus_dstream`: −353, −480, −260, −450, −353 Å, two passes each. 655,360 frames at
40 kHz, 0 dropped. Follow, fitting the whole field every 0.5 s, applied each step in two
applications, within 1.1–1.5 s:
- the first application at an intermediate value, while the field still held the previous
  pass;
- the second at the new value, within a quarter of a depth of field (28 Å) of the walk.

Two findings were fixed before these runs:
- A region of the newest rows could straddle two passes, i.e. two foci. It now never does.
- Fits of different parts of the field restarted the median. It now restarts only on a change
  of more than four times the follow threshold.

`refocus_dstream` moves pixels by whole scan pixels, so steps below about 1.4 px at the disk edge
(here −47 Å) are not emulated faithfully. The paper's draft Fig. 9 and
[images/autotune_walk.png](images/autotune_walk.png) show this run; their data are in the
sessions folder's `derived/autotune/walk/`.

### Shadow-montage options on real data

`sync: 700/127` (Ns ≈ 5.512, fractional, |C10| = 359 Å), rotation 0, `normalize`, no DC
correction, `bright_field`, crossover `auto`: the 1,411² image of r02 against the port of the
montage, over the 1,347² interior.

| Path | Max difference | Image rms |
| --- | ---: | ---: |
| offline, A40 | 2.4×10⁻⁷ | 0.48 |
| live through daqsim at 40 kHz, 0 dropped | 2.4×10⁻⁷ | 0.48 |

### Stress at 120,000 fps

**Configuration:**
- 96×96 frames at 2×2 binning; BF/ADF; parallax `latest` at ×2; autotune following from the
  detuned YAML; batch 512, queue depth 4; one ZMQ connection; no viewer.
- Each measured series follows a one-pass warm-up, which is excluded.
- The paced sender (`tests/benchmarks/paced_send.py`) sent r02 looped 55 times
  (`tools/repeat_dstream`) as one series: 3,604,480 frames.

| Source | Frames processed | Missing / dropped | Delivered | Autotune | Host RSS | GPU memory |
| --- | ---: | ---: | ---: | --- | --- | --- |
| daqsim zeros at 8.334 µs | 3,276,282 | 323,718 dropped by daqsim | 107.2 kfps | 30 fits, all not valid ("no contrast"), none applied | flat, 1,607 MiB | flat, 4,063 MiB |
| the same, autotune off | 3,192,008 | 407,992 dropped by daqsim | 104.3 kfps | — | | |
| paced sender at 120 kHz | 3,604,480 | 0 missing, 0 gap events | 120,014 fps (sender 119,999.7 Hz) | 45 fits, 2 applied; C10 −352.8 ± 1.1 Å, rotation 4.86 ± 0.13° | 1,746.7 → 1,747.3 MiB over 30 s | 3,965–3,967 MiB |
| paced sender + OBF (weights precomputed) | 3,604,480 | 0 missing, 0 gap events | 120,017 fps | 44 fits, 2 applied | 1,873 MiB after OBF's start | 4,613–4,615 MiB |

Every series completed and the receiver exited cleanly. With OBF, its share scaled to between 0.5
and 0.78 under the load, and it went live at 100% coverage.

The daqsim runs are limited by its single connection, as on 2026-10-31 (109 kfps then). Turning
autotune off did not raise the rate. The paced sender, which blocks rather than drops, ran at the
requested rate throughout, so the receiver kept up.

**Not measured:** unbinned (192²) throughput, RDMA, a real DCU, and a browser attached to the
viewer.

### Reproducing

The helpers are in `~/live4d-validation` on the hosts, with each run's logs and results:
- `in_image.sh`: the image with the working tree bound over it, and `/tmp` under the home
  directory;
- `daqsim.sh`, `make_series.sh`: daqsim's filewriter writes a series, and
  `tests/benchmarks/dstream_into_daqsim.py` fills it with a recording;
- `run_live.sh` with `driver.py` and `live_app.py`, `run_paced.sh`: the runs;
- `poll.py`: the viewer's server polled like a page;
- `shadow_check.py`: the montage comparison.

## Live OBF, 2026-10-31

Live optimum bright field (OBF) beside parallax, the pacing that keeps it from stalling the
parallax branch, and the viewer changes, on two TU Delft hosts, jupiter and saturn. Each has two
NVIDIA A40 GPUs (46 GB), driver 580 with CUDA 13.0, two AMD EPYC 9454 processors (192 threads) and
1.5 TB of memory. Neither has Docker, so the `parallax` target was built with Docker on a Mac
(`--platform linux/amd64`, `CUDA_ARCHITECTURES=86`), saved with `docker save` and run as an
Apptainer 1.5.4 image (`apptainer exec --nv`). The final image (`sha256:73f1dca0`) was built from
this branch's code, which has changed since only in `--obf-share`'s help text, the documentation
and the benchmark helpers. Neither host has a verbs device, so only ZMQ was run and RDMA is
unverified. The source was DECTRIS daqsim `daqsim-and-rdma-26.10.22.48491-g15b27e55d8`, also
under Apptainer, on the receiver's host.

### Correctness

- The suite in the image on one A40 (`holoscan_pipeline/tests`) gives 421 passed, 47 skipped and
  1 failed. The failure, `test_codec.py::test_sample_capture_matches_hdf5_filter`, imports h5py
  into a process that already loaded the native writer's HDF5 1.10, and it passes alone. The
  skips need matplotlib, quantem, bitshuffle, the apoferritin capture or an RDMA device.
- This covers `test_stream.py`'s live graph cases, among them OBF configured on, OBF chosen over
  HTTP during a series, and the service-mode tick applying a retune and finishing OBF after END.
- On macOS the CPU suites (`tests/parallax`, `test_pipeline_settings.py`) pass but for
  `test_telemetry.py::test_resource_sampler_handles_unsupported_gpu`, which reads `/proc`.

### Real frames through daqsim

daqsim's test images are zeros, which compress 144 to 1, cost almost nothing to decode and make
meaningless images. So daqsim also replayed real frames. Its filewriter wrote a series at the
chosen frame time (2×2, BSLZ4), and `tests/benchmarks/dstream_into_daqsim.py` replaced each
frame's chunk with one of a `.dstream` recording, without recompressing, since a Stream2 BSLZ4
blob is a bitshuffle HDF5 chunk. A sample of frames read back through the HDF5 filter matched
live4d's own decoding pixel for pixel. The recordings are the 2026-10-20 Gd₂O₃ binned scan (ARINA,
256² positions, 30 mrad, about 2.25 kB a frame) and focus walks made from it with
`live4d.parallax.tools.refocus_dstream`. The parallax settings are that scan's calibration
(EM_Realtime_Processing `sessions/2026-10-20_Gd2O3/calibration/binned.flags`), with `accumulate:
latest`.

### Stress at 120,000 fps: target not met

3,600,000 frames of 96×96 at 2×2 binning in 30 s, BSLZ4, one ZMQ connection, batch 512 and queue
depth 4, after a 128-frame warm-up series, on jupiter without the viewer. daqsim raises a frame
time of 1/120000 s to its minimum at 2×2, 8.334 µs (119,990 fps). These runs predate the pacing
changes below.

| Source | Branches | Processed | Dropped by daqsim | Delivered |
| --- | --- | ---: | ---: | ---: |
| zeros | BF/ADF, parallax `scan`, 2000×1800 | 3,434,222 | 165,778 | 112.4 kfps |
| zeros | BF/ADF, parallax `latest` ×2 | 3,323,983 | 276,017 | 109.0 kfps |
| Gd₂O₃ walk | BF/ADF, parallax `latest` ×2, OBF off | 1,723,739 | 1,876,261 | 55.7 kfps |
| Gd₂O₃ walk | BF/ADF, parallax `latest` ×2, OBF on | 1,864,140 | 1,735,860 | 60.2 kfps |
| Gd₂O₃ walk | BF/ADF only | 1,772,495 | 1,827,505 | 57.2 kfps |

With real frames BF/ADF alone delivers what parallax and OBF do, so the limit lies upstream of the
processing. Host RAM and GPU memory stayed flat in every run.

### One ZMQ connection carries about 55 thousand real frames a second

A counter that only receives (`tests/benchmarks/zmq_probe.py`) took daqsim's stream during the
same replays.

| Host | Replay | Connections | Received | Dropped by daqsim |
| --- | --- | ---: | ---: | ---: |
| jupiter | Gd₂O₃ walk at 119,990 fps | 1 | 54.9 k/s | 1,891,566 of 3,600,000 |
| jupiter | Gd₂O₃ walk at 119,990 fps | 3 | 116.9 k/s in all | 42,352 of 3,600,000 |
| jupiter | zeros at 119,990 fps | 1 | 116.3 k/s | 43,744 of 3,600,000 |
| saturn | Gd₂O₃ walk at 100,000 fps for 30 s | 1 | 57.5 k/s | 1,207,774 |

One connection carries about 140 MB/s on both hosts, which is 55 to 57 thousand of these frames a
second. Three connections reach about 117 thousand messages a second, daqsim's own ceiling here.
The same imagemux runs on a DCU. The 2026-10-20 session needed three connections because the DCU
paced each one (issue #9), as its recording's interleaved image ids show. So 120 kHz of real
frames from an ARINA over ZMQ needs a receiver with several connections, or RDMA.

### What Live4D sustains on one socket

`tests/benchmarks/paced_send.py` sends a recording over one PUSH socket at a set rate. PUSH waits
for the receiver rather than dropping, so a rate below the one asked for means the receiver fell
behind. Six series of the 524,288-frame focus walk, on saturn, with OBF on from the start, its
weights precomputed, and the viewer's server publishing snapshots but no browser:

| Upsampling | Rate | Received | Missing | Delivered | OBF |
| --- | ---: | ---: | ---: | ---: | --- |
| ×2 | 100 kHz | 3,145,728 | 0 | 100.0 kfps | live from the 2nd series |
| ×4 | 100 kHz | 3,145,728 | 0 | 100.0 kfps | live from the 3rd series |
| ×4 | 120 kHz | 3,145,728 | 0 | 119.9 to 120.4 kfps | live from the 3rd series, its share scaled to 0.625 |

Unpaced (`replay_to_zmq --fast`) at ×2 with OBF on, all 524,288 frames arrived without a gap at
112 kfps, the sender's own limit. OBF then yields the whole time, since every batch waits.

### With the viewer open

A scripted demo drives the viewer in a browser through the Chrome DevTools protocol and records
it with the page's own recorder. It zooms, filters, tunes C10, switches OBF's weights on and
chooses OBF while daqsim replays a focus walk followed by the in-focus scan. Before the pacing
changes, choosing OBF took the branch from 50.0 to about 40 kfps at ×2 and 50 kHz, and daqsim
dropped 959,063 of 6,291,456 frames. At ×4 and 33.3 kHz it dropped 522,880 of 4,194,304. Timing
the parallax callbacks found the causes.

- A deposit's batched FFTs saw a new batch size at almost every step, and each new size made
  cuFFT build a plan in the callback, about 80 ms.
- Pieces of the weights' build ran 0.3 to 0.9 s of NumPy between yields.
- The service-mode tick stepped OBF on top of the batches during the scan.
- The in-process viewer's histograms took about 6 ms a channel in the publishing callback.
- A queued request's reply described the state before it, so the page took the OBF just chosen
  for a channel switched off and went back to parallax.

After the changes (see the [changelog](CHANGELOG.md)):

| Upsampling | Frame time | Host | Frames | Dropped | Branch | OBF live after choosing it |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ×2 | 20 µs | saturn | 5,058,847 | 0 | 50.0 kHz | 9 s, and 4 s the second time |
| ×4 | 20 µs | saturn | 5,336,710 | 0 | 50.0 kHz | 8 s |
| ×4 | 30 µs | jupiter | 3,524,792 | 0 | 33.3 kHz | 8 s |

Those seconds are OBF covering the 65,536 frames held while the scan rewrites them at the frame
rate. Parallax is not slowed meanwhile. The ×4 run at 50 kHz is
[live4d_obf_demo_x4_50kHz.mp4](images/live4d_obf_demo_x4_50kHz.mp4).

### Caveats

- The first OBF build in a run creates cuFFT plans and stalls the branch once, for up to about
  0.8 s. daqsim's buffer absorbed it in every run.
- On jupiter, while another user's job held the host's load near 96, a run delivered 30 to 40
  kfps from its first batch, before OBF was on. Timing results need a quiet host.
- Not run: RDMA, a real DCU, and browser-attached runs above 50 kHz.

### Reproducing

The image, on a host with Docker or built elsewhere and moved, as here:

```bash
docker buildx build --platform linux/amd64 -f docker/Dockerfile.holoscan --target parallax \
  --build-arg CUDA_ARCHITECTURES=86 -t live4d:parallax --load .
docker save live4d:parallax | ssh host 'cat > /tmp/live4d.tar'
ssh host 'apptainer build live4d.sif docker-archive:///tmp/live4d.tar'
```

Under Apptainer, `apptainer exec --nv --cleanenv --no-home live4d.sif python3 -P -m live4d
--config pipeline.yaml` runs the application. The suite runs as the
[pipeline guide](../holoscan_basic_ingest.md) says, with the repository bound at `/work`.
daqsim's image converts with `apptainer build daqsim.sif docker-archive://daqsim_x86_64.tar` and
runs unprivileged with writable directories bound at `/daqsim` and `/opt/dectris` and its HTTP
moved off port 80 (`DCU_BASE_SYSTEM_HTTP_ADDRESS=127.0.0.1:8080`). On the host network its
Stream2 output listens on port 31001, and an RDMA device is needed only for its `cbor-rdma` mode.

## Integration, 2026-10-27

The integration incorporates `origin/main` at `a83f583` (verified with a fresh fetch).
The parallax engine, readout, and orientation files are unchanged apart from imports;
the migrated tests retain their independent float64 numerical references.

### Correctness and packaging

- CPU configuration, numerical, replay, continuous accumulation, pass saving, tuning,
  viewer, telemetry, CBOR parser, and protocol checks: **329 passed, 32 skipped**.
  The skips require optional comparison data/oracles, unavailable devices, or a display.
- Final GPU suite: **61 passed, 14 skipped** (optional RDMA/codec paths).
  Nine combined CUDA integration cases passed for branch combinations, slow consumers,
  empty/partial batches, and consecutive 96×96 / 192×192 series. An additional real
  HTTP tuning test passed: the viewer request queues a change, a runtime callback
  applies it, and the final latest-mode image and shifts match a fresh reconstruction. Interruption saves partial results without fabricating END;
  an injected compute failure saves partial results and closes the viewer.
- The baseline GPU/protocol run passed 90 checks with 29 optional skips. Five existing
  `dectris/tests/test_imagemux.py::ProbeTest` cases fail because `tools.probe_imagemux`
  is absent from current main. A focused rerun confirms the missing helper; changing
  Python search paths does not resolve it. They are excluded from the final CPU run.
- Both shared Docker targets build native bindings and generated schemas from a fresh
  build directory. Imports and browser assets were checked. The standalone wheel
  imports offline replay without importing Holoscan and includes the browser assets.
- The combined graph has five partitions and four CUDA compute streams. Its only
  diagnostic is `OPERATOR_SERIALIZATION_DOMAIN_SPLIT_ADVISORY` (413, `python.gil`);
  no compile errors were reported.

Run the CPU tests from the repository root in an environment with the parallax/dev,
notebook, and visualization dependencies. Use the built package for live tests:

```bash
PYTHONPATH=holoscan_pipeline/python:dectris/src python -m pytest -q \
  holoscan_pipeline/tests/parallax holoscan_pipeline/tests/test_pipeline_settings.py \
  dectris/tests/test_messages.py dectris/tests/test_imagemux.py -k 'not ProbeTest'

docker run --rm --gpus all -v "$PWD:/work:ro" --entrypoint python3 \
  live4d-integration:parallax -B -m pytest -q -p no:cacheprovider \
  /work/holoscan_pipeline/tests/test_stream.py
```

### Stress result: target not met

Host: RTX A3000 Laptop GPU (6 GiB), driver 615.71.09, 16 logical CPUs. Source:
`daqsim:latest`, version `daqsim-and-rdma-26.10.22.48491-g15b27e55d8`.
The simulator supports ZMQ and exposes RDMA configuration; this host has no
`/dev/infiniband`, so RDMA was not run. The local simulator archive is outside the
repository; the test used an existing image and stored its own state under ignored
`daqsim/integration/`. An existing `daqsim-hdf5` container was left untouched.

The receiver and simulator ran on the same host through one ZMQ connection.
The measured series requested **3,600,000 uint16 frames at 120,000 fps**, 96×96 pixels,
2×2 binning, BSLZ4. The trigger call took 30.089 s. A separate 128-frame warm-up
series ran first on the same graph/connection and had no transport drops. Only the
second acquisition contributes to the measured counts and timing. The simulator
sent zero-valued frames; these are not representative of real diffraction data.

Shared configuration: device 0, batch size 512, queue depth 4, scan 2000 columns ×
1800 rows, BF/ADF enabled, parallax enabled, writer and ANS disabled. Explicit
parallax settings for this measurement: energy 200000 eV, semiangle 30 mrad,
angular sampling 1.066 mrad/pixel, scan sampling 1.98 Å, C10 −300 Å, rotation 3.75°,
upsampling 1, accumulation `scan`, frame mean retained. This selects 2477 BF pixels.
These are measurement settings, not acquisition defaults.

| Measurement | Warmed combined run |
| --- | ---: |
| Source frames requested / announced | 3,600,000 |
| BF/ADF frames completed | 2,277,814 |
| Parallax frames completed | 2,277,814 |
| Missing positions / simulator dropped frames | 1,322,186 |
| Duplicate positions | 0 |
| BF/ADF delivered interval / delivered rate | 30.138 s / 75,564 fps |
| Parallax branch submission rate | 75.6 kfps |
| Trigger to both branches finished and graph stopped | 30.771 s |
| Completed combined rate over that wall interval | 74,025 fps |
| Observed pipeline container RAM | 1.465–1.466 GiB |
| Observed total GPU memory (including desktop) | 3077–3079 MiB |
| Observed GPU utilization | 22–27% |

The parallax report correctly says `INCOMPLETE SCAN`; source drops equal missing
positions. The simulator resets its dropped counter on each arm; these are per-series
counts. Both branches finished the delivered series, results were saved, and
cooperative shutdown completed. Host/GPU memory remained bounded in the samples.
The last parallax progress lower bound at 30.0 s was 2,252,800 frames; the final
2,277,814 were complete by 30.771 s. Internal publication windows permit at most
three outstanding decoded and three compressed publications. Source-side queue
occupancy and exact end-to-end latency were not instrumented, so this does not
establish a maximum backlog or a pipeline bottleneck. The final completion occurred
about 0.68 s after the trigger call returned.

Two diagnostic runs also missed the target. An initial combined run overlapping CPU
tests delivered 1,195,181 frames at 27.2 kfps and dropped 2,404,819; it is not a fair
performance comparison. A BF/ADF-only run delivered 1,393,911 at 34.1 kfps and dropped
2,206,089, with about 910–912 MiB container RAM. The runs differed in warm-up and
CPU activity and thread settings (the cold combined run used `OMP_NUM_THREADS=2`;
the BF/ADF-only and warmed combined runs left it unset), so they do not measure the incremental cost of parallax. None supports
a claim of sustained 120,000 fps on this host.

The [machine-readable result](validation.json) retains completion counts, resource
samples, and diagnostics. Measurement helpers are in
`holoscan_pipeline/tests/benchmarks/combined.py` and `simulator.py`. The first wraps
the production `PipelineApp` and stops after both branches finish two series; the
second drives only the isolated test simulator and samples Docker/GPU resources.
They are validation fixtures, not another application graph.

### Simulator setup used

The isolated simulator was launched from the repository root:

```bash
docker run --rm --name live4d-integration-sim \
  -p 127.0.0.1:18081:80 -p 127.0.0.1:35555:31001 \
  -v "$PWD/daqsim/integration:/daqsim" daqsim:latest
```

Only that simulator was initialized/configured using SIMPLON API 1.8.0: initialize,
filewriter mode disabled, stream mode enabled, stream format cbor, compression bslz4,
binning mode 2x2, trigger mode ints, ntrigger 1, nimages 3,600,000, count_time 7e−6,
and frame_time 1/120000. Geometry readback was 96×96; dropped counts were read after
each acquisition. The measurement helper arms a 128-frame warm-up, waits for its
saved result, sets nimages to 3,600,000, arms again, triggers, and waits for both ENDs.
Use the measurement settings above in `/tmp/live4d-stress.yaml`, then run:

```bash
docker run --rm --gpus all --network host --name live4d-integration-isolated-stress \
  --entrypoint python3 \
  -v /tmp/live4d-stress.yaml:/etc/live4d.yaml:ro \
  -v "$PWD/holoscan_pipeline/tests/benchmarks/combined.py:/benchmark.py:ro" \
  live4d-integration:parallax /benchmark.py > /tmp/live4d-isolated-stress.log 2>&1 &
python holoscan_pipeline/tests/benchmarks/simulator.py > /tmp/live4d-isolated-stress-monitor.log
```

### Unverified optional paths

RDMA hardware smoke/stress tests, MPS execution, real detector acquisition, and real
`quantem.gpu` ANS encode/decode were unavailable. ANS staging participates in the
combined branch tests through an instrumented sink; this verifies consumer accounting
and frame preservation without claiming codec performance. The HDF5 metadata and
writer integration tests use the incorporated main implementation.
