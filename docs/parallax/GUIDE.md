# Parallax in Live4D

New to Live4D? [Getting started](GETTING_STARTED.md) walks through a first run without a
microscope, the detector's setup, commissioning (calibration) and the live run. This guide is the
reference for the settings.

`python -m live4d --config pipeline.yaml` runs one HSDK5 application. BF/ADF always
processes the decoded batches. Optional parallax, HDF5, and ANS consumers share those
same read-only tensors, bounded by the slowest consumer. Each branch has its own
partition, and finite acquisition completes only after all enabled branches finish END.

Build either target from the repository root (set CUDA architecture for your GPU):

```bash
docker build -f docker/Dockerfile.holoscan --target pipeline --build-arg CUDA_ARCHITECTURES=86 -t live4d:pipeline .
docker build -f docker/Dockerfile.holoscan --target parallax --build-arg CUDA_ARCHITECTURES=86 -t live4d:parallax .
```

Both targets launch `python3 -m live4d`. The parallax target adds CUDA PyTorch and
offline decoding dependencies. YAML selects the branches. ANS additionally needs
`quantem.gpu` (see `docker/Dockerfile.ans`; it can extend `live4d:parallax`). The source
wheel supports offline utilities; native bindings and schemas for live use are built
by CMake and included in the Docker targets. Viewer assets are included in both.

Parallax defaults to `enabled: false`, and does not import PyTorch when disabled.
When enabled, these acquisition values are required under `parallax`:

| Key | Unit |
| --- | --- |
| `energy` | eV |
| `semiangle` | mrad |
| `angular_sampling` | mrad per input detector pixel, for the actual binning |
| `scan_sampling` | Å per scan pixel |
| `defocus` | Å, negative for underfocus in the established convention |
| `rotation` | degrees |

There are no production defaults for these values. `scan.width/height`, `device`,
`batch_size`, transport, and queues come from shared settings. START metadata selects
96×96 or 192×192 uint16 geometry and may override the scan dimensions. A new scan-mode
reconstruction is built per START. Persistent modes reject changes to scan or detector
geometry; their acquisition calibration must remain appropriate for the detector mode.

### ARINA orientation presets

The column flip and the rotation's twin are set by the detector and how it is installed, so they
stay the same on one instrument. The reported presets for an ARINA (with SavvyScan and most
other scan generators):

| Detector | `flip_cols` |
| --- | --- |
| commercial ARINA | `false` |
| prototype ARINA | `true` |

| Installed position | `rotation` |
| --- | --- |
| left to column | near 0° |
| right to column | near 180° |

Commissioning measures the exact angle: give it the presets as `--flip-cols off|on` and
`--rotation-prior 0|180`, so that the fit reports that twin (in yaml settings: flip_cols and rotation_prior). The shifts alone cannot tell
(C10, C12, θ) from (−C10, −C12, θ + 180°), so a hand-written `rotation` about 180° from the preset
matches the data only with `defocus` and `c12` negated. If that is what the image needs, check
the defocus sign convention rather than keeping both.

`python -m live4d.parallax.tools.calibrate` measures `center`, `flip_cols`, `rotation`,
`defocus`, `c12`/`phi12`, if not given `angular_sampling`, and, when its transfer fit is valid,
`c21`/`phi21`, `c23`/`phi23` and `c30` (with `higher_orders: true`) from one recorded scan, and
writes them as these settings ([commissioning](GETTING_STARTED.md#commissioning-calibrate-once-per-configuration)).
`--quadratic` skips the transfer fit.

Other parallax settings include `center: [row, col]` (default: frame center), `c12`
(Å), `phi12` (degrees), the [higher-order aberrations](#higher-order-aberrations) `c21`, `c23`,
`c30` (Å) and `phi21`, `phi23` (degrees), `upsampling`, `flip_cols`, `detector_layout`,
`subtract_frame_mean` (false), `phase_flip`, `dc_correct`, `normalize`, `coverage`,
`lowpass`, `highpass`, `butterworth_order`, `suppress_nyquist: auto|on|off`, and
`band_limit`. Filters are readout operations. `upsampling` is any number from 1 to 64: a
fractional U gives a round(N·U) grid of step/U pixels, with each scan position rounded to its
nearest output pixel and each pixel's shift rounded on its own, so the coverage, the DC
correction and the phase flip stay exact. `phase_flip_polarity: phase|bright_field`,
`phase_flip_keep_amplitude: null|auto|q`, `sync` and `render_bin` are described under
[shadow-montage conventions](#shadow-montage-conventions), and the `autotune` settings under
[live aberration fitting](#live-aberration-fitting-autotune). `accumulate` accepts `scan`, `latest`,
`all`, `reset`, or `swap`; `latest` requires batch size no larger than scan positions.
`swap` supports `pass_average` in (0,1]. `save_passes` and `save_passes_dtype` save
completed passes; writes apply backpressure so pending output memory stays bounded.

`out_dir` receives the existing raw, corrected, phase-flipped, and optional coverage
arrays, shift arrays, and a numbered copy for each acquisition. END reports completeness.
Interruption saves partial results and reports incompleteness without fabricating END.
Service mode keeps one connection and graph alive across scans. `scan` starts fresh;
the other accumulation modes persist, including the existing pass numbering behavior.

Set `viewer_port` (for example 8050) and optionally `viewer_host` to serve the browser
viewer with live tuning. `live_endpoint` optionally publishes snapshots over ZMQ;
`live_every` or `live_every_rows` throttle them. Live tuning requests enter a bounded queue and apply in the next parallax callback
on its runtime CUDA stream: a decoded batch, or in service mode the branch's tick between batches. HTTP threads never retain
borrowed stream handles. The live benchmarks panel on the right is for debugging and opens while
the viewer's "live benchmarks" checkbox is ticked, or with `?benchmarks=1` in the address. Its
throughput and host batch timing refer to the **parallax branch**. Host submission timings include existing waits; they measure neither
GPU kernel duration nor whole-graph completed throughput. CPU/GPU/network resources
are process/host observations. BF/ADF images are outside this viewer's scope.

## Direct ptychography

With `accumulate: latest`, direct ptychography of the frames the store holds is a live channel next
to parallax, on the parallax output grid. It uses the optimum bright-field (OBF) weighting, and
earlier releases called it OBF: the old setting and flag names (`compute_obf`,
`precompute_obf_weights`, `obf_share`) still load, with a message. The viewer's channel list holds
parallax, phase-flipped parallax (the default) and direct ptychography, which is reconstructed only
while it is shown, so choosing it starts the reconstruction and choosing another channel stops it.
These settings sit under `parallax`:

| Key | Default | Effect |
| --- | --- | --- |
| `compute_direct_ptycho` | `false` | Reconstruct direct ptychography from the start, as choosing it in the viewer does. It adds the channel `direct_ptycho` and saves `parallax_direct_ptycho.npy`. |
| `precompute_direct_ptycho_weights` | `false` | Build direct ptychography's weights (its Gram) from the start and again after every retune, so that choosing direct ptychography needs only a sweep of the frames held. The viewer's "direct ptychography weights" checkbox does the same. |
| `direct_ptycho_share` | `0.4` | The share of the parallax branch's time direct ptychography may take, on its stream. |

Both direct ptychography switches require `accumulate: latest`, since the other modes keep no frames
to read.

Direct ptychography costs much more per frame than parallax, so it never runs inside the parallax
accumulation. After each batch the sink sets aside `direct_ptycho_share` of the interval between
batches (within 0.5 to 50 ms) for it, so its part of the branch follows the frame rate. It saves
these shares up into steps of 8 ms, so that a step's own cost of gathering positions and launching
the deposit stays a small part of it. In the live graph the interval is the one between the batches'
publish times, which the source sets. A batch that waited in the queue longer than that interval
means the branch is behind, and it adds nothing to direct ptychography's share, nor does the batch
that publishes a snapshot. Direct ptychography also yields when the branch is busy for any other
reason, such as the viewer's server threads. The sink compares the branch's time per batch with the
interval over half a second, halves direct ptychography's share when it exceeds 80%, down to none,
and lets it grow back below 60%. A stalled branch fills the receiver's publication window, and then
the source's buffers, within tens of milliseconds, so the branch has to keep up batch by batch and
not only on average. The offline replay has no publish times and uses the time since the previous
batch, so there direct ptychography slows the replay by about its share. The step runs inside the
parallax operator's callback, on its runtime stream, and the tracker
(`live4d.parallax.direct_ptycho`) keeps no thread and no stream of its own. Each step's device work
is bracketed by CUDA events. The next step does nothing until they have completed, and sizes its
work from the longer of its device time and its host time, so at most one step is queued behind the
parallax work. Its weights take seconds per geometry and are built in the same steps, in pieces of
about 10 ms of host or device work (`DirectPtychoSetup.build_steps`). The first build in a run also
creates cuFFT plans, which stalls the branch once for up to about 0.8 s. A deposit pads its batches
to powers of two, so that its FFTs see a few sizes, since a cuFFT plan for a new size takes tens of
milliseconds to make. The last three setups are cached, so a retune back to an earlier geometry
finds its weights again. Direct ptychography keeps up with the frames when its deposit rate times
its share exceeds the frame rate, and a larger share leaves the parallax branch less headroom.

In service mode the parallax branch also runs on a 20 Hz clock (`ParallaxTickOp`) between
batches. Each tick applies queued tuning, and once no batch has come for two ticks it gives direct
ptychography `direct_ptycho_share` of the period, so C10, C12 and the rotation can be tuned between
scans and after the last one, and direct ptychography follows the retune. A finite
run finishes direct ptychography at END, before it saves, so `parallax_direct_ptycho.npy` is then
the image of every frame held with exact bright-field means. In service mode the next START may
follow at once, so END saves direct ptychography's latest image as it is, and the run's end saves it
again if the ticks refined it.

Choosing the channel shows an image at once and lets direct ptychography wipe in, as a scan would.
It starts as the phase-flipped parallax image of the same frames, scaled to direct ptychography's
contrast, which the reconstruction replaces row by row from the scan line outwards. New frames are
deposited as they arrive, and the frames held are swept back from the scan line, newest first, with
the budget left. A covered position the scan writes again is updated by its new values minus those
deposited before, so the tracker keeps its own copy of the store, as much device memory again as the
store. When direct ptychography is slower than the frames it lags and deposits each position once,
at its newest frame. A dot next to the checkbox shows the weights' state and a dot next to the
channel list shows direct ptychography's, with the details on hover. The snapshot metadata carries
`direct_ptycho_state`, `direct_ptycho_weights_state`, `direct_ptycho_coverage`,
`direct_ptycho_age_s`, `direct_ptycho_rate_khz`, `direct_ptycho_sweep_s` and, while direct
ptychography yields to a busy branch, `direct_ptycho_share_scale`.

The method is the correlation route of quantem's `DirectPtychographyMontage`, ported to torch in
`live4d/algorithms/direct_ptycho/core.py`. The probe is built on the parallax geometry (the
rotation, the column flip, the disk centre, C10 and C12), so direct ptychography and parallax agree
in orientation by construction. Each bright-field pixel is normalized as quantem does, V = I/m − 1,
with m its mean over the frames held when the wipe starts. The patches hold only the band the output
grid can show, which on the binned Gd₂O₃ recording at ×2 makes a frame 3.8 times cheaper and changes
the image by 0.3%. The port matches quantem's correlation route to 2e-6 relative on identical
inputs, and quantem's own direct ptychography of the 2026-10-20 Gd₂O₃ recordings to a correlation of
0.999 away from the scan edges (EM_Realtime_Processing,
`sessions/2026-10-20_Gd2O3/analysis/obf_vs_quantem.py`).

Per frame, the correlation route correlates the frame with the probe for every sub-lattice of the
patch grid and keeps only the lags the patch holds. The FFT route that quantem and `obf-live` use
forms each sub-lattice's spectrum over the padded detector grid, transforms it back in full and
discards most of it, and it computes a second detector FFT that is the first one's conjugate
reflected (the values are real). Here a frame takes one detector FFT and two matrix products
(`_PatchProducts`). The first multiplies the transform's real and imaginary parts by weights that
combine the partial inverse transform with the probe operands, and the second completes the
partial inverse transform along the other axis. The result equals the FFT route to 2e-14 in
float64 and 1e-6 in float32. The lattice placement, used for X-ray data, keeps the FFT route.

`python -m live4d.parallax.scripts.bench_direct_ptycho` times the setup, the deposit rate, where a
batch's time goes and one readout. On an A40, for a 256² scan, the weights build in a single call
and the deposits run back to back:

| Detector | Upsampling | Weights | Deposit | Sweep of the scan | Readout | `obf-live` deposit |
| --- | --- | --- | --- | --- | --- | --- |
| binned 96² | ×2 | 0.8 s | 415 kHz (2.4 µs/frame) | 0.2 s | 1.4 ms | 131 kHz |
| unbinned 192² | ×2 | 1.6 s | 85 kHz (11.8 µs/frame) | 0.8 s | 1.5 ms | 32 kHz |
| binned 96² | ×4 | 1.5 s | 149 kHz (6.7 µs/frame) | 0.4 s | 5.2 ms | 68 kHz |
| unbinned 192² | ×4 | 4.0 s | 32 kHz (31 µs/frame) | 2.0 s | 5.0 ms | 20 kHz |

With the default share of 0.4, direct ptychography at ×2 therefore keeps up with the detector's 120
kHz binned and its 20 to 24 kHz unbinned. At ×4 it falls behind during a scan and covers the frames
held after it. While frames stream, its weights take their build time divided by the share, about 2
s binned at ×2 (four passes of a 256² scan at 120 kHz), before direct ptychography covers any frame.
A finite run's finish covers the frames held, and `precompute_direct_ptycho_weights` builds the
weights before direct ptychography is chosen, for example while focusing with parallax.

Live on two A40 hosts, daqsim streamed the binned Gd₂O₃ recording over ZMQ with the viewer open,
its weights switched on and direct ptychography chosen during the scan. At 50 kHz, at ×2 and at ×4,
no frame was dropped, the parallax branch kept the source's rate, and direct ptychography covered
the frames held within about 8 s of being chosen. Above 50 kHz one daqsim stream connection is the
limit, at about 57 thousand of these frames a second. A sender of our own on one socket, without
daqsim, ran the recording at 100 kHz at ×2 and ×4 and at 120 kHz at ×4, with direct ptychography on
and the viewer's server publishing. Every frame arrived at the sender's rate and direct ptychography
was live from the third pass, at 120 kHz with its share scaled to 0.625.

Direct ptychography looks grainier and flatter than phase-flipped parallax, though it shows the
lattice at least as well. It whitens the noise up to the band and transfers little at low
frequencies, and a low-pass of about 1.5 Å in the viewer suits it. Within a probe's width of the
scan edges direct ptychography differs from parallax, since its canvas does not wrap. It uses
parallax's bright-field pixels, so the soft edge of the aperture beyond the semiangle is left out.
Its probe is analytic, with no partial coherence. It has C10 and C12, and C21, C23 and C30 when
they are set.

### Higher-order aberrations

`c21`/`phi21` (axial coma), `c23`/`phi23` (threefold astigmatism) and `c30` (spherical
aberration) are corrected by direct ptychography only. Their units are Å for the magnitudes and
degrees for the angles, and the default is 0. Parallax stays quadratic: its shifts, image and
phase flip use C10 and C12 alone.

**`defocus` keeps its meaning.** It is the best quadratic fit, which the shifts measure and
parallax uses. With C30 that is the defocus on the axis plus b·C30. Here b = Σα⁴/Σα² over the
shift fit's bright-field groups, which is (2/3)·α² for a uniform disk out to α. Direct
ptychography's probe takes C10 = `defocus` − b·C30. Changing C30 therefore moves neither the
parallax image nor its focus.

**Scale.** At 200 kV and 30 mrad, one radian at the aperture's edge is about 444 Å of C21 or C23,
or 2 µm of C30. In a corrector's notation, A1 = C12, B2 = C21/3, A2 = C23 and C3 = C30
([corrector reports](#corrector-reports)).

**Quadratic by default.** Without `higher_orders` (the viewer's "higher orders" switch) the
viewer shows the quadratic sliders and autotune fits the shifts alone. With it, or once a value
is set, the viewer shows the higher orders' sliders; with it, autotune also fits them.

**In the viewer** (with `accumulate: latest`):
- C21 and C23 are each two Cartesian sliders, like C12: C21 (cos φ21, sin φ21) and
  C23 (cos 3φ23, sin 3φ23). C30 has one slider, in µm.
- They show with the "higher orders" switch or once one is set: nothing applied is hidden.
  Switching the higher orders off keeps the values set.
- Each slider spans three radians at the aperture's edge, or three times its value.
- A change to these alone leaves the parallax image as it is. Direct ptychography then rebuilds
  its weights, as after a C10 change.

**Measuring them:**
- `tools/calibrate` measures them offline (not with `--quadratic`). With a valid fit it writes
  them and `higher_orders: true`.
- Autotune measures them live with `higher_orders` ([the transfer fit](#the-transfer-fit)).

Both need a thin specimen. They work best in focus at a fine step; defocused coarse steps also
work on amorphous films, particles and thin crystals ([validation](VALIDATION.md)).

## Live aberration fitting (autotune)

With `accumulate: latest`, the frames the store holds are enough to measure the geometry.
Autotune does so every `autotune_every` seconds, with the method of the offline calibration
(`live4d.algorithms.parallax.calibration`):
1. It sums groups of bright-field pixels into virtual bright-field images.
2. It measures their relative shifts by cross-correlation.
3. It fits the 2×2 matrix of the shifts' dependence on the tilt, with the handedness fixed from
   the YAML.
4. It decomposes that matrix into C10, C12/φ12 and the rotation, with bootstrap errors.

The shifts come from the raw frames, so a fit is absolute: it does not depend on the geometry the
reconstruction uses.

| Key | Default | Effect |
| --- | --- | --- |
| `autotune` | `off` | `measure`: the snapshots carry the fit (the median of the last three valid fits ± its error, the rms residual, validity and age), shown beside the viewer's sliders. `follow`: a valid fit that moved past its threshold is also applied, through the same queue as the viewer's requests, and the sliders move to it. The viewer's "fit aberrations" and "apply fit" switches change it at run time. |
| `higher_orders` | `false` | Also run [the transfer fit](#the-transfer-fit) of C21, C23 and C30, and show their sliders. The viewer's "higher orders" switch changes it at run time. |
| `autotune_params` | all: `[c10, c12, rotation, c21, c23, c30]` | What `follow` may apply, of what is fitted (`c12` is C12 with φ12; `c21`, `c23` and `c30`, each with its angle, with `higher_orders`). |
| `autotune_every` | `2.0` | Seconds between the starts of two fits. |
| `autotune_rows` | `0` | `0`: fit the whole field. N: fit the N most recently written rows of one pass. It follows the microscope faster, but sees only that part of the field. |
| `autotune_share` | `0.25` | The share of the parallax branch's time the fit may take, as `direct_ptycho_share`. |

**Follow thresholds.** A fit is applied when it moves past one of these, from the geometry in
use:
- C10 by max(¼ λ/α², 2σ);
- the rotation by max(0.1°, 2σ);
- C12 by max(2 Å, 2σ);
- C21, C23 and C30 by max(0.2 rad at the aperture's edge, 2σ), after a valid transfer fit.

A fit more than four times a threshold from the median restarts the median: the microscope
changed. A geometry change by hand (a slider) turns `follow` back into `measure`.

**When a fit is not valid.** It is shown with its reasons and never applied. The reasons are:
- an rms residual above 0.5 scan px;
- a rotation known to no better than 1°;
- more than 30% of the groups without a correlation peak;
- no contrast in the images (daqsim's test images, a blank field);
- shifts below half a scan pixel at the disk edge (too near focus).

**Groups and region.** Groups grow until each collects about 10⁶ counts over the region, as in
the offline calibration, and at least 32 groups remain. Regions larger than 256² positions are
binned.

Like direct ptychography's tracker, autotune has no thread. The sink steps it after the batches, in
units of a few ms (a chunk of positions, one shift iteration, the fit), with its own share and
credit and the same load scaling. A step that runs past its budget is paid back from the next ones,
up to 0.1 s, so each follower keeps to its share on average. At most one of autotune and direct ptychography steps per batch,
autotune first. The service-mode tick steps both between scans. A fit of the whole binned 256² Gd₂O₃
field takes about 33 ms of work on an A40. Each application in `follow` re-renders the frames held
and restarts direct ptychography's coverage.

### The transfer fit

With `higher_orders`, each fit of a whole region (the field, or `autotune_rows`) also fits the
direct ptychography transfer of the frames it reads, as `tools/calibrate` does. Switching it on
or off at run time drops the fit under way, and the next starts at once; switching it off also
clears its values beside the sliders. That fit gives every aberration up to C30, with stated errors and a
validity of its own. On the first pass, fits of the rows held so far use the shifts alone: a
transfer fit there would be slow and, on a small field, biased by the scan's tapered edges.
- **Beside the sliders:** the median of the last three valid transfer fits ± its stated error,
  with the share of the signal the model explains.
- **When the shift fit is not valid** (in focus, most crystals) and the transfer fit is valid,
  the transfer fit also gives C10, C12 and the rotation. Its C10 is then the quadratic value
  C10 + b·C30, as the shifts would measure it, and the fit is marked "from the transfer fit".
- **When the transfer fit is not valid,** it changes nothing, so values set earlier survive
  focusing.
- **Applying C21, C23 or C30 alone** leaves the parallax image as it is and rebuilds direct
  ptychography's weights.
- **Cost**, on the binned 256² Gd₂O₃ field on an A40:
  - A fit that starts from the last one is about 0.4 s of work: 42 solves of 4–11 ms each.
  - One from scratch is about 2.3 s: some 220 solves, plus the first call's setup.
  - The first transfer fit in a process compiles its GPU kernels, so two of its units take
    0.4–0.6 s each. The first shift fit's first iteration also takes about 1 s.
  - At the default share (0.25) and 120 kHz, the first transfer fit came 5 s after the first
    shift fit, and later fits came every 2 s.
  - While direct ptychography builds its weights, both shares are scaled down and the first fit
    takes longer. A larger `autotune_share` fits faster.

## Corrector reports

In service mode, `corrector_reports` reports the aberrations of each complete scan in a probe
corrector's notation, with what to change. It measures and recommends; it never writes to the
corrector. The operator applies the changes, scans again, and the next report shows the result.

| Key | Default | Effect |
| --- | --- | --- |
| `corrector_reports` | `false` | At the end of each complete scan, fit its whole field (the shifts, then [the transfer fit](#the-transfer-fit)), whatever `autotune` and `higher_orders` are. Write `aberrations_scanNNN.json` and a line of `aberrations.jsonl` to `out_dir`. Needs `accumulate: latest`. |
| `corrector_response` | `""` | The corrector's measured response (`tools/corrector response`): the reports then recommend knob changes. Without it they give the aberration changes, in the scan's frame. |

**A report** holds:
- C1, A1, B2, A2 and C3 ± their stated errors, from the transfer fit:
  - C1 = C10, the defocus on the axis;
  - A1 = C12, B2 = C21/3 and A2 = C23, as x, y, magnitude and angle (the sliders' φ12, φ21,
    φ23, in the scan's frame);
  - all in nm, C3 = C30 in µm, each also as radians at the aperture's edge.
- The C10, C12 and rotation (`shifts`), beside these with their own verdict.
- The validity and its reasons. A report is valid when the transfer fit is.
- Its cost (`busy_s`, the fit's work; `latency_s`, from the scan's end to the report).
- The `recommendation`.

An incomplete scan is reported as not fitted, with the sink's account of what was missing.

**When the fit runs.**
- At the scan's end the tracker reads its frames from the store at once, so the next scan cannot
  mix in.
- Live, the fits run in autotune's share: between scans on the service tick, and during the next
  scan, before autotune's own fits.
- The last scan (`max_scans`), and any fit still waiting when the run stops, is fitted to the
  end before the run closes. Offline replays fit each report at once.
- At most two scans wait. A scan after them is reported as not fitted: the scans came faster
  than their fits.
- A report changes neither autotune's median nor follow. Reports run first, so between scans
  that come back to back autotune fits less often (15 fits instead of 68 over 55 scans at 120 kHz).
- **Cost**, on the binned 256² Gd₂O₃ field on an A40: about 0.36 s of work once warm, 2.5 s for
  the first. Reports came 0.5–5 s after their scans' ends at 120 kHz, with 440 MiB more GPU
  memory ([validation](VALIDATION.md)).

**Measuring the response.** The response is the aberrations' change per unit of each knob: its
scale, the turn of its axes from the scan's frame, and its cross-talk into the others. It is
measured, not assumed:
1. Choose step sizes: `python -m live4d.parallax.tools.corrector steps --semiangle 30 --energy
   200e3` gives about 1.5 rad at the edge. That is 1.3 nm of A1, 22 nm of B2, 67 nm of A2 and
   3 µm of C3 at 30 mrad and 200 kV.
2. Scan a baseline. Then scan once per knob, each stepped on its own and set back after. Both
   signs and a repeat make the errors honest.
3. List each scan's report and its knobs' offsets in a STEPS file:
   ```yaml
   - {report: out/aberrations_scan001.json, knobs: {}}
   - {report: out/aberrations_scan002.json, knobs: {A1x: 1.3}}
   - {report: out/aberrations_scan003.json, knobs: {A1y: 1.3}}
   ```
4. Run `python -m live4d.parallax.tools.corrector response steps.yaml --out response.json`.
   Each term is fitted by weighted least squares, a0 + R·k. The errors are scaled up by the
   reduced χ² where it exceeds 1, and invalid reports are left out.
5. The tool prints each knob's aberration and scale, its axis's angle, and the cross-talk above
   three errors.

Name each knob after its aberration (C1, A1x, B2y, A2x …), or the response decides which one it
is for. It takes, of the effects measured above three errors, the one with the most nm per unit.
Radians at the edge would mislead: there a B2 knob's small parasitic A1 and C1 often outweigh its
own B2.

**Recommendations** (with `corrector_response`, or `tools/corrector recommend REPORT
--response response.json`):
- **None** from a fit that is not valid.
- **None** when every aberration with a target is within max(`tolerance_rad`, 2σ) of it at the
  aperture's edge.
- **Targets:** A1, B2 and A2 → 0 by default; `--target C3=…` drives C3 too. The others are held
  where they are, except the free ones (C1 by default: the scans are defocused on purpose).
- **The step:** the knob changes whose predicted effect best matches the change wanted, in
  radians at the edge over the aberrations driven and held, times `gain` (0.5). They are then
  scaled down together until each knob is within its `max_step`. The report also gives the
  deviations predicted after the change, and the change in every aberration (cross-talk).
- **Knobs not used:**
  - a knob for a free aberration;
  - one whose effect is not measured above three errors;
  - any at all when the knobs' effects cannot be told apart (a condition number over 10³, with
    the knob columns normalized).
- **Without a response:** the aberration changes, `gain` × (target − value), each within its own
  limit. They are in the scan's frame; the corrector's may be turned from it.

The policy (`gain`, `tolerance_rad`, `max_step`, `targets`, `free`) is stored in the response
file. The `response` and `recommend` subcommands take it as flags.

**A loop**, at a defocus where both fits are valid (several depths of field on a thin specimen):
1. Read the report's knob changes.
2. Apply them on the corrector.
3. Scan again.
4. Stop when a report says "within tolerance".

In the tests, a simulated corrector converged from A1 6 nm, B2 30 nm and A2 60 nm within 10
scans. It had turned axes and cross-talk, and converged with a response measured with noise, one
30% off in scale and a corrector that is not linear. On simulated scans, with the response
measured by the report fit, a loop from 3.4, 2.0 and 0.9 rad at the edge came within tolerance
in five scans ([validation](VALIDATION.md)). No real corrector has been driven yet.

## Shadow-montage conventions

| Key | Default | Effect |
| --- | --- | --- |
| `phase_flip_polarity` | `phase` | `phase`: sign(sin χ), phase contrast positive. `bright_field`: its negative, scatterers dark as in the raw bright field and the shadow montage, for either sign of the defocus. Direct ptychography is shown with the same sign. |
| `phase_flip_keep_amplitude` | `null` | Where the flip's first lobe would invert the raw contrast (underfocus for `phase`, overfocus for `bright_field`), multiply it by −cos(πq²/2q_c²) up to q² = 2q_c². The amplitude-dominated low frequencies then keep their sign. `auto`: q_c = 1/√(4λ\|C10\|), where χ = π/4; or q_c in 1/Å. |
| `sync` | `null` | The montage's synchronization Ns: `upsampling` = Ns should be around 4-8 and \|C10\| = `scan_sampling` / (Ns·`angular_sampling`·10⁻³), so a detector pixel's shift is one output pixel. The sign comes from `defocus`, and the values are set once at the first series; the sliders move C10 freely after. |
| `render_bin` | `1` | Average the live channels and saved images (direct ptychography included) over B×B output pixels, after the filters to improve contrast and fit the display resolution. The metadata's `sampling_A` and `complete_rows` follow. B must divide the output grid. |

With `sync`, `normalize: true` and `dc_correct: false`, the image is the shadow montage's
count-averaged tiling (`tests/parallax/test_shadow_montage.py` holds a port of its code as the
oracle). [Getting started](GETTING_STARTED.md#for-shadow-montage-users) has the mapping.

For an ARINA, the [orientation presets](#arina-orientation-presets) give `flip_cols` and the
rotation's twin.

## At the microscope

[Getting started](GETTING_STARTED.md#setting-up-the-detector) describes the detector's setup
(stream, trigger modes, arm → scan → disarm) and the commissioning that measures the values
below.

On the computer the ARINA's DCU streams to, build the `parallax` target for its GPU, for example
`CUDA_ARCHITECTURES=90` for an H100 or H200, 89 for Ada, 86 for an A40 and 121 for a DGX Spark:

```bash
git clone https://github.com/electronmicroscopy/live4d && cd live4d
docker build -f docker/Dockerfile.holoscan --target parallax \
  --build-arg CUDA_ARCHITECTURES=90 -t live4d:parallax .
```

The DCU's stream must be enabled, with format `cbor` and compression `bslz4`. 
Use after detector initialization:
```bash
python -m live4d.parallax.tools.detector_setup apply --ip <DCU IP> --binned --scan 1024 1024 --trigger-mode 'ext'
```

Write `pipeline.yaml` with the DCU's Stream2 endpoint, the scan and the acquisition's own values. The
values below are the 2026-10-20 Gd₂O₃ session's calibration, to show the keys, not defaults.

```yaml
transport: zmq
batch_size: 512
execute:
  mode: service            # one graph across scans; Ctrl-C saves and stops
scan:
  width: 256
  height: 256
zmq:
  endpoint: tcp://DCU_ADDRESS:31001
parallax:
  enabled: true
  energy: 200000           # eV
  semiangle: 30            # mrad
  angular_sampling: 1.066  # mrad per pixel, binned 2x2
  scan_sampling: 1.9766    # Å
  defocus: -281            # Å
  rotation: 4.78           # degrees
  center: [47.86, 48.41]
  flip_cols: true
  c12: 17
  phi12: -7.1
  upsampling: 2
  accumulate: latest       # needed for direct ptychography
  precompute_direct_ptycho_weights: true   # direct ptychography's weights ready before it is chosen
  compute_direct_ptycho: false       # true: reconstruct it from the start, without the viewer
  viewer_port: 8050
  out_dir: /data
```

```bash
docker run --rm --gpus all --network host --ulimit memlock=-1:-1 --ulimit stack=33554432 \
  -v "$PWD/pipeline.yaml:/etc/live4d.yaml:ro" -v "$PWD/out:/data" \
  live4d:parallax --config /etc/live4d.yaml
```

Arm the detector after `[holoscan] ready`. The viewer is at `http://127.0.0.1:8050` on that
computer, or on another through `ssh -L 8050:127.0.0.1:8050 that-computer`. One ZMQ connection
carried about 55 thousand real binned frames a second from daqsim (see
[the validation records](VALIDATION.md)), and the DCU also paces each connection, so faster scans
lose frames at the source until the receiver takes several connections. RDMA
(`holoscan_pipeline/config/rdma.yaml`, with `--device /dev/infiniband` added to `docker run`)
avoids that limit.

## Migrate an existing acquisition

Keep the original `site.flags` and recordings. Convert explicitly into a new YAML file:

```bash
python -m live4d.parallax.tools.migrate_flags --flags site.flags --output pipeline.yaml
```

This accepts the existing physics, readout, orientation and accumulation flags, maps
`--scan NY NX` to shared scan height/width, and preserves explicit angular sampling.
It does not guess missing acquisition values or overwrite existing YAML. Edit the new
file to add the transport endpoint/device and desired viewer settings. `--binned` is
replaced by START geometry; its explicitly supplied angular sampling is preserved.
The old multi-connection and scheduler flags have been removed.

Replace the previous Docker command that invoked the standalone runner with:

```bash
docker run --rm --gpus all --network host \
  -v "$PWD/pipeline.yaml:/etc/live4d.yaml:ro" \
  -v "$PWD/out:/data" live4d:parallax --config /etc/live4d.yaml
```

Set `parallax.out_dir: /data` to retain results. RDMA additionally requires the verbs
device, memlock limit, and shared RDMA YAML settings described in the
[pipeline guide](../holoscan_basic_ingest.md). No detector settings are changed by Live4D.
Single-connection performance must be measured on the target machine.

## Offline replay

```bash
pip install -e './holoscan_pipeline[parallax,dev]'
python -m live4d.parallax.offline --config pipeline.yaml --source capture.dstream --device cpu
python -m live4d.parallax.offline --config pipeline.yaml --source frames.npy --device mps
```

Offline replay imports no Holoscan and uses the same YAML, numerical implementation,
sink, tuning and viewer. Offline `.dstream` replay accepts the uint16/uint32 dtype announced by START;
live HSDK5 ingest remains uint16. `.dstream` files preserve consecutive acquisitions; `.npy`
arrays provide one series in raster order. `--source-rate` optionally paces replay.
When enabled, the viewer stays available after replay until Ctrl-C. Tools, examples,
and benchmarks are modules under `live4d.parallax.tools`, `.examples`, and `.scripts`;
see the generated [CLI reference](CLI.md).

Run correctness tests with `python -m pytest holoscan_pipeline/tests/parallax` and
shared live tests with `python -m pytest holoscan_pipeline/tests dectris/tests` inside
the appropriate image. Live tests require CUDA and native bindings. A stress result
must record completed processing, loss/completeness, backlog and memory, detector
binning/geometry, actual sender rate, and drain; a configured 120,000 fps alone is
insufficient evidence. See [validation results](VALIDATION.md).
