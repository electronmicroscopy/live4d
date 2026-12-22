"""Configuration tests for transport selection and independent batch settings."""
from pathlib import Path
import pytest
from live4d.config import PipelineConfig, load_config


def test_defaults_and_transport_batch_settings():
    config = PipelineConfig(batch_size=17, rdma=dict(max_batch=3))
    assert config.batch_size == 17 and config.rdma["max_batch"] == 3
    assert config.execute["mode"] == "finite"
    assert config.execute["max_scans"] == 0


def test_writer_defaults_to_disabled_one_million_images_per_file():
    config = PipelineConfig()
    assert config.writer == dict(enabled=False, output_dir="/data", name_pattern="series_$id",
                                 format="nxmx", images_per_file=1000000, staging_batches=4)
    assert PipelineConfig(writer=dict(format="em")).writer["format"] == "em"
    config = PipelineConfig(writer=dict(enabled=True, output_dir="/out", images_per_file=7))
    assert config.writer["enabled"] and config.writer["images_per_file"] == 7
    assert config.writer["name_pattern"] == "series_$id"
    assert PipelineConfig(writer=dict(name_pattern="run42/scan_$id")).writer["name_pattern"] == "run42/scan_$id"


def test_encoder_defaults_to_disabled_keeping_one_series():
    assert PipelineConfig().encoder == dict(enabled=False, keep=1)


def test_frame_average_defaults_and_settings():
    assert PipelineConfig().frame_average == dict(
        enabled=False, window_s=0.1, live_every=0.1, viewer_port=8050,
        viewer_host="127.0.0.1", out_dir="out", live_endpoint="")
    config = PipelineConfig(frame_average=dict(
        enabled=True, window_s=0.2, live_every=0.05, viewer_port=0, out_dir="/out"))
    assert config.frame_average["enabled"]
    assert config.frame_average["window_s"] == 0.2
    assert config.frame_average["live_every"] == 0.05
    assert config.frame_average["out_dir"] == "/out"


def test_frame_average_yaml_settings_load(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "frame_average:\n"
        "  enabled: true\n"
        "  window_s: 0.1\n"
        "  live_every: 0.1\n"
        "  viewer_port: 8050\n"
        "  viewer_host: 127.0.0.1\n"
        "  out_dir: /out\n"
        "  live_endpoint: ''\n",
        encoding="utf-8")

    config = load_config(path)

    assert config.frame_average == dict(
        enabled=True, window_s=0.1, live_every=0.1, viewer_port=8050,
        viewer_host="127.0.0.1", out_dir="/out", live_endpoint="")


def test_detector_radius_accepts_192_pixel_extent():
    PipelineConfig(detector=dict(bf_radius=136, adf_inner=24, adf_outer=136))
    with pytest.raises(ValueError):
        PipelineConfig(detector=dict(bf_radius=137, adf_inner=24, adf_outer=136))


@pytest.mark.parametrize("values", [dict(batch_size=0), dict(batch_size=1001), dict(batch_size=True),
    dict(queue_depth=17), dict(transport="udp"), dict(transport="rdma"),
    dict(rdma=dict(max_batch=0)), dict(rdma=dict(ring_memory="host")),
    dict(scan=dict(width=0)), dict(execute=dict(mode="unknown")),
    dict(execute=dict(max_scans=-1)), dict(execute=dict(max_scans=True)),
    dict(execute=dict(max_scans=1.5)), dict(execute=dict(max_scans=2)),
    dict(zmq=dict(extra=1)),
    dict(writer=dict(enabled=1)), dict(writer=dict(output_dir="")),
    dict(writer=dict(name_pattern="/abs/series_$id")), dict(writer=dict(name_pattern="../up_$id")),
    dict(writer=dict(name_pattern="runs/../../up")), dict(writer=dict(name_pattern="runs/")),
    dict(writer=dict(images_per_file=0)), dict(writer=dict(format="EM")),
    dict(writer=dict(images_per_file=True)), dict(writer=dict(staging_batches=1)),
    dict(writer=dict(compression="lz4")), dict(encoder=dict(enabled=1)), dict(encoder=dict(keep=-1)),
    dict(encoder=dict(keep=True)), dict(encoder=dict(chunk=4096)),
    dict(frame_average=dict(enabled=1)), dict(frame_average=dict(window_s=0)),
    dict(frame_average=dict(live_every=float("nan"))),
    dict(frame_average=dict(viewer_port=65536)), dict(frame_average=dict(out_dir="")),
    dict(frame_average=dict(live_endpoint=1))])
def test_rejects_invalid_settings(values):
    with pytest.raises(ValueError):
        PipelineConfig(**values)


def test_shipped_configs():
    root = Path(__file__).resolve().parents[1] / "config"
    assert load_config(root / "basic_ingest.yaml").transport == "zmq"
    assert load_config(root / "rdma.yaml").transport == "rdma"
    buffle = load_config(root / "buffle_rdma.yaml")
    assert buffle.transport == "rdma" and buffle.execute["mode"] == "service"
    assert buffle.scan == dict(width=1000, height=1000)


def test_service_max_scans_setting():
    config = PipelineConfig(execute=dict(mode="service", max_scans=3))
    assert config.execute == dict(mode="service", seconds=0.0, max_scans=3)


PARALLAX_PHYSICS = dict(energy=200000, semiangle=30, angular_sampling=1.066,
                        scan_sampling=1.98, defocus=-300, rotation=3.75)


def test_parallax_optional_and_requires_explicit_physics():
    assert PipelineConfig().parallax["enabled"] is False
    for missing in PARALLAX_PHYSICS:
        values = dict(PARALLAX_PHYSICS)
        del values[missing]
        with pytest.raises(ValueError, match=missing):
            PipelineConfig(parallax=dict(enabled=True, **values))
    config = PipelineConfig(parallax=dict(enabled=True, **PARALLAX_PHYSICS))
    assert config.parallax["angular_sampling"] == 1.066


@pytest.mark.parametrize("bad", [dict(energy=float("nan")), dict(rotation=float("inf")),
    dict(scan_sampling=0), dict(accumulate="bad"), dict(upsampling=True),
    dict(viewer_port=70000), dict(center=[1]), dict(unrecognized=2),
    dict(pass_average=.3), dict(save_passes=True), dict(enabled=1),
    dict(compute_direct_ptycho=True), dict(precompute_direct_ptycho_weights=True, accumulate="swap"),
    dict(compute_direct_ptycho=1, accumulate="latest"),
    dict(direct_ptycho_share=0, accumulate="latest"),
    dict(direct_ptycho_share=1.5, accumulate="latest"),
    dict(direct_ptycho_share=float("nan"), accumulate="latest"),
    dict(compute_obf=True), dict(obf_share=0.3, direct_ptycho_share=0.3, accumulate="latest"),
    dict(c21=float("nan")), dict(phi23="10"), dict(c30=float("inf")),
    dict(autotune_params=["c10", "c40"]), dict(autotune_params=[]), dict(higher_orders=1),
    dict(higher_orders="yes"), dict(corrector_reports=True), dict(corrector_reports="yes",
                                                                 accumulate="latest"),
    dict(corrector_response="response.json", accumulate="latest"),
    dict(corrector_reports=True, corrector_response=1, accumulate="latest")])
def test_parallax_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        PipelineConfig(parallax=dict(PARALLAX_PHYSICS, **bad))


def test_parallax_direct_ptycho_settings():
    defaults = PipelineConfig(parallax=dict(enabled=True, **PARALLAX_PHYSICS)).parallax
    assert not defaults["compute_direct_ptycho"]
    assert not defaults["precompute_direct_ptycho_weights"]
    config = PipelineConfig(parallax=dict(
        enabled=True, accumulate="latest", compute_direct_ptycho=True,
        precompute_direct_ptycho_weights=True, direct_ptycho_share=0.25, **PARALLAX_PHYSICS))
    assert config.parallax["compute_direct_ptycho"]
    assert config.parallax["direct_ptycho_share"] == 0.25


def test_parallax_higher_order_settings():
    """C21, C23 and C30 (Å, the angles in degrees), direct ptychography's alone. By default the
    fit is quadratic (`higher_orders` off) and follow applies whatever is fitted."""
    defaults = PipelineConfig(parallax=dict(enabled=True, **PARALLAX_PHYSICS)).parallax
    assert all(defaults[key] is None for key in ("c21", "phi21", "c23", "phi23", "c30"))
    assert defaults["higher_orders"] is False
    assert tuple(defaults["autotune_params"]) == ("c10", "c12", "rotation", "c21", "c23", "c30")
    config = PipelineConfig(parallax=dict(
        enabled=True, accumulate="latest", c21=700, phi21=-30.5, c23=350.0, phi23=12, c30=6.5e4,
        higher_orders=True, autotune="follow", autotune_params=["c10", "c21"],
        **PARALLAX_PHYSICS)).parallax
    assert config["c21"] == 700 and config["phi23"] == 12 and config["c30"] == 6.5e4
    assert config["higher_orders"] and list(config["autotune_params"]) == ["c10", "c21"]


def test_parallax_corrector_report_settings():
    """Off by default; with accumulate latest, and a response only with the reports."""
    defaults = PipelineConfig(parallax=dict(enabled=True, **PARALLAX_PHYSICS)).parallax
    assert defaults["corrector_reports"] is False and defaults["corrector_response"] == ""
    config = PipelineConfig(parallax=dict(
        enabled=True, accumulate="latest", corrector_reports=True,
        corrector_response="session/response.json", **PARALLAX_PHYSICS)).parallax
    assert config["corrector_reports"] and config["corrector_response"] == "session/response.json"


def test_the_old_obf_names_still_load_with_a_message(capsys):
    """Session configs and commands from before the rename keep working: the settings and flags
    `compute_obf`, `precompute_obf_weights` and `obf_share` become the `direct_ptycho` ones."""
    from live4d.parallax.settings import rename_flags
    new = dict(compute_direct_ptycho=True, precompute_direct_ptycho_weights=True,
               direct_ptycho_share=0.25)
    base = dict(enabled=True, accumulate="latest", **PARALLAX_PHYSICS)
    expected = PipelineConfig(parallax=base | new).parallax
    assert capsys.readouterr().out == ""
    old = dict(compute_obf=True, precompute_obf_weights=True, obf_share=0.25)
    assert PipelineConfig(parallax=base | old).parallax == expected
    assert capsys.readouterr().out.count("deprecated") == 3
    argv = ["--compute-obf", "--obf-share", "0.25", "--precompute-obf-weights", "--c12=3"]
    assert rename_flags(argv) == ["--compute-direct-ptycho", "--direct-ptycho-share", "0.25",
                                  "--precompute-direct-ptycho-weights", "--c12=3"]
    assert rename_flags(["--obf-share=0.3"]) == ["--direct-ptycho-share=0.3"]


def test_frame_average_and_parallax_viewers_reject_port_conflict():
    with pytest.raises(ValueError, match="need different ports"):
        PipelineConfig(frame_average=dict(enabled=True),
                       parallax=dict(enabled=True, viewer_port=8050, **PARALLAX_PHYSICS))
