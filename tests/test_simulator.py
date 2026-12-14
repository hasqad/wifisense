import numpy as np
import pytest

from wifisense import CSIRecording, SimConfig, simulate
from wifisense.cli import main


def cfg(**kw):
    base = dict(duration=30.0, sample_rate=50.0, seed=1)
    base.update(kw)
    return SimConfig(**base)


@pytest.mark.parametrize("scenario", ["empty", "walking", "breathing", "enter_and_sit"])
def test_shapes(scenario):
    rec = simulate(scenario, cfg())
    assert rec.csi.shape == (1500, 52)
    assert rec.csi.dtype == np.complex64
    assert rec.sample_rate == pytest.approx(50.0)
    assert rec.meta["scenario"] == scenario


def test_seed_is_reproducible():
    a = simulate("walking", cfg())
    b = simulate("walking", cfg())
    np.testing.assert_array_equal(a.csi, b.csi)


def test_unknown_scenario():
    with pytest.raises(ValueError):
        simulate("dancing", cfg())


def _motion_energy(rec):
    # without impairments, amplitude variance over time is a simple motion measure
    return rec.amplitude.std(axis=0).mean()


def test_walking_moves_the_channel_more_than_empty():
    kw = dict(hardware_impairments=False)
    empty = _motion_energy(simulate("empty", cfg(**kw)))
    breathing = _motion_energy(simulate("breathing", cfg(**kw)))
    walking = _motion_energy(simulate("walking", cfg(**kw)))
    assert empty < breathing < walking


def test_breathing_rate_is_visible_in_spectrum():
    rec = simulate("breathing", cfg(duration=60.0, breathing_bpm=18.0, hardware_impairments=False))
    amp = rec.amplitude - rec.amplitude.mean(axis=0)
    spec = np.abs(np.fft.rfft(amp, axis=0)).sum(axis=1)
    freqs = np.fft.rfftfreq(rec.n_frames, 1 / rec.sample_rate)
    band = (freqs > 0.1) & (freqs < 0.7)
    peak_bpm = freqs[band][np.argmax(spec[band])] * 60
    assert peak_bpm == pytest.approx(18.0, abs=2.0)


def test_enter_and_sit_segments_cover_duration():
    rec = simulate("enter_and_sit", cfg())
    segs = rec.meta["segments"]
    assert [s["state"] for s in segs] == ["empty", "walking", "breathing"]
    assert segs[0]["start"] == 0.0 and segs[-1]["end"] == 30.0


def test_save_and_load_roundtrip(tmp_path):
    rec = simulate("breathing", cfg())
    path = rec.save(tmp_path / "rec.npz")
    back = CSIRecording.load(path)
    np.testing.assert_array_equal(back.csi, rec.csi)
    np.testing.assert_allclose(back.timestamps, rec.timestamps)
    assert back.meta["scenario"] == "breathing"


def test_cli_simulate_info_plot(tmp_path, capsys):
    out = tmp_path / "x.npz"
    assert main(["simulate", "--scenario", "walking", "--duration", "5", "--seed", "3", "--out", str(out)]) == 0
    assert main(["info", str(out)]) == 0
    assert "walking" in capsys.readouterr().out
    pytest.importorskip("matplotlib")
    assert main(["plot", str(out), "--out", str(tmp_path / "x.png")]) == 0
    assert (tmp_path / "x.png").exists()
