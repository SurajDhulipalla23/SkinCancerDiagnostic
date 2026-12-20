"""Scan waveforms, image reconstruction, and acquisition against a simulated DAQ."""

from types import SimpleNamespace

import numpy as np
import pytest

from scanner import ScanConfig, acquire_frame, raster_waveform, reconstruct_image, scan_only

nidaqmx = pytest.importorskip("nidaqmx")
from nidaqmx.constants import AcquisitionType  # noqa: E402

SMALL = ScanConfig(lines=12, points_per_line=16, flyback_points=4, pixel_rate=5000.0)


def scene(x, y):
    """What the detector reads when the galvos point at (x, y) volts."""
    return np.sin(0.7 * x) + 0.1 * y


class Bench:
    """A DAQ card on a bench: the galvo output is looped through `scene` into the detector."""

    def __init__(self):
        self.events, self.galvo, self.detector, self.captured = [], None, None, None

    def clock_out(self):
        if self.detector is None or not self.detector.started:
            return  # the start trigger fired with no detector armed
        x, y = self.galvo.buffer
        # The ADC samples on the edge that issues update i, so it sees position i-1.
        # Before the first update the mirrors rest at 0 V.
        seen_x, seen_y = np.concatenate([[0.0], x[:-1]]), np.concatenate([[0.0], y[:-1]])
        self.captured = scene(seen_x, seen_y)


def fake_task_class(bench: Bench):
    class FakeTask:
        def __init__(self):
            self.kind, self.started, self.buffer = None, False, None
            self.clock = {}
            self.trigger_source = None
            self.ao_channels = SimpleNamespace(add_ao_voltage_chan=self._add_ao)
            self.ai_channels = SimpleNamespace(add_ai_voltage_chan=self._add_ai)
            self.timing = SimpleNamespace(cfg_samp_clk_timing=self._clock)
            self.triggers = SimpleNamespace(
                start_trigger=SimpleNamespace(cfg_dig_edge_start_trig=self._trigger)
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _add_ao(self, channels, min_val, max_val):
            self.kind, self.limits, bench.galvo = "galvo", (min_val, max_val), self

        def _add_ai(self, channels):
            self.kind, bench.detector = "detector", self

        def _clock(self, rate, source="", sample_mode=None, samps_per_chan=1000):
            self.clock = dict(rate=rate, source=source, sample_mode=sample_mode, samps_per_chan=samps_per_chan)

        def _trigger(self, source):
            self.trigger_source = source

        def write(self, data, auto_start=True, timeout=10.0):
            assert auto_start is False, "the frame must be buffered, then started by the clock"
            data = np.asarray(data)
            assert data.min() >= self.limits[0] and data.max() <= self.limits[1]
            self.buffer = data

        def start(self):
            self.started = True
            bench.events.append(f"start {self.kind}")
            if self.kind == "galvo":
                bench.clock_out()

        def read(self, number_of_samples_per_channel, timeout=10.0):
            if self.kind == "detector" and bench.galvo is not None:
                if bench.captured is None:
                    raise TimeoutError("detector was not armed when the galvo task started")
                return list(bench.captured[:number_of_samples_per_channel])
            return list(np.arange(number_of_samples_per_channel, dtype=float))  # free-running detector

        def wait_until_done(self, timeout=10.0):
            bench.events.append(f"done {self.kind}")

    return FakeTask


@pytest.fixture
def bench(monkeypatch):
    b = Bench()
    monkeypatch.setattr(nidaqmx, "Task", fake_task_class(b))
    return b


def test_waveform_covers_the_field_and_never_jumps():
    cfg = SMALL
    x, y = raster_waveform(cfg)
    lo, hi = cfg.volt_range
    assert x.shape == y.shape == (cfg.total_samples,)
    assert x.min() == lo and x.max() == hi and y.min() == lo and y.max() == hi

    xs = x.reshape(cfg.lines, cfg.samples_per_line)
    ys = y.reshape(cfg.lines, cfg.samples_per_line)
    assert np.allclose(xs[:, : cfg.points_per_line], np.linspace(lo, hi, cfg.points_per_line))
    assert np.allclose(ys[:, : cfg.points_per_line], np.linspace(lo, hi, cfg.lines)[:, None])

    # Flyback is spread over its samples: no single step is a full-field jump,
    # including the wrap from the end of one frame to the start of the next.
    biggest = lambda v: np.abs(np.diff(np.concatenate([v, v[:1]]))).max()
    assert biggest(x) <= (hi - lo) / (cfg.flyback_points + 1) + 1e-9
    assert biggest(y) <= (hi - lo) / (cfg.flyback_points + 1) + 1e-9


def test_reconstruct_drops_flyback_and_applies_the_delay():
    cfg = ScanConfig(lines=3, points_per_line=4, flyback_points=2, pixel_delay=0)
    samples = np.arange(cfg.total_samples, dtype=float)
    assert reconstruct_image(samples, cfg).tolist() == [[0, 1, 2, 3], [6, 7, 8, 9], [12, 13, 14, 15]]

    delayed = ScanConfig(lines=3, points_per_line=4, flyback_points=2, pixel_delay=1)
    assert reconstruct_image(samples, delayed).tolist() == [[1, 2, 3, 4], [7, 8, 9, 10], [13, 14, 15, 16]]

    with pytest.raises(ValueError, match="expected 18 samples"):
        reconstruct_image(samples[:-1], cfg)


def test_acquire_frame_is_clocked_and_triggered_by_the_galvo_task(bench):
    cfg = SMALL
    image = acquire_frame(cfg)

    lo, hi = cfg.volt_range
    gx, gy = np.meshgrid(np.linspace(lo, hi, cfg.points_per_line), np.linspace(lo, hi, cfg.lines))
    assert image.shape == (cfg.lines, cfg.points_per_line)
    assert np.allclose(image, scene(gx, gy))  # every pixel is the reading at its commanded position

    assert bench.events[:2] == ["start detector", "start galvo"]  # detector armed first
    assert bench.detector.clock["source"] == "/DaqDevice/ao/SampleClock"
    assert bench.detector.trigger_source == "/DaqDevice/ao/StartTrigger"
    for task in (bench.galvo, bench.detector):
        assert task.clock["sample_mode"] == AcquisitionType.FINITE
        assert task.clock["samps_per_chan"] == cfg.total_samples
        assert task.clock["rate"] == cfg.pixel_rate


def test_without_the_one_sample_delay_the_image_is_shifted(bench):
    cfg = ScanConfig(lines=12, points_per_line=16, flyback_points=4, pixel_rate=5000.0, pixel_delay=0)
    image = acquire_frame(cfg)
    lo, hi = cfg.volt_range
    gx, gy = np.meshgrid(np.linspace(lo, hi, cfg.points_per_line), np.linspace(lo, hi, cfg.lines))
    assert not np.allclose(image, scene(gx, gy))
    assert np.allclose(image[:, 1:], scene(gx, gy)[:, :-1])  # each pixel shows its left neighbour


def test_scan_only_buffers_a_hardware_timed_frame(bench):
    scan_only(SMALL)
    assert bench.galvo.buffer.shape == (2, SMALL.total_samples)
    assert bench.galvo.clock["sample_mode"] == AcquisitionType.FINITE
    assert bench.events == ["start galvo", "done galvo"]


def test_detector_script_keeps_the_line_and_discards_flyback(bench, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import Detector

    shown = {}
    monkeypatch.setattr(plt, "imshow", lambda image, **kw: shown.setdefault("image", image))
    monkeypatch.setattr(plt, "colorbar", lambda *a, **kw: None)
    monkeypatch.setattr(plt, "show", lambda *a, **kw: None)
    Detector.main()
    assert shown["image"].shape == (Detector.num_lines, Detector.num_samples_per_line)
    assert shown["image"][0].tolist() == list(range(Detector.num_samples_per_line))
