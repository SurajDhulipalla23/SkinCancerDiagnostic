"""Raster scanning for the confocal microscope: galvo waveforms and synchronised acquisition.

The galvo output and the detector input run off one hardware sample clock and
one start trigger, so detector sample i is always taken at galvo position i.
Timing comes from the DAQ card, not from how fast a Python loop runs.

The waveform and image functions are plain NumPy and run without hardware.
`acquire_frame` and `scan_only` need NI-DAQmx and a device with hardware-timed
analog output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScanConfig:
    device: str = "DaqDevice"
    lines: int = 400
    points_per_line: int = 400
    flyback_points: int = 20
    # 2.5 degrees per volt. +/-8.23 V is +/-20.6 degrees, which fills 90% of the
    # 25 mm lens at 32 mm.
    volt_range: tuple[float, float] = (-8.23, 8.23)
    pixel_rate: float = 1000.0  # galvo updates and detector samples per second
    # Detector samples between commanding a position and reading it. The ADC
    # samples on the same clock edge that issues the next galvo update, so the
    # reading at edge i+1 belongs to position i. Raise this to absorb galvo lag;
    # calibrate it on a target with a sharp edge.
    pixel_delay: int = 1

    @property
    def samples_per_line(self) -> int:
        return self.points_per_line + self.flyback_points

    @property
    def total_samples(self) -> int:
        return self.lines * self.samples_per_line

    @property
    def frame_seconds(self) -> float:
        return self.total_samples / self.pixel_rate


def raster_waveform(cfg: ScanConfig = ScanConfig()) -> np.ndarray:
    """Galvo voltages for one frame, shape (2, total_samples): row 0 is x, row 1 is y.

    Each line sweeps x across the field while y holds, then flies back: x returns
    and y steps to the next line over `flyback_points` samples. The last flyback
    returns y to the first line, so a frame ends where the next one begins.
    """
    lo, hi = cfg.volt_range
    sweep = np.linspace(lo, hi, cfg.points_per_line)
    y_lines = np.linspace(lo, hi, cfg.lines)
    y_next = np.roll(y_lines, -1)
    ramp = np.linspace(0.0, 1.0, cfg.flyback_points + 2)[1:-1]  # strictly between the two ends

    x_line = np.concatenate([sweep, hi + (lo - hi) * ramp])
    x = np.tile(x_line, cfg.lines)
    y = np.concatenate(
        [np.concatenate([np.full(cfg.points_per_line, a), a + (b - a) * ramp]) for a, b in zip(y_lines, y_next)]
    )
    return np.stack([x, y])


def reconstruct_image(samples, cfg: ScanConfig = ScanConfig()) -> np.ndarray:
    """Turn one frame of detector samples into a (lines, points_per_line) image.

    Shifts by `pixel_delay`, then drops the samples taken during flyback.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (cfg.total_samples,):
        raise ValueError(f"expected {cfg.total_samples} samples, got shape {samples.shape}")
    d = cfg.pixel_delay
    if d:
        samples = np.concatenate([samples[d:], np.full(d, samples[-1])])
    return samples.reshape(cfg.lines, cfg.samples_per_line)[:, : cfg.points_per_line]


def acquire_frame(cfg: ScanConfig = ScanConfig()) -> np.ndarray:
    """Scan one frame and return the image.

    The detector task takes its sample clock and its start trigger from the
    galvo task. It is started first, which only arms it; it begins sampling on
    the same clock edge as the first galvo update.
    """
    import nidaqmx
    from nidaqmx.constants import AcquisitionType

    waveform = raster_waveform(cfg)
    n = cfg.total_samples
    timeout = cfg.frame_seconds + 10.0
    lo, hi = cfg.volt_range

    with nidaqmx.Task() as galvo, nidaqmx.Task() as detector:
        galvo.ao_channels.add_ao_voltage_chan(f"{cfg.device}/ao0,{cfg.device}/ao1", min_val=lo, max_val=hi)
        galvo.timing.cfg_samp_clk_timing(cfg.pixel_rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)

        detector.ai_channels.add_ai_voltage_chan(f"{cfg.device}/ai0")
        detector.timing.cfg_samp_clk_timing(
            cfg.pixel_rate,
            source=f"/{cfg.device}/ao/SampleClock",
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=n,
        )
        detector.triggers.start_trigger.cfg_dig_edge_start_trig(f"/{cfg.device}/ao/StartTrigger")

        galvo.write(waveform, auto_start=False)
        detector.start()
        galvo.start()
        samples = detector.read(number_of_samples_per_channel=n, timeout=timeout)
        galvo.wait_until_done(timeout=timeout)

    return reconstruct_image(samples, cfg)


def scan_only(cfg: ScanConfig = ScanConfig()) -> None:
    """Drive the galvos through one hardware-timed frame without reading the detector."""
    import nidaqmx
    from nidaqmx.constants import AcquisitionType

    lo, hi = cfg.volt_range
    with nidaqmx.Task() as galvo:
        galvo.ao_channels.add_ao_voltage_chan(f"{cfg.device}/ao0,{cfg.device}/ao1", min_val=lo, max_val=hi)
        galvo.timing.cfg_samp_clk_timing(
            cfg.pixel_rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=cfg.total_samples
        )
        galvo.write(raster_waveform(cfg), auto_start=False)
        galvo.start()
        galvo.wait_until_done(timeout=cfg.frame_seconds + 10.0)
