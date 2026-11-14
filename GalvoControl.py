"""Drive the galvos through one raster frame, without reading the detector.

Useful for checking the scan pattern and alignment. The whole frame is written
to the DAQ buffer and clocked out by hardware. For imaging, run
synchronized_galvo_detector.py instead.
"""

import nidaqmx

from scanner import ScanConfig, scan_only


def main() -> None:
    cfg = ScanConfig()
    print(f"Scanning {cfg.lines} lines, about {cfg.frame_seconds:.0f} s")
    try:
        scan_only(cfg)
    except nidaqmx.DaqError as e:
        raise SystemExit(f"DAQ error: {e}")


if __name__ == "__main__":
    main()
