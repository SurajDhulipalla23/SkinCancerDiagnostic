"""Acquire one confocal frame with the galvos and detector hardware-synchronised."""

import matplotlib.pyplot as plt
import nidaqmx

from scanner import ScanConfig, acquire_frame


def main() -> None:
    cfg = ScanConfig()
    print(f"Scanning {cfg.lines} x {cfg.points_per_line} pixels, about {cfg.frame_seconds:.0f} s")
    try:
        image = acquire_frame(cfg)
    except nidaqmx.DaqError as e:
        raise SystemExit(f"DAQ error: {e}")

    plt.imshow(image, cmap="gray")
    plt.colorbar()
    plt.show()


if __name__ == "__main__":
    main()
