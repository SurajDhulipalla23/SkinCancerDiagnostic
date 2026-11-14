"""Read the detector alone, line by line, and show the result as an image.

This is NOT synchronised with the galvos: it is for checking the detector and
its signal level. For imaging, run synchronized_galvo_detector.py, which clocks
the detector from the galvo output.
"""

import matplotlib.pyplot as plt
import nidaqmx
import numpy as np
from nidaqmx.constants import AcquisitionType

scan_rate = 100000  # Hz
num_samples_per_line = 400
num_lines = 400
flyback = 20
total_samples = num_samples_per_line + flyback  # one line plus its flyback


def main() -> None:
    image_data = np.zeros((num_lines, num_samples_per_line))

    with nidaqmx.Task() as task:
        task.ai_channels.add_ai_voltage_chan("DaqDevice/ai0")
        task.timing.cfg_samp_clk_timing(
            rate=scan_rate, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=total_samples
        )

        for i in range(num_lines):
            # One line plus flyback; keep the line, discard the flyback samples.
            data = np.asarray(task.read(number_of_samples_per_channel=total_samples))
            image_data[i, :] = data[:num_samples_per_line]

    plt.imshow(image_data, cmap="gray")
    plt.colorbar()
    plt.show()


if __name__ == "__main__":
    main()
