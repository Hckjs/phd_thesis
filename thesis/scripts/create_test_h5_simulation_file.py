import argparse
from pathlib import Path

from ctapipe.calib import CameraCalibrator
from ctapipe.io import DataWriter, EventSource
from ctapipe.utils import get_dataset_path


def main():
    parser = argparse.ArgumentParser(
        description="Write charge and peak-time images from the ctapipe test file to HDF5."
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Path of the output HDF5 file.",
    )
    args = parser.parse_args()

    input_path = get_dataset_path("gamma_prod5.simtel.zst")

    with EventSource(input_url=input_path) as source:
        calibrator = CameraCalibrator(subarray=source.subarray)

        with DataWriter(
            event_source=source,
            output_path=args.output,
            overwrite=True,
            write_dl1_images=True,
            write_dl1_parameters=False,
            write_r0_waveforms=False,
            write_r1_waveforms=False,
            write_dl2=False,
            write_muon_parameters=False,
        ) as writer:
            for event in source:
                calibrator(event)
                writer(event)


if __name__ == "__main__":
    main()
