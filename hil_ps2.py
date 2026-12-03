"""USB WirelessGamepad HID reader and standalone axis monitor (2563:0575)."""
import argparse
import time

import numpy as np


def decode(report):
    # Report layout verified against the adapter's HID usage descriptor.
    if len(report) != 27:
        raise ValueError(f'Unexpected WirelessGamepad report length: {len(report)}')
    sticks = np.frombuffer(report[3:7], dtype=np.uint8).astype(float) - 128.
    sticks /= np.where(sticks < 0, 128., 127.)
    sticks = np.sign(sticks) * np.maximum(abs(sticks) - .15, 0.) / .85
    x, y, z, rz = sticks
    buttons = report[0] | (report[1] << 8)
    hat = report[2] & 15
    vertical = int(bool(buttons & 16)) - int(bool(buttons & 64))
    yaw = int(hat in (1, 2, 3)) - int(hat in (5, 6, 7))
    return np.array([-y, -x, vertical, z, -rz, yaw], np.float32), buttons


class PS2Pad:
    def __init__(self):
        import hid

        self.handle = None
        self.latest = None
        devices = hid.enumerate(0x2563, 0x0575)
        for device in devices:
            if (device['usage_page'], device['usage']) != (1, 5):
                continue
            handle = hid.device()
            try:
                handle.open_path(device['path'])
                handle.set_nonblocking(True)
            except OSError:
                handle.close()
                continue
            self.handle = handle
            break

    def read(self):
        if self.handle:
            try:
                for _ in range(128):
                    report = self.handle.read(64)
                    if not report:
                        break
                    self.latest = bytes(report)
            except OSError:
                self.close()
        return self.latest

    def close(self):
        if self.handle:
            self.handle.close()
        self.handle = None
        self.latest = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=30)
    args = parser.parse_args()
    pad = PS2Pad()
    if not pad.handle:
        raise SystemExit('USB WirelessGamepad 2563:0575 unavailable')
    print('Move each stick slowly through its range. Columns: raw X/Y/Z/Rz | arm X/Y/Z/roll/pitch/yaw | buttons')
    end = time.monotonic() + args.seconds
    previous = None
    try:
        while time.monotonic() < end:
            report = pad.read()
            if report and report != previous:
                arm, buttons = decode(report)
                print(list(report[3:7]), arm.round(2).tolist(), hex(buttons), flush=True)
                previous = report
            time.sleep(.04)
    finally:
        pad.close()
