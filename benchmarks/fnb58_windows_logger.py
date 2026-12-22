#!/usr/bin/env python3
"""fnb58_mac_logger.py for Windows. Same options and output; started by run_experiments.py.

Two differences: Windows expects a report number (0) in front of every command sent to the meter, and the
time stamps come from the precise system clock, because time.time() moves in steps of up to 16 ms there.
"""
import time

import hid

from run_experiments import now

time.time = now


class Device:
    def __init__(self, original=hid.device):
        self._d = original()

    def write(self, data):
        return self._d.write(b"\0" + bytes(data))

    def __getattr__(self, name):
        return getattr(self._d, name)


hid.device = Device

import fnb58_mac_logger  # noqa: E402

if __name__ == "__main__":
    fnb58_mac_logger.main()
