"""Foreground Windows keyboard and Xbox input for YAM simulation."""

import ctypes
from ctypes import wintypes
import os
import time

import numpy as np


class Gamepad(ctypes.Structure):
    _fields_ = [
        ('buttons', wintypes.WORD),
        ('lt', wintypes.BYTE), ('rt', wintypes.BYTE),
        ('lx', ctypes.c_short), ('ly', ctypes.c_short),
        ('rx', ctypes.c_short), ('ry', ctypes.c_short),
    ]


class ControllerState(ctypes.Structure):
    _fields_ = [('packet', wintypes.DWORD), ('pad', Gamepad)]


class Intervention:
    """First held device owns control until its takeover button is released."""

    def __init__(self):
        self.user32 = ctypes.WinDLL('user32')
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetAsyncKeyState.restype = ctypes.c_short
        self.xinput = ctypes.WinDLL('xinput1_4')
        self.owner = None
        self.next_tick = 0.

    def reset(self):
        self.owner = None
        self.next_tick = 0.

    def read(self, period):
        time.sleep(max(0., self.next_tick - time.monotonic()))
        self.next_tick = time.monotonic() + period
        pid = wintypes.DWORD()
        self.user32.GetWindowThreadProcessId(self.user32.GetForegroundWindow(), ctypes.byref(pid))
        if pid.value != os.getpid():
            self.owner = None
            return None, None

        def held(key):
            return bool(self.user32.GetAsyncKeyState(key) & 0x8000)

        commands = {}
        if held(0x10):  # Shift
            axes = [int(held(ord(positive))) - int(held(ord(negative)))
                    for positive, negative in ('WS', 'AD', 'RF', 'IK', 'JL', 'UO')]
            commands['keyboard'] = np.asarray(axes, dtype=np.float32) * 0.08
        state = ControllerState()
        if self.xinput.XInputGetState(0, ctypes.byref(state)) == 0 and state.pad.buttons & 0x0100:
            pad = state.pad

            def stick(value):
                return np.sign(value) * max(0., (abs(value) / 32768. - 0.20) / 0.80)

            axes = [stick(pad.ly), -stick(pad.lx), (pad.rt - pad.lt) / 255.,
                    stick(pad.rx), stick(pad.ry),
                    int(bool(pad.buttons & 0x0004)) - int(bool(pad.buttons & 0x0008))]
            commands['xbox'] = np.asarray(axes, dtype=np.float32) * 0.08
        if self.owner not in commands:
            self.owner = next(iter(commands), None)
        return self.owner, commands.get(self.owner)
