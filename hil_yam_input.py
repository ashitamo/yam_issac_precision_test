"""Foreground Windows keyboard and Xbox input for YAM simulation."""

import ctypes
from ctypes import wintypes
import os
import time

import numpy as np

from hil_ps2 import PS2Pad, decode


NUMPAD_TAKEOVER = 0x60  # VK_NUMPAD0
NUMPAD_AXES = (
    (0x68, 0x62),  # X: 8 / 2
    (0x64, 0x66),  # Y: 4 / 6
    (0x69, 0x63),  # Z: 9 / 3
    (0x67, 0x61),  # Roll: 7 / 1
    (0x6F, 0x6A),  # Pitch: divide / multiply
    (0x6D, 0x6B),  # Yaw: subtract / add
)
NUMBER_ROW_AXES = tuple((ord(a), ord(b)) for a, b in ('82', '46', '93', '71', 'TY', 'GH'))


class Gamepad(ctypes.Structure):
    _fields_ = [
        ('buttons', wintypes.WORD),
        ('lt', ctypes.c_ubyte), ('rt', ctypes.c_ubyte),
        ('lx', ctypes.c_short), ('ly', ctypes.c_short),
        ('rx', ctypes.c_short), ('ry', ctypes.c_short),
    ]


class ControllerState(ctypes.Structure):
    _fields_ = [('packet', wintypes.DWORD), ('pad', Gamepad)]


class Intervention:
    """Active input takes control for the current step."""

    def __init__(self):
        self.user32 = ctypes.WinDLL('user32')
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetAsyncKeyState.restype = ctypes.c_short
        self.xinput = ctypes.WinDLL('xinput1_4')
        self.ps2 = PS2Pad()
        self.reset()

    def close(self):
        self.ps2.close()

    def reset(self):
        self.owner = None
        self.next_tick = 0.
        self.keyboard_levels = np.zeros(6, dtype=np.float32)
        self.idle_since = None

    def keyboard_action(self, axes, dt):
        # Each new press starts small; all axes ramp independently.
        target = np.asarray(axes, dtype=np.float32)
        previous = self.keyboard_levels
        rate = min(dt, .15) / .8
        continuing = target == np.sign(previous)
        reversing = target * previous < 0
        level = np.where(continuing, np.minimum(1., abs(previous) + rate), .04)
        self.keyboard_levels = np.where(reversing, np.sign(previous) * np.maximum(0., abs(previous)-rate),
                                        target * level).astype(np.float32)
        return self.keyboard_levels.copy()

    def read(self, period, *, manual=False):
        self.jaw = None
        time.sleep(max(0., self.next_tick - time.monotonic()))
        now = time.monotonic()
        dt = now - (self.next_tick - period) if self.next_tick else period
        self.next_tick = now + period
        pid = wintypes.DWORD()
        self.user32.GetWindowThreadProcessId(self.user32.GetForegroundWindow(), ctypes.byref(pid))
        if pid.value != os.getpid():
            self.keyboard_levels.fill(0.)
            self.owner = self.idle_since = None
            return None, None

        def held(key):
            return bool(self.user32.GetAsyncKeyState(key) & 0x8000)

        commands = {}
        axes = [
            int(held(positive) or held(row_positive)) - int(held(negative) or held(row_negative))
            for (positive, negative), (row_positive, row_negative) in zip(NUMPAD_AXES, NUMBER_ROW_AXES)
        ]
        close = held(NUMPAD_TAKEOVER) or held(ord('0'))
        opened = manual and (held(0x65) or held(ord('5')))
        keyboard = self.keyboard_action(axes, dt)
        if close or opened or any(axes):
            commands['keyboard'] = keyboard
        state = ControllerState()
        if self.xinput.XInputGetState(0, ctypes.byref(state)) == 0:
            pad = state.pad

            def stick(value):
                return np.sign(value) * max(0., (abs(value) / 32768. - 0.20) / 0.80)

            holding = bool(pad.buttons & 0x0100)
            trigger = pad.rt - pad.lt
            axes = [stick(pad.ly), -stick(pad.lx), trigger / 255. if holding or abs(trigger) > 30 else 0.,
                    stick(pad.rx), stick(pad.ry),
                    int(bool(pad.buttons & 0x0004)) - int(bool(pad.buttons & 0x0008))]
            if holding or any(axes) or (manual and pad.buttons & 0x3000):
                commands['xbox'] = np.asarray(axes, dtype=np.float32) * 0.08
        report = self.ps2.read()
        ps2_buttons = 0
        if report:
            arm, ps2_buttons = decode(report)
            if arm.any() or (manual and ps2_buttons & 3):
                commands['ps2'] = arm
        if self.owner not in commands:
            self.owner = next(iter(commands), None)
        if self.owner is None:
            self.idle_since = None
            return None, None
        if manual and self.owner == 'keyboard' and (opened or close):
            self.jaw = opened and not close
        if manual and self.owner == 'xbox' and state.pad.buttons & 0x3000:
            self.jaw = not bool(pad.buttons & 0x2000)
        if manual and self.owner == 'ps2' and ps2_buttons & 3:
            self.jaw = not bool(ps2_buttons & 2)
        action = commands.get(self.owner, np.zeros(6, np.float32))
        if action.any() or self.jaw is not None:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        return self.owner, action
