import ctypes
import os
import unittest
from unittest.mock import Mock, patch

from hil_yam_input import ControllerState, Intervention


class InterventionTests(unittest.TestCase):
    def test_ps2_midpoint_half_full_and_hat(self):
        from hil_ps2 import decode

        report = bytearray(27)
        report[2] = 15
        report[3:7] = bytes([128] * 4)
        self.assertFalse(decode(report)[0].any())
        report[4] = 64
        half = decode(report)[0][0]
        report[4] = 0
        self.assertTrue(0 < half < decode(report)[0][0] == 1)
        report[2] = 2
        self.assertEqual(decode(report)[0][5], 1)

    def test_keyboard_amplitude_ramp_and_release(self):
        device = Intervention.__new__(Intervention)
        device.reset()
        values = [device.keyboard_action([1, 0, 0, 0, 0, 0], .1)[0] for _ in range(10)]
        self.assertGreater(values[1], values[0])
        self.assertEqual(values[-1], 1.)
        self.assertGreater(device.keyboard_action([-1, 0, 0, 0, 0, 0], .1)[0], 0.)
        self.assertFalse(device.keyboard_action([0]*6, .1).any())

    def test_keyboard_and_xbox_can_take_over_in_one_episode(self):
        keys = set()
        focused_pid = os.getpid()
        buttons = 0
        trigger = 12

        def foreground(_window, pid):
            pid._obj.value = focused_pid

        def gamepad(_index, pointer):
            pad = ctypes.cast(pointer, ctypes.POINTER(ControllerState)).contents.pad
            pad.buttons = buttons
            pad.rt = trigger
            pad.ly = 2000  # within deadzone
            return 0

        devices = Intervention.__new__(Intervention)
        devices.user32 = Mock()
        devices.user32.GetWindowThreadProcessId.side_effect = foreground
        devices.user32.GetAsyncKeyState.side_effect = lambda key: 0x8000 if key in keys else 0
        devices.xinput = Mock()
        devices.xinput.XInputGetState.side_effect = gamepad
        devices.ps2 = Mock()
        devices.ps2.read.return_value = None
        devices.reset()

        with patch('hil_yam_input.time.sleep'):
            keys.update((0x10, ord('W')))  # Kit's Shift+W shortcut
            self.assertEqual(devices.read(0.), (None, None))
            trigger = 160
            source, action = devices.read(0.)
            self.assertEqual(source, 'xbox')
            self.assertGreater(action[2], 0.)
            trigger = 0
            devices.reset()
            keys.clear()
            self.assertEqual(devices.read(0.), (None, None))
            buttons = 0x0100
            source, action = devices.read(0.)
            self.assertEqual(source, 'xbox')
            self.assertFalse(action.any())
            keys.update((0x60, 0x68))  # Numpad 0 + 8
            self.assertEqual(devices.read(0.)[0], 'xbox')
            buttons = 0
            source, action = devices.read(0.)
            self.assertEqual(source, 'keyboard')
            self.assertGreater(action[0], 0.)
            keys.clear()
            keys.add(ord('9'))
            self.assertEqual(devices.read(0.)[0], 'keyboard')
            keys.clear()
            self.assertEqual(devices.read(0.), (None, None))
            report = bytearray(27)
            report[2] = 15
            report[3:7] = bytes([255, 128, 128, 128])
            devices.ps2.read.return_value = report
            self.assertEqual(devices.read(0.)[0], 'ps2')
            report[3] = 130  # Within the neutral deadzone
            self.assertEqual(devices.read(0.), (None, None))
            keys.add(ord('T'))
            self.assertGreater(devices.read(0.)[1][4], 0.)
            keys.clear()
            keys.add(ord('9'))
            source, action = devices.read(0., manual=True)
            self.assertEqual(source, 'keyboard')
            self.assertGreater(action[2], 0.)
            keys.clear()
            keys.add(ord('5'))
            self.assertEqual(devices.read(0., manual=True)[0], 'keyboard')
            self.assertIs(devices.jaw, True)
            keys.clear()
            keys.add(ord('0'))
            devices.read(0., manual=True)
            self.assertIs(devices.jaw, False)
            keys.clear()
            buttons = 0x1000
            devices.read(0., manual=True)
            self.assertIs(devices.jaw, True)
            focused_pid = 0
            self.assertEqual(devices.read(0., manual=True), (None, None))
