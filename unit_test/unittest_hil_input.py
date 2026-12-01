import ctypes
import os
import unittest
from unittest.mock import Mock, patch

from hil_yam_input import ControllerState, Intervention


class InterventionTests(unittest.TestCase):
    def test_keyboard_and_xbox_can_take_over_in_one_episode(self):
        keys = set()
        focused_pid = os.getpid()
        buttons = 0

        def foreground(_window, pid):
            pid._obj.value = focused_pid

        def gamepad(_index, pointer):
            pad = ctypes.cast(pointer, ctypes.POINTER(ControllerState)).contents.pad
            pad.buttons = buttons
            pad.ly = 2000  # within deadzone
            return 0

        devices = Intervention.__new__(Intervention)
        devices.user32 = Mock()
        devices.user32.GetWindowThreadProcessId.side_effect = foreground
        devices.user32.GetAsyncKeyState.side_effect = lambda key: 0x8000 if key in keys else 0
        devices.xinput = Mock()
        devices.xinput.XInputGetState.side_effect = gamepad
        devices.reset()

        with patch('hil_yam_input.time.sleep'):
            self.assertEqual(devices.read(0.), (None, None))
            buttons = 0x0100
            source, action = devices.read(0.)
            self.assertEqual(source, 'xbox')
            self.assertFalse(action.any())
            keys.update((0x10, ord('W')))
            self.assertEqual(devices.read(0.)[0], 'xbox')
            buttons = 0
            source, action = devices.read(0.)
            self.assertEqual(source, 'keyboard')
            self.assertGreater(action[0], 0.)
            focused_pid = 0
            self.assertEqual(devices.read(0.), (None, None))
