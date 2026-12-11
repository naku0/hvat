import unittest
from src.hvat.simulation.claw import Claw


class TestClaw(unittest.TestCase):
    def test_move_and_stop(self):
        claw = Claw()
        self.assertEqual([claw.update(s) for s in ("T0", "T1", "T1", "T2", "T0")],
                         ["STOP", "LEFT", "STOP", "RIGHT", "STOP"])
        self.assertEqual(claw.x, 0)

    def test_grab_held_and_rearmed(self):
        claw = Claw()
        claw.set_mode("grab")
        self.assertEqual([claw.update(s) for s in ("T0", "T1", "T1", "T0", "T1")],
                         ["STOP", "GRAB", "STOP", "STOP", "GRAB"])
        self.assertEqual(claw.toys, 2)

    def test_open_when_already_active(self):
        claw = Claw()
        claw.set_mode("closed")
        claw.update("T1")
        claw.set_mode("grab")
        self.assertEqual(claw.update("T1"), "STOP")
        self.assertEqual(claw.update("T0"), "STOP")
        self.assertEqual(claw.update("T1"), "GRAB")

    def test_new_command_on_opening_boundary(self):
        claw = Claw()
        claw.set_mode("closed")
        claw.update("T0")
        claw.set_mode("grab")
        self.assertEqual(claw.update("T1"), "STOP")
        self.assertEqual(claw.update("T0"), "STOP")
        self.assertEqual(claw.update("T1"), "GRAB")
