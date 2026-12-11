"""Минимальная модель клешни и управление подтверждёнными классами."""

from src.hvat.pilot_control import Confirmation


class Claw:
    def __init__(self):
        self.x = 0
        self.toys = 0
        self.mode = "movement"
        self.last = "INIT"
        self.armed = False

    def set_mode(self, mode):
        if mode not in ("movement", "grab", "closed"):
            raise ValueError("Неизвестный контекст игры")
        self.mode = mode
        self.armed = False

    def update(self, label):
        action = "STOP"
        if self.mode == "movement":
            if label != self.last and label in ("T1", "T2"):
                action = "LEFT" if label == "T1" else "RIGHT"
                self.x += -1 if action == "LEFT" else 1
        elif self.mode == "grab":
            if label == "T0":
                self.armed = True
            elif label == "T1" and self.last != "T1" and self.armed:
                action = "GRAB"
                self.toys += 1
                self.armed = False
        self.last = label
        return action


class ClawController:
    def __init__(self, mode):
        self.claw = Claw()
        self.claw.set_mode(mode)
        self.confirmation = Confirmation(3, "INIT")

    def update(self, time_s, prediction):
        state = self.confirmation.update(prediction)
        action = self.claw.update(state)
        return {"time_s": time_s, "prediction": prediction, "confirmed": state,
                "action": action, "x": self.claw.x, "toys": self.claw.toys}


def command_events(mode, predictions):
    """Воспроизводит команды контроллера по входным предсказаниям."""
    controller = ClawController(mode)
    for time_s, prediction in predictions:
        yield controller.update(time_s, prediction)
