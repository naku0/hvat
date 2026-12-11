import csv
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import mne
import numpy as np
from PIL import Image

from src.hvat.claw_prototype import CHANNELS, filtered_chunks, model_recording, replay_chunks
from src.hvat.claw_scene import ClawScene, grab_frame
from src.hvat.claw_screen import FS, ScreenStream, draw_signal
from src.hvat.project_io import ROOT


class TestScreenPlayback(unittest.TestCase):
    def test_s005_commands_and_positions_match_heldout_replays(self):
        with mne.use_log_level("ERROR"):
            replays = {mode: [event for _, events in replay_chunks(5, mode, wait=lambda _: None)
                              for event in events] for mode in ("movement", "grab")}
        for mode, trace in replays.items():
            with self.subTest(mode=mode):
                path = ROOT / "tests" / "fixtures" / f"s005_{mode}_timeline.csv"
                with path.open(newline="", encoding="utf-8") as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(trace), 485)
                self.assertEqual([{key: str(event[key]) for key in saved[0]} for event in trace], saved)
                if mode == "grab":
                    previous_count = 0
                    previous_state = "INIT"
                    for event in trace:
                        if event["action"] == "GRAB":
                            self.assertEqual(previous_state, "T0")
                            self.assertEqual(event["confirmed"], "T1")
                            previous_count += 1
                        self.assertEqual(event["toys"], previous_count)
                        previous_state = event["confirmed"]
                    self.assertGreater(previous_count, 0)

    def test_pixel_scene_uses_integer_scaling_and_controller_positions(self):
        scene = ClawScene()
        center = scene.render()
        self.assertEqual(center.size, (480, 320))
        logical = center.resize((240, 160), Image.Resampling.NEAREST)
        self.assertEqual(center.tobytes(), logical.resize(center.size, Image.Resampling.NEAREST).tobytes())
        self.assertLess(scene.coordinate(-1), scene.coordinate(0))
        self.assertLess(scene.coordinate(0), scene.coordinate(1))
        self.assertNotEqual(center.tobytes(), scene.render(-1).tobytes())

    def test_grab_animation_shows_prize_only_on_award(self):
        times = (0, 0.30, 0.48, 0.66)
        self.assertEqual([grab_frame(t, True)[0] for t in times],
                         ["open", "closing", "prize", "open"])
        self.assertEqual([grab_frame(t, False)[0] for t in times],
                         ["open", "closing", "closing", "open"])

    def test_stream_waits_for_last_sample_and_can_stop_before_it(self):
        raw = Mock(n_times=360, ch_names=CHANNELS)
        clock = 0.0
        reads = []
        prediction_times = []

        def wait(seconds):
            nonlocal clock
            clock += seconds

        def read(picks, start, stop):
            self.assertGreaterEqual(clock, stop / FS)
            reads.append((start, stop))
            return np.zeros((len(picks), stop - start))

        def predict(samples):
            prediction_times.append(clock)
            return ["T0"]

        raw.get_data.side_effect = read
        model = Mock(predict=Mock(side_effect=predict))
        with patch("src.hvat.claw_prototype.train", return_value=(model, 1)), patch(
            "src.hvat.claw_prototype.model_recording", return_value=raw
        ):
            stream = replay_chunks(5, "grab", wait=wait, clock=lambda: clock)
            for _ in range(7):
                fragment, events = next(stream)
                self.assertEqual(fragment.shape[1], 40)
                self.assertEqual(events, [])
            self.assertEqual(clock, 1.75)
            self.assertEqual(prediction_times, [])
            _, events = next(stream)
            self.assertEqual(reads[-1], (280, 320))
            self.assertEqual(prediction_times, [2.0])
            self.assertEqual(events[0]["window_end_sample"], 320)
            self.assertEqual(events[0]["time_s"], 2.0)
            stream.close()

            clock = 0.0
            reads.clear()
            prediction_times.clear()

            def stop_before_window(seconds):
                wait(seconds)
                return clock >= 2.0

            stopped = list(replay_chunks(5, "grab", wait=stop_before_window, clock=lambda: clock))
            self.assertEqual(len(stopped), 7)
            self.assertEqual(reads[-1][1], 280)
            self.assertEqual(prediction_times, [])

    def test_plot_uses_filtered_input_and_exact_window(self):
        with mne.use_log_level("ERROR"):
            stream = replay_chunks(5, "movement", wait=lambda _: None)
            chunks = [next(stream) for _ in range(9)]
            stream.close()
        signal_uv = np.concatenate([samples for samples, _ in chunks], axis=1) * 1e6
        event = chunks[-1][1][0]
        received = signal_uv.shape[1]
        self.assertEqual(event["time_s"], 360 / FS)
        self.assertEqual(event["window_start_sample"], 40)
        self.assertEqual(event["window_end_sample"], received)

        raw = model_recording(5, 8)
        window = next(batch[0] for _, batch in filtered_chunks(raw, 40)
                      if batch and batch[0].end_sample == received)
        np.testing.assert_array_equal(signal_uv[:, 40:received], window.samples * 1e6)
        canvas = Mock()
        canvas.winfo_width.return_value = 530
        draw_signal(canvas, signal_uv, received, event)
        highlight = canvas.create_rectangle.call_args.args
        self.assertAlmostEqual(highlight[0], 38 + 40 * 480 / 960)
        self.assertAlmostEqual(highlight[2], 38 + received * 480 / 960)
        waveforms = [call.args[0] for call in canvas.create_line.call_args_list if isinstance(call.args[0], list)]
        self.assertEqual(len(waveforms), 3)
        for points in waveforms:
            self.assertEqual(len(points), received)
            self.assertLess(points[-1][0], highlight[2])

    def test_restarting_screen_stream_disconnects_previous_run(self):
        first_fragment = Event()

        def replay(subject, mode, speed, wait):
            yield subject, mode
            if subject == 5:
                first_fragment.set()
                if not wait(3):
                    yield subject, "late"

        with patch("src.hvat.claw_screen.replay_chunks", side_effect=replay), ThreadPoolExecutor(1) as pool:
            previous = ScreenStream(pool, 5, "grab", 1.0)
            self.assertTrue(first_fragment.wait(3))
            previous.cancel()
            current = ScreenStream(pool, 2, "movement", 1.0)
            current.future.result(timeout=3)
            self.assertEqual(current.inbox.get_nowait(), (2, "movement"))
            self.assertTrue(current.inbox.empty())
            self.assertEqual(previous.inbox.get_nowait(), (5, "grab"))
            self.assertTrue(previous.inbox.empty())
