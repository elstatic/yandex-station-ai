"""Unit tests for TalkerBrain tag parsing, action dispatch, and background worker reporting."""

import time
import unittest

from src.talker import TalkerBrain


class MockFastBrain:
    model = "mock:fast-1"

    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.reminder = ""
        self.remembered = []
        self.cancelled = False
        self.reset_called = False

    def warm(self):
        pass

    def ask(self, text, first_timeout=8, total_timeout=60):
        yield from self._chunks

    def remember(self, user, assistant):
        self.remembered.append((user, assistant))

    def cancel(self):
        self.cancelled = True

    def reset(self):
        self.reset_called = True


class MockMusic:
    def __init__(self, play_result="Mock Artist — Mock Track"):
        self.played = []
        self.controls = []
        self.play_result = play_result

    def play(self, query):
        self.played.append(query)
        return self.play_result

    def control(self, cmd):
        self.controls.append(cmd)
        if cmd == "wave":
            return "Моя волна"
        if cmd == "like":
            return "Mock Artist — Mock Track"
        return None


class MockHome:
    def __init__(self, response=None):
        self.actions = []
        self.response = response

    def enabled(self):
        return True

    def summary(self):
        return "Устройства умного дома: Лампа (Гостиная: вкл/выкл, яркость)."

    def act(self, name, action):
        self.actions.append((name, action))
        return self.response


class MockDoer:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.tasks = []
        self.reset_called = False

    def ask(self, text, first_timeout=900, total_timeout=1200):
        self.tasks.append(text)
        if self.error is not None:
            raise self.error
        yield self.reply

    def reset(self):
        self.reset_called = True


class TestTalkerBrain(unittest.TestCase):
    def test_music_and_player_tags_both_languages(self):
        fast = MockFastBrain(
            [
                "Включаю [[MUSIC: Queen Bohemian Rhapsody]]",
                "и ставлю [[ПАУЗА]]",
                "а потом [[NEXT]] и [[ВОЛНА]] и [[LIKE]].",
            ]
        )
        music = MockMusic()
        talker = TalkerBrain(fast=fast, music=music, home=MockHome(), warm=False, start_worker=False, log=lambda *a: None)

        spoken = list(talker.ask("включи музыку"))
        time.sleep(0.1)

        self.assertTrue(all("[[" not in s and "]]" not in s for s in spoken))
        self.assertEqual(music.played, ["Queen Bohemian Rhapsody"])
        self.assertEqual(set(music.controls), {"pause", "next", "wave", "like"})
        self.assertIn("Лампа", fast.reminder)

    def test_split_tag_across_streaming_chunks(self):
        fast = MockFastBrain(["Хорошо, ставлю [[МУЗЫКА:", "Вивальди Времена года]]", "приятного прослушивания."])
        music = MockMusic(play_result="Вивальди — Времена года")
        talker = TalkerBrain(fast=fast, music=music, warm=False, start_worker=False, log=lambda *a: None)

        spoken = " ".join(talker.ask("включи Вивальди"))
        time.sleep(0.1)

        self.assertNotIn("[[", spoken)
        self.assertNotIn("МУЗЫКА", spoken)
        self.assertIn("Хорошо, ставлю", spoken)
        self.assertIn("приятного прослушивания", spoken)
        self.assertEqual(music.played, ["Вивальди Времена года"])

    def test_volume_tag_parsing(self):
        vols = []
        fast = MockFastBrain(["Ок [[VOLUME: 6]] [[ГРОМКОСТЬ: +2]] [[VOLUME: 35%]] [[ГРОМКОСТЬ: -1]]"])
        talker = TalkerBrain(
            fast=fast,
            volume_handler=vols.append,
            warm=False,
            start_worker=False,
            log=lambda *a: None,
        )
        list(talker.ask("громкость"))
        self.assertEqual(vols, ["60%", "20%+", "35%", "10%-"])

    def test_smart_home_dispatch_and_report(self):
        fast = MockFastBrain(["Проверяю. [[ДОМ: Лампа; состояние]]"])
        home = MockHome(response="Лампа: включена, яркость 50 процентов.")
        talker = TalkerBrain(fast=fast, home=home, warm=False, start_worker=False, log=lambda *a: None)

        spoken = list(talker.ask("что с лампой"))
        self.assertEqual(spoken, ["Проверяю."])

        report_iter = talker.spontaneous_turn(timeout=1.0)
        self.assertIsNotNone(report_iter)
        self.assertEqual(list(report_iter), ["Лампа: включена, яркость 50 процентов."])
        self.assertEqual(home.actions, [("Лампа", "состояние")])

    def test_background_task_spontaneous_report(self):
        fast = MockFastBrain(["Взял в работу. [[TASK: проверь свободное место на диске]]"])
        doer = MockDoer(reply="На диске свободно 120 гигабайт. Всё в порядке.")
        talker = TalkerBrain(
            fast=fast,
            make_doer=lambda: doer,
            warm=False,
            start_worker=True,
            log=lambda *a: None,
        )

        spoken = list(talker.ask("проверь диск"))
        self.assertEqual(spoken, ["Взял в работу."])

        report_iter = talker.spontaneous_turn(timeout=2.0)
        self.assertIsNotNone(report_iter)
        self.assertEqual(list(report_iter), ["На диске свободно 120 гигабайт.", "Всё в порядке."])
        self.assertEqual(doer.tasks, ["проверь свободное место на диске"])
        self.assertTrue(any("120 гигабайт" in a for _, a in fast.remembered))

    def test_background_task_fallback_on_error(self):
        fast = MockFastBrain(["Сейчас проверю. [[ДЕЛО: проверь статус сервиса]]"])
        bad_doer = MockDoer(error=RuntimeError("boom"))
        good_fallback = MockDoer(reply="Сервис работает нормально.")
        talker = TalkerBrain(
            fast=fast,
            make_doer=lambda: bad_doer,
            make_fallback=lambda: good_fallback,
            warm=False,
            start_worker=True,
            log=lambda *a: None,
        )

        list(talker.ask("проверь сервис"))
        report_iter = talker.spontaneous_turn(timeout=2.0)
        self.assertIsNotNone(report_iter)
        self.assertEqual(list(report_iter), ["Сервис работает нормально."])
        self.assertTrue(bad_doer.reset_called)
        self.assertEqual(good_fallback.tasks, ["проверь статус сервиса"])


if __name__ == "__main__":
    unittest.main()
