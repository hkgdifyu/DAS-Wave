import unittest
from benchmarks.protocol import INDICES, wave, prompt, stopping
from benchmarks.report import summarize


class Protocol(unittest.TestCase):
    def test_config(self):
        self.assertEqual(wave("huginn")["jacobi_steps"], 2)
        self.assertEqual(wave("raven-llama")["jacobi_steps"], 1)
        for task, indices in INDICES.items():
            self.assertEqual(len(set(indices)), 40, task)
        self.assertEqual(prompt("gsm8k", {"question":"test"}).count("Q: "), 9)
        self.assertEqual(prompt("math500", {"problem":"test"}).count("Problem:"), 5)

    def test_task_prompts(self):
        self.assertEqual(prompt("humaneval", {"prompt": "def foo():"}), "def foo():")
        source = prompt("mbpp", {"prompt": "Double x.", "test_list": ["assert f(2)==4"]})
        self.assertIn("Double x.", source)
        self.assertIn("assert f(2)==4", source)

    def test_stop(self):
        class Text:
            def decode(self, ids, **kwargs):
                return ids
        code = "def foo(): pass"
        stop = stopping(Text(), "mbpp")
        self.assertIsNone(stop(code))
        self.assertEqual(stop(code + "\ndef bar():"), len(code))

    def test_paired_statistic(self):
        row = dict(backend="torch", model="huginn", index=61, repeat=0, ar_tokens=10,
                   wave_tokens=20, ar_ms=1000, wave_ms=1000, paired_speedup=2)
        with self.assertRaises(ValueError):
            list(summarize([row]))
        with self.assertRaises(ValueError):
            list(summarize([row, row], True))
        other = dict(row, index=84, ar_tokens=100, wave_tokens=100, paired_speedup=1)
        result = list(summarize([row, other], True))[0]
        self.assertEqual(result["speedup"], 1.5)
