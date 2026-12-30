import unittest, torch
from model import GPT, encode, decode
from pathlib import Path
from infer import respond


class ModelTests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(decode(encode("Café ♞")), "Café ♞")

    def test_causal(self):
        net = GPT().eval()
        a, b = net(torch.tensor([[1, 2, 3, 4], [1, 2, 8, 9]]))
        torch.testing.assert_close(a[:2], b[:2])

    @unittest.skipUnless(Path("chat.pt").exists(), "Run train.py first")
    def test_recall(self):
        self.assertEqual(
            respond(dict(mode="chat", text="Who is Alice?"))["answer"],
            "A curious girl.",
        )

    def test_limit(self):
        with self.assertRaises(ValueError):
            respond(dict(mode="chat", text="é" * 41))


class Experiments(unittest.TestCase):
    def test_round_trip(self):
        from experiments import BPE

        codec = BPE()
        data = list("hello héllo hello".encode())
        self.assertEqual(codec.decode(codec.fit(data, 4)), data)
        self.assertEqual(codec.decode(codec.encode(data)), data)

    def test_browser_size(self):
        import json

        layout = json.loads(Path("public/layout.json").read_text())
        self.assertEqual(
            sum(n for _, n in layout.values()) * 4,
            Path("public/ember.bin").stat().st_size,
        )
