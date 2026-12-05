import unittest
import torch
from model import RNNMusicModel
from train import train_model


class ModelTests(unittest.TestCase):
    def test_forward(self):
        model = RNNMusicModel(7, 32, 7)
        logits, hidden = model(torch.tensor([[0, 1]]), model.init_hidden())
        self.assertEqual(tuple(logits.shape), (1, 7))
        self.assertEqual(tuple(hidden.shape), (1, 1, 32))

    def test_training_smoke(self):
        model = train_model(epochs=1)
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))
