# RNN Music Sequence Learning

[![Tests](https://github.com/Ammaqouliqp/rnn-music-sequence-learning/actions/workflows/tests.yml/badge.svg)](https://github.com/Ammaqouliqp/rnn-music-sequence-learning/actions/workflows/tests.yml)

An educational PyTorch experiment that learns next-note prediction from five short sequences of natural notes (A–G). It is not a general-purpose music generation model.

## Setup

Use Python 3.10+ and a virtual environment. Install PyTorch for your platform and then run `python -m pip install -r requirements.txt`.

- `python train.py`: train the model and print losses.
- `python player.py`: train, generate a sequence, and play synthesized notes (requires simpleaudio and an audio device).
- `python -m unittest discover -s tests`: run model tests.

Playback is optional for training. Install `simpleaudio` separately if needed; it may require native audio build dependencies.

The dataset is intentionally tiny; generated notes are illustrative and may repeat.


## Continuous integration

GitHub Actions runs the forward-pass and one-epoch training smoke tests on CPU with Python 3.11 and 3.12. Audio playback is not tested in CI. The small dataset is a learning example, not a benchmark of musical quality.
