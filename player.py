import numpy as np
import torch
import simpleaudio as sa
from model import RNNMusicModel
from train import train_model

notes = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
note_freqs = {
    'A': 440.00,
    'B': 493.88,
    'C': 261.63,
    'D': 293.66,
    'E': 329.63,
    'F': 349.23,
    'G': 392.00,
}
note_to_idx = {note: i for i, note in enumerate(notes)}
idx_to_note = {i: note for i, note in enumerate(notes)}

def play_note(note, duration=0.7):
    freq = note_freqs[note]
    fs = 44100
    t = np.linspace(0, duration, int(fs * duration), False)
    wave = (
        1.0 * np.sin(2 * np.pi * freq * t) +
        0.6 * np.sin(2 * np.pi * freq * 2 * t) +
        0.4 * np.sin(2 * np.pi * freq * 3 * t) +
        0.2 * np.sin(2 * np.pi * freq * 4 * t)
    )
    envelope = np.exp(-3 * t) * (1 - np.exp(-40 * t))
    wave *= envelope
    wave = np.tanh(wave)
    wave = wave / np.max(np.abs(wave))
    audio = (wave * 32767).astype(np.int16)
    sa.play_buffer(audio, 1, 2, fs).wait_done()

def generate_sequence(model, start='C', length=10):
    model.eval()
    idx = note_to_idx[start]
    input_seq = torch.tensor([[idx]], dtype=torch.long)
    hidden = model.init_hidden()
    result = [start]
    for _ in range(length - 1):
        output, hidden = model(input_seq, hidden)
        next_idx = torch.argmax(output, dim=1).item()
        next_note = idx_to_note[next_idx]
        result.append(next_note)
        input_seq = torch.tensor([[next_idx]], dtype=torch.long)
    return result

if __name__ == "__main__":
    model = train_model()
    sequence = generate_sequence(model, start='F', length=20)
    print("Generated sequence:", sequence)
    for note in sequence:
        play_note(note)
