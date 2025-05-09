import torch
import torch.nn as nn
import numpy as np
import simpleaudio as sa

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

training_sequences = [
    ['C', 'D', 'E', 'E', 'G'],
    ['A', 'B', 'C', 'B', 'E'],
    ['G', 'F', 'E', 'A', 'C'],
    ['C', 'E', 'B', 'C', 'D'],
    ['B', 'A', 'B', 'F', 'G'],
]
training_data = [torch.tensor([note_to_idx[n] for n in seq], dtype=torch.long) for seq in training_sequences]

class RNNMusicModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out[:, -1, :])
        return out, hidden

    def init_hidden(self):
        return torch.zeros(1, 1, self.hidden_size)

model = RNNMusicModel(input_size=7, hidden_size=32, output_size=7)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    total_loss = 0
    for seq in training_data:
        optimizer.zero_grad()
        input_seq = seq[:-1].unsqueeze(0)
        target = seq[1:]
        hidden = model.init_hidden()
        output, _ = model(input_seq, hidden)
        loss = criterion(output, target[-1].unsqueeze(0))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")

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

def generate_sequence(start='C', length=10):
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

sequence = generate_sequence(start='F', length=20)
print("Generated sequence:", sequence)
for note in sequence:
    play_note(note)
