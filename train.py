import torch
import torch.nn as nn
from model import RNNMusicModel

notes = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
note_to_idx = {note: i for i, note in enumerate(notes)}

training_sequences = [
    ['C', 'D', 'E', 'E', 'G'],
    ['A', 'B', 'C', 'B', 'E'],
    ['G', 'F', 'E', 'A', 'C'],
    ['C', 'E', 'B', 'C', 'D'],
    ['B', 'A', 'B', 'F', 'G'],
]
training_data = [torch.tensor([note_to_idx[n] for n in seq], dtype=torch.long) for seq in training_sequences]

def train_model():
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
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}")
    return model
