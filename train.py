import torch
import torch.nn as nn
from model import RNNMusicModel

notes = list("ABCDEFG")
note_to_idx = {note: i for i, note in enumerate(notes)}
training_sequences = [
    list("CDEEG"), list("ABCBE"), list("GFEAC"),
    list("CEBCD"), list("BABFG"),
]


def train_model(epochs=100, seed=42):
    torch.manual_seed(seed)
    model = RNNMusicModel(7, 32, 7)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0.0
        for seq in training_sequences:
            encoded = [note_to_idx[n] for n in seq]
            hidden = model.init_hidden()
            optimizer.zero_grad()
            losses = []
            for current, target in zip(encoded, encoded[1:]):
                output, hidden = model(torch.tensor([[current]]), hidden)
                losses.append(criterion(output, torch.tensor([target])))
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss / len(training_sequences):.4f}")
    return model


if __name__ == "__main__":
    train_model()
