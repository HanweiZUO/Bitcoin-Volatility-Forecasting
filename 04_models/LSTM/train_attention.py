import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from dataset import OUT, YEARS, read_data, split


# Parameter Setting
torch.set_num_threads(2)
batch_size = 256
epochs = 15
seed = 42


# Model Structure
class VolatilityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.output = nn.Linear(16, 1)
        self.score = nn.Linear(16, 1, bias=False)

    def forward(self, x):
        states, _ = self.lstm(x)
        last_state = states[:, -1]

        # Temporal Attention
        # The weights sum to one over 96 steps. Keep the final state as well.
        scores = self.score(states)
        weights = scores.softmax(dim=1)
        context = (states * weights).sum(dim=1)
        prediction = self.output(last_state + context).squeeze(1)
        return prediction, weights


def train_year(frame, year):
    # Time Split
    torch.manual_seed(seed)
    train, valid, test = split(frame, year)

    # Standardizing the Sequence
    # Apply the training mean and scale to all three periods.
    columns = train.filter(like="lag_").columns
    history = train[columns].to_numpy()
    mean = history.mean()
    scale = history.std()

    def inputs(rows):
        values = (rows[columns].to_numpy() - mean) / scale
        # LSTM input shape is (hours, 96 time steps, 1 feature).
        return torch.tensor(values, dtype=torch.float32).unsqueeze(2)

    x = inputs(train)
    y = torch.tensor(train.target.values, dtype=torch.float32)
    validation_x = inputs(valid)
    validation_y = torch.tensor(valid.target.values, dtype=torch.float32)

    # Model Training
    model = VolatilityLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss = nn.MSELoss()
    best_loss = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(batch_size):
            optimizer.zero_grad()
            predictions, _ = model(x[ids])
            error = loss(predictions, y[ids])
            error.backward()
            optimizer.step()

        # Model Validation
        # Keep a copy of the best weights before training continues.
        model.eval()
        with torch.no_grad():
            predictions, _ = model(validation_x)
            error = loss(predictions.clamp(min=0), validation_y).item()
        if error < best_loss:
            best_loss = error
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())

    # Test Predictions
    name = "attention"
    model.load_state_dict(best_weights)
    with torch.no_grad():
        predictions, weights = model(inputs(test))
    result = test[["target"]].copy()
    result[name] = predictions.clamp(min=0).numpy()

    # Saving Predictions and Attention Weights
    folder = OUT / "attention"
    folder.mkdir(exist_ok=True)
    result.to_parquet(folder / f"{name}_{year}.parquet")
    scores = pd.DataFrame(weights.squeeze(2).numpy(), index=test.index, columns=columns)
    scores.to_parquet(folder / f"weights_{year}.parquet")
    checkpoint = {
        "model": best_weights,
        "mean": float(mean),
        "scale": float(scale),
        "epoch": best_epoch,
    }
    torch.save(checkpoint, folder / f"{name}_{year}.pt")
    print(year, name, best_epoch, (result.target - result[name]).abs().mean(), flush=True)


if __name__ == "__main__":
    # Reading Data
    frame = read_data()
    for year in YEARS:
        train_year(frame, year)
