"""Train the report's network many times. Writes results/runs-<name>-<first seed>.npz.

Two procedures are compared:

submitted   as in train_model.py. One network is carried through the five folds, and early
            stopping keeps references to the weights instead of a copy, so the network that
            is tested is the one after the last epoch.
corrected   a new network for every fold, tested with the weights of its best validation
            epoch.

Usage: repeated_runs.py PROCEDURE INPUTS FIRST_SEED SEEDS
       INPUTS is "all", or groups joined by "+": price, indicators, news
"""

import copy
import sys
import types

import numpy as np
import torch

import common
from common import RESULTS, ROOT, TEST_YEARS, Dataset, metrics

# models.py needs data_management.py only to save a model, and that module needs the whole
# application (news download, table viewer). An empty stand-in is enough to train.
sys.path.insert(0, str(ROOT / "python_engine"))
stand_in = types.ModuleType("src.utils.data_management")
stand_in.generate_metadata = stand_in.update_available_models = None
sys.modules["src.utils.data_management"] = stand_in
from src.python_engine.training.models import (  # noqa: E402
    EarlyStopping, LogOHLCLoss, PredictorBiLSTMcnn)

EPOCHS, BATCH = 100, 64
GROUPS = {"price": common.PRICE, "indicators": common.INDICATORS, "news": common.NEWS}


def new_network(inputs):
    # The network joins both input tensors at once, so all inputs can go into the first.
    return PredictorBiLSTMcnn(len(inputs), 0, hidden_dim=64, target_dim=1, dropout_rate=0.3)


def predict(network, x):
    network.eval()
    with torch.no_grad():
        return network(x, x[:, :, :0])


def train(network, x, y, train_days, val_days, keep_best):
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = LogOHLCLoss()
    stopper = EarlyStopping(patience=10)
    best_loss, best_state = float("inf"), None
    for _ in range(EPOCHS):
        network.train()
        for batch in torch.as_tensor(train_days)[torch.randperm(len(train_days))].split(BATCH):
            optimizer.zero_grad()
            criterion(network(x[batch], x[batch][:, :, :0]), y[batch]).backward()
            optimizer.step()
        output = predict(network, x[val_days])
        batches = zip(output.split(BATCH), y[val_days].split(BATCH))
        loss = float(np.mean([criterion(a, b).item() for a, b in batches]))
        scheduler.step(loss)
        if loss < best_loss:
            best_loss, best_state = loss, copy.deepcopy(network.state_dict())
        stopper(loss)
        if stopper.early_stop:
            break
    if keep_best:
        network.load_state_dict(best_state)


def main():
    procedure, groups, first, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    torch.set_num_threads(1)
    inputs = common.INPUTS if groups == "all" else [
        name for group in groups.split("+") for name in GROUPS[group]]
    data = Dataset(inputs)
    x, y = torch.tensor(data.x), torch.tensor(data.y)[:, None]
    saved = {}
    suffix = "" if common.WINDOW == 30 else f"-window{common.WINDOW}"
    for seed in range(first, first + count):
        torch.manual_seed(seed)
        network = new_network(inputs)
        line = []
        for year in TEST_YEARS:
            train_days, val_days, test_days = data.fold(year)
            if procedure == "corrected":
                network = new_network(inputs)
            train(network, x, y, train_days, val_days, keep_best=procedure == "corrected")
            forecast = predict(network, x[test_days])[:, 0].numpy()
            saved[f"{seed}|{year}"] = forecast
            m = metrics(forecast, data.y[test_days])
            line.append(f"{m['mae']:.3f}/{m['direction']:.3f}/{m['sharpe']:.2f}")
        print(seed, *line, flush=True)
    np.savez_compressed(RESULTS / f"runs-{procedure}-{groups}{suffix}-{first}.npz", **saved)


if __name__ == "__main__":
    main()
