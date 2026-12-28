"""Trains the networks of the live page. Usage: train.py [NUMBER OF NETWORKS]

They learn until 2022 on all training markets together. The epoch with the lowest loss on 2023 and 2024 is kept.
"""

import copy
import sys

import numpy as np
import torch

import data
from data import model

EPOCHS, BATCH, PATIENCE, RATE = 40, 512, 5, 1e-3


def loss(forecast, actual):
    """Quantile loss: the median is close to the actual change, and 10% of the changes lie beyond each limit."""
    error = actual[:, :, None] - forecast
    levels = torch.tensor(model.QUANTILES)
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def samples(part):
    x, y = [], []
    for market in data.TRAINING:
        prices = data.load(market)
        days = data.days_of(prices, part)
        x.append(model.inputs(prices, days))
        y.append(data.targets(prices, days) / model.scale(prices).to_numpy()[days, None])
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y).astype(np.float32))


def train(seed, x, y, x_choice, y_choice):
    torch.manual_seed(seed)
    network = model.new_network()
    optimizer = torch.optim.Adam(network.parameters(), lr=RATE, weight_decay=1e-4)
    best, state, waited = float("inf"), None, 0
    for epoch in range(EPOCHS):
        network.train()
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss(model.output(network, x[batch]), y[batch]).backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        network.eval()
        with torch.no_grad():
            value = loss(torch.cat([model.output(network, part) for part in x_choice.split(4096)]), y_choice).item()
        print(f"network {seed}, epoch {epoch}: {value:.5f}", flush=True)
        if value < best:
            best, state, waited = value, copy.deepcopy(network.state_dict()), 0
        else:
            waited += 1
            if waited == PATIENCE:
                break
    return state


if __name__ == "__main__":
    # Weights that decay towards zero become denormal numbers, with which a processor is about 60 times slower.
    # This has to be the first call, because the threads of torch copy the setting when they start.
    torch.set_flush_denormal(True)
    torch.set_num_threads(3)
    x, y = samples("training")
    x_choice, y_choice = samples("choice")
    print("windows:", len(x), len(x_choice), flush=True)
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    states = [train(seed, x, y, x_choice, y_choice) for seed in range(count)]
    for state in states:
        for weight in state.values():
            weight[weight.abs() < 1e-30] = 0
    model.WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save(states, model.WEIGHTS)
