"""Solution of Exercise 2: FedAvg (`local_train`, `evaluate`, `fed_round` and the client sampling of the server loop `fedavg`).

`Cfg` is the configuration dataclass defined in the notebook; here it only appears in annotations.
"""
from __future__ import annotations

import copy
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader

from exercise_1 import MLP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# A model is exchanged as a flattened parameter vector `w`: a 1-D tensor in R^d that concatenates all the parameters.
# Rows of a 2-D tensor (m, d) are client models, so averaging is a mean over the rows and mixing is a matrix product.
# The models of this lab have parameters only (no buffers).
#
# Model -> vector: parameters_to_vector(model.parameters()).detach()   (a new tensor)
# Vector -> model: vector_to_parameters(w.clone(), model.parameters())
#                  the parameters become *views* of the tensor passed in, so we pass a private clone: `w` is never modified by training.


# Local Training
def local_train(
    model: nn.Module,
    w: Tensor,
    loader: DataLoader,
    cfg: Cfg,
) -> Tensor:
    """
    Client update: ``cfg.local_epochs`` epochs of SGD on the local data,
    starting from the global weights.

    Plain SGD (no momentum, no weight decay): there is no optimizer state,
    hence nothing but the weights to communicate.

    Parameters
    ----------
    model : torch.nn.Module
        Scratch model, reused by all clients. Its weights are overwritten.
    w : torch.Tensor, shape (d,)
        Global weights ``w^t`` received from the server.
    loader : torch.utils.data.DataLoader
        Local data of the client.
    cfg : Cfg
        Configuration (``lr``, ``local_epochs``).

    Returns
    -------
    torch.Tensor, shape (d,)
        Local weights ``psi_i`` (a new tensor: it does not alias the live model).
    """
    # 0. Load the global weights into the scratch model
    vector_to_parameters(w.clone(), model.parameters())      # clone: the parameters become views of it

    ### SOLUTION (1/3): local training ###
    # 1. Turn on model training mode
    model.train()

    # 2. Plain SGD for the local training: psi <- psi - lr * grad (no momentum, no weight decay)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)

    for _ in range(cfg.local_epochs):
        for batch in loader:
            # the data live on the CPU: move the mini-batch to the device
            x, y = batch[0].to(device), batch[1].to(device)

            # 3. Compute the cross-entropy loss on the local batch
            loss = F.cross_entropy(model(x), y)

            # 4. Clear the optimizer gradients
            optimizer.zero_grad(set_to_none=True)

            # 5. Backprop the loss
            loss.backward()

            # 6. Take a step of SGD to update the model parameters
            optimizer.step()

    return parameters_to_vector(model.parameters()).detach()
    ### END SOLUTION (1/3) ###


# Server Evaluation
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> Tuple[float, float]:
    """
    Score the global model on the held-out test set.

    Parameters
    ----------
    model : torch.nn.Module
        Global model.
    loader : torch.utils.data.DataLoader
        Test data (global).

    Returns
    -------
    loss : float
        Mean cross-entropy.
    accuracy : float
        Fraction of correctly classified samples.
    """
    ### SOLUTION (2/3): evaluation ###

    # 0. Set the model to evaluation mode
    model.eval()

    # 1. Initialization of loss and metrics
    correct = total = 0
    loss = 0.0

    # 2. Loop over the test loader
    for batch in loader:

        x, y = batch[0].to(device), batch[1].to(device)

        # pre-softmax logits
        logits = model(x)

        # loss
        loss += F.cross_entropy(logits, y, reduction="sum").item()

        # accuracy counters
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)

    return loss / total, correct / total
    ### END SOLUTION (2/3) ###

# One FedAvg round
def fed_round(
    global_model: nn.Module,
    w: Tensor,
    loaders: List[DataLoader],
    cfg: Cfg,
) -> Tensor:
    """
    One communication round, clients trained one after another.

    Parameters
    ----------
    global_model : torch.nn.Module
        Global model (only used to build the scratch model).
    w : torch.Tensor, shape (d,)
        Current global weights ``w^t``.
    loaders : list of torch.utils.data.DataLoader
        Loaders of the selected clients.
    cfg : Cfg
        Configuration.

    Returns
    -------
    torch.Tensor, shape (d,)
        New global weights ``w^{t+1}``: the average of the client models.
    """
    # 1. Scratch model, reused by all the clients (each one starts from the global weights w)
    local_model = copy.deepcopy(global_model)

    # 2. Broadcast w and train every client by SGD on its private loader
    Psi = torch.stack([local_train(local_model, w, loader, cfg) for loader in loaders])      # (m, d): row i = psi_i

    ### SOLUTION (3/3): aggregation ###
    # 3. Aggregate: w^{t+1} = (1/m) sum_i psi_i, the average of the rows of Psi (all clients hold the same amount of data)
    return Psi.mean(0)
    ### END SOLUTION (3/3) ###


def fedavg(
    cfg: Cfg,
    client_loaders: List[DataLoader],
    test_loader: DataLoader,
    round_fn=fed_round,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, list]]:
    """
    Server loop of FedAvg.

    Parameters
    ----------
    cfg : Cfg
        Configuration (``rounds``, ``n_agents``, ``client_frac``, ...).
    client_loaders : list of torch.utils.data.DataLoader
        One loader per client.
    test_loader : torch.utils.data.DataLoader
        Held-out test data of the server.
    round_fn : callable, optional
        Same signature as :func:`fed_round`; decides how the selected clients
        are trained and aggregated (e.g. server momentum, Fed-Nest).
    verbose : bool, optional
        Print one line every ``cfg.log_every`` rounds (default True).

    Returns
    -------
    model : torch.nn.Module
        Final global model.
    hist : dict of str to list
        Per-round ``round``, ``test_loss``, ``test_acc``, ``sec``.
    """
    seed_everything(cfg.seed)

    # instantiate the global model and flatten global weights w^0
    global_model = MLP(in_channels=cfg.in_channels, num_classes=cfg.num_classes).to(device)
    w = parameters_to_vector(global_model.parameters()).detach()

    rng = np.random.default_rng(cfg.seed + 1)
    n_sel = max(1, round(cfg.client_frac * cfg.n_agents))

    # initialize the history dictionary to store results
    hist = {"round": [], "test_loss": [], "test_acc": [], "sec": []}

    for r in range(1, cfg.rounds + 1):
        # time it
        t0 = time.perf_counter()

        # 0. Sample a subset of clients
        sel = np.sort(rng.choice(cfg.n_agents, n_sel, replace=False))

        # 1. Run one round of FedAvg with the selected clients
        w = round_fn(global_model, w, [client_loaders[k] for k in sel], cfg)

        # 2. Evaluate the new global model on the test set
        vector_to_parameters(w.clone(), global_model.parameters())

        te_loss, te_acc = evaluate(global_model, test_loader)

        hist["sec"].append(time.perf_counter() - t0)
        hist["round"].append(r)
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append(te_acc)

        if verbose and r % cfg.log_every == 0:
            print(f"round {r:3d} | clients {n_sel} | test loss {te_loss:.3f} | test acc {te_acc:.4f} | {hist['sec'][-1]:.1f}s")

    return global_model, hist
