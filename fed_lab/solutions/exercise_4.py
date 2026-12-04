"""Solution of Exercise 4: Decentralized FedAvg (a `round_fn` for `fedavg`, without server).

The local update is the `local_train` of Exercise 2.
"""
from __future__ import annotations

import copy

import networkx as nx
import numpy as np
import torch

from exercise_2 import device, local_train


class DecentralizedFedAvg:
    '''Exercise 4: Decentralized FedAvg: a round_fn without server. Each client keeps its own model and mixes it with its neighbours, V <- W V.
    Needs full participation (client i = node i of the graph).'''
    def __init__(self, G, eps=None):
        ### SOLUTION (1/2): mixing matrix ###
        assert nx.is_connected(G), "consensus needs a connected graph (lambda_2(L) > 0)"
        A = nx.to_numpy_array(G)                                        # adjacency matrix
        L = np.diag(A.sum(1)) - A                                       # L = D - A
        self.lam_max = np.linalg.eigvalsh(L)[-1]                        # Lipschitz constant of the gradient x -> L x
        self.eps = 1.0 / self.lam_max if eps is None else eps
        assert 0 < self.eps < 2.0 / self.lam_max, f"eps must be in (0, {2.0 / self.lam_max:.3f})"
        self.W = torch.tensor(np.eye(len(L)) - self.eps * L, dtype=torch.float32, device=device)
        self.V, self.disagreement = None, []
        ### END SOLUTION (1/2) ###

    def __call__(self, global_model, w, loaders, cfg):
        assert len(loaders) == self.W.shape[0], "decentralized FedAvg needs all the clients at every round (client_frac = 1)"
        if self.V is None:
            self.V = w.repeat(len(loaders), 1)                          # common w^0 (N, d), then every client keeps its own model

        # 1: Each agent initializes its local model
        local_model = copy.deepcopy(global_model)

        # 2: Local Training on private loaders (row i of V is the model of client i)
        Psi = torch.stack([local_train(local_model, self.V[i], l, cfg) for i, l in enumerate(loaders)])    # (N, d)

        # 3: Communication over the graph: each agent mixes its model with its neighbors
        ### SOLUTION (2/2): mixing ###
        self.V = self.W @ Psi                                                                              # V <- W Psi
        avg = self.V.mean(0)                                                                               # model we evaluate

        # 4: Compute the disagreement metric (mean squared distance to the average model)
        self.disagreement.append(((self.V - avg) ** 2).sum(1).mean().item())
        return avg
        ### END SOLUTION (2/2) ###
