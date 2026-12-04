"""Solution of Exercise 3: Federated Nesterov (Fed-Nest).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import vector_to_parameters
from torch.utils.data import DataLoader

from exercise_2 import device


def local_train_nag(model: nn.Module, w: Tensor, m: Tensor, loader: DataLoader, cfg: Cfg, beta: float):
    """
    Client update with Nesterov momentum on the local loss: ``cfg.local_epochs`` epochs of
    ``m <- beta*m - lr*g ;  z <- z + beta*m - lr*g`` (g = mini-batch gradient at z), starting from (w, m).
    Returns the new model ``z`` and the new momentum ``m``, both of shape (d,).
    """
    # make private copies
    ### SOLUTION (1/3): local Nesterov training ###
    z, m = w.clone(), m.clone()  
    # load the model parameters with the current z                                 
    vector_to_parameters(z, model.parameters())      

    # training loop
    model.train()

    for _ in range(cfg.local_epochs):
        for batch in loader:

            x, y = batch[0].to(device), batch[1].to(device)

            model.zero_grad(set_to_none=True)

            F.cross_entropy(model(x), y).backward()

            g = torch.cat([p.grad.reshape(-1) for p in model.parameters()])    # flat gradient, shape (d,)
            
            with torch.no_grad():
                m.mul_(beta).sub_(cfg.lr * g)                      # m <- beta m - lr g
                z.add_(beta * m - cfg.lr * g)                      # z <- z + beta m - lr g   (in place: the model moves too)
    return z, m
    ### END SOLUTION (1/3) ###


class FedNest:
    ''' Fed-Nest: every client runs Nesterov steps on its own loss; the server averages the models AND the momenta.
    One object per run: it stores the aggregated momentum m^t.'''
    def __init__(self, beta=0.9):
        ### SOLUTION (2/3): initialization ###
        self.beta, self.m = beta, None
        ### END SOLUTION (2/3) ###

    def __call__(self, global_model, w, loaders, cfg):
        ### SOLUTION (3/3): one round of Fed-Nest ###
        if self.m is None:
            self.m = torch.zeros_like(w)                           # m^0 = 0
        local_model = copy.deepcopy(global_model)
        out = [local_train_nag(local_model, w, self.m, l, cfg, self.beta) for l in loaders]
        Z, M = torch.stack([o[0] for o in out]), torch.stack([o[1] for o in out])      # (m, d) each
        self.m = M.mean(0)                                         # m^{t+1} = average of the client momenta
        return Z.mean(0)                                           # w^{t+1} = average of the client models
        ### END SOLUTION (3/3) ###
