"""Solution of Exercise 1: the MLP."""
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MLP(nn.Module):
    """
    Small fully connected network for image classification (the "2NN" of
    McMahan et al.).

    The images are flattened and passed through two Linear-ReLU blocks (200 and
    200 units), followed by a linear classifier. There are no normalization
    layers, hence no buffers: the whole model state is made of parameters, and
    FedAvg only has to average them.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for MNIST).
    num_classes : int
        Number of output classes (10 for MNIST).
    hidden_dims : tuple of int, optional
        Width of the two hidden layers (default: ``(200, 200)``).
    image_size : int, optional
        Height and width of the (square) input images (default: 28).
    """

    ### SOLUTION (Exercise 1): the MLP ###
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        hidden_dims: tuple = (200, 200),
        image_size: int = 28,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.image_size = image_size

        h1, h2 = hidden_dims

        self.fc1 = nn.Linear(in_channels * image_size ** 2, h1)
        self.fc2 = nn.Linear(h1, h2)

        '''
        or:
        self.net = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(in_channels * image_size ** 2, h1), nn.ReLU(),
                    nn.Linear(h1, h2), nn.ReLU(),
                    nn.Linear(h2, num_classes),
                )
        '''

        self.fc = nn.Linear(h2, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """
        Compute the class logits.

        Parameters
        ----------
        x : torch.Tensor
            Batch of images of shape ``(B, in_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, num_classes)``.
        """
        x = x.flatten(1)                                           # (B, in_channels * H * W)
        x = F.relu(self.fc2(F.relu(self.fc1(x))))                                    # (B, h2)

        # or: x = self.net(x)  # (B, num_classes)
        return self.fc(x)
    ### END SOLUTION (Exercise 1) ###
