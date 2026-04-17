import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForwardNetwork(nn.Module):
    def __init__(self, input_dim, output_dim) -> None:
        super(FeedForwardNetwork, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.layer1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(64, 64)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Linear(64, output_dim)

    def forward(self, obs: torch.Tensor):

        x = obs

        out = torch.tanh(
            self.layer3(self.relu2(self.layer2(self.relu1(self.layer1(x)))))
        )

        return out * 2.0
