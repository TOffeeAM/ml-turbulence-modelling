import pytest
import torch

from turbulence_model.FNN import FNN


@pytest.fixture
def model():
    torch.manual_seed(0)
    return FNN(n_inputs=2, n_outputs=1, num_hidden_layers=3, num_neurons=[8, 6, 4])


def test_layers_are_chained_with_matching_sizes(model):
    layers = [model.fc1, model.fc2, model.fc3, model.fc4]
    assert [(layer.in_features, layer.out_features) for layer in layers] == [(2, 8), (8, 6), (6, 4), (4, 1)]
    assert not hasattr(model, "fc5")


def test_forward_returns_one_output_per_sample(model):
    features = torch.rand(5, 2)
    output = model.forward(features, model.num_neurons)
    assert output.shape == (5, 1)


def test_gradients_reach_every_parameter(model):
    output = model.forward(torch.rand(5, 2), model.num_neurons)
    output.sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
