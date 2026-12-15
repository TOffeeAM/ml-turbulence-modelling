import pytest
import torch

from turbulence_model.train import dds, mse_loss_per_component, normalized_loss, weights


def test_normalized_loss_is_mean_relative_error():
    predicted = torch.tensor([[1.5, 1.0], [2.0, 3.0]])
    real = torch.tensor([[1.0, 2.0], [4.0, 3.0]])
    # Relative errors: [[0.5, 0.5], [0.5, 0.0]]
    mean_all, per_component = normalized_loss(predicted, real)
    assert mean_all.item() == pytest.approx(0.375)
    torch.testing.assert_close(per_component, torch.tensor([0.5, 0.25]))


def test_mse_loss_per_component_averages_over_samples():
    predicted = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    real = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    # Squared errors: [[1, 4], [4, 9]]
    torch.testing.assert_close(mse_loss_per_component(predicted, real), torch.tensor([2.5, 6.5]))


def test_weights_are_inverse_sqrt_of_absolute_component_means():
    stresses = torch.tensor([[1.0, 4.0], [3.0, -12.0]])
    # Column means: [2, -4]  ->  sqrt(|1 / mean|) = [sqrt(0.5), 0.5]
    torch.testing.assert_close(weights(stresses), torch.tensor([0.5**0.5, 0.5]))


def test_dataset_pairs_features_with_targets():
    x = torch.arange(6.0).reshape(3, 2)
    y = torch.arange(3.0)
    dataset = dds(x, y)
    assert len(dataset) == 3
    features, target = dataset[1]
    torch.testing.assert_close(features, torch.tensor([2.0, 3.0]))
    assert target.item() == 1.0
