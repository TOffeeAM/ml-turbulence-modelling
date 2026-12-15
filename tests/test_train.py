import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from turbulence_model.FNN import FNN
from turbulence_model.plot_graphs import plot_graphs
from turbulence_model.train import load_data, main

DROPPED = ["V_ij3", "V_ij6", "V_ij7", "ReTotMean3", "ReTotMean6", "ReTotMean7"]
PLOTS = [
    "training_loss.png",
    "training_mse_loss.png",
    "training_normalised_loss.png",
    "c1vsI_1.png",
    "c1vsI_2.png",
    "c1_hist.png",
    "c1_contour.png",
    "mapping0.npy",
]


@pytest.fixture
def training_root(tmp_path, make_network_frame, preprocessed_dir):
    split_dir = preprocessed_dir / "20%_Data"
    split_dir.mkdir(parents=True)
    make_network_frame(64).drop(columns=DROPPED).to_csv(split_dir / "data_set.csv")
    return tmp_path / "Data"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    # A cwd without ./Data: outputs must follow root_path, not the old hardcoded location.
    path = tmp_path / "cwd"
    path.mkdir()
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def trained_model_dir(training_root, workdir):
    torch.manual_seed(0)
    main(
        epochs=2,
        train_batch_size=16,
        Heat_Exchanger_type="Heat Exchanger 1",
        High_Fedility_type="LES",
        Reynolds_Number="2243",
        dataset_choice="20percent",
        root_path=training_root,
    )
    return workdir / "weights" / "model_0_Heat Exchanger 1_2243"


def test_training_saves_a_loadable_model(trained_model_dir):
    model = FNN(n_inputs=2, n_outputs=1, num_hidden_layers=4, num_neurons=[5, 5, 5, 5])
    model.load_state_dict(torch.load(trained_model_dir / "fnn.pt", weights_only=True))
    output = model.forward(torch.rand(3, 2), model.num_neurons)
    assert torch.isfinite(output).all()


def test_training_records_resolved_default_arguments(trained_model_dir):
    arguments = json.loads((trained_model_dir / "train_arguments.json").read_text())
    assert arguments["input_feature_list"] == ["I_1", "I_2"]
    assert arguments["num_neurons"] == [5, 5, 5, 5]
    assert arguments["output_clamp_range"] == {"min": None, "max": None}
    assert arguments["output_feature_list"][0] == "k"


def test_training_writes_plots(trained_model_dir):
    for name in PLOTS:
        assert (trained_model_dir / name).is_file(), name


def test_input_histograms_follow_root_path(trained_model_dir, training_root):
    assert (training_root / "I_1.png").is_file()
    assert (training_root / "I_2.png").is_file()


def test_load_data_closes_histogram_figures(training_root, preprocessed_dir):
    # Leaked figures became pyplot's "current" figure, so later training plots were drawn on top of them.
    load_data(
        str(preprocessed_dir),
        "20percent",
        "cpu",
        train_batch_size=16,
        valid_batch_size=16,
        input_feature_list=["I_1", "I_2"],
        output_feature_list=["k", "V_ij0", "ReTotMean0", "ReTotMean8"],
        data_cut_off=True,
        root_path=str(training_root),
    )
    assert plt.get_fignums() == []


@pytest.fixture
def plot_inputs(tmp_path):
    rng = np.random.default_rng(7)
    n_points, epochs = 20, 2
    return {
        "model_path": str(tmp_path),
        "model_id": 0,
        "train_loss_data": [1.0, 0.5],
        "train_norm_loss_list": [0.9, 0.4],
        "train_norm_loss_by_component_list": [rng.random(6) for _ in range(epochs)],
        "train_loss_by_component_list": [rng.random(6) for _ in range(epochs)],
        "epoch": epochs - 1,
        "epoch_list": np.arange(epochs),
        # Mirrors train.py: model outputs of shape (batch, 1) converted with .tolist().
        "c1_all": rng.normal(size=(n_points, 1)).tolist(),
        "input_feature_list": ["I_1", "I_2"],
        "input_feature_1_all": rng.random(n_points).tolist(),
        "input_feature_2_all": rng.random(n_points).tolist(),
    }


def test_c1_histogram_plots_model_outputs(plot_inputs, monkeypatch):
    histogram_data = []
    original_hist = plt.hist

    def spy_hist(data, *args, **kwargs):
        histogram_data.append(np.asarray(data))
        return original_hist(data, *args, **kwargs)

    monkeypatch.setattr(plt, "hist", spy_hist)
    plot_graphs(**plot_inputs)

    assert len(histogram_data) == 1
    np.testing.assert_array_equal(histogram_data[0], np.ravel(plot_inputs["c1_all"]))


def test_each_plot_is_saved_once(plot_inputs, monkeypatch):
    saved = Counter()
    original_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        saved[Path(fname).name] += 1
        return original_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)
    plot_graphs(**plot_inputs)

    assert saved == Counter({name: 1 for name in PLOTS if name.endswith(".png")})
