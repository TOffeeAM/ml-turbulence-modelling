import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from turbulence_model.data_filtering import main

N_ROWS = 200
K_THRESHOLD = 0.1
CUTOFFS = {"I_1": 0.95, "I_2": 0.9}
SPLITS = {"5%_Data": 0.05, "20%_Data": 0.2, "50%_Data": 0.5, "100%_Data": 1.0}
DROPPED = ["V_ij3", "V_ij6", "V_ij7", "ReTotMean3", "ReTotMean6", "ReTotMean7"]
NORMALISED = ["I_1", "I_2", "V_R", "R_T", "T_I"]


@pytest.fixture
def raw_frame(make_network_frame, preprocessed_dir):
    frame = make_network_frame(N_ROWS)
    preprocessed_dir.mkdir(parents=True)
    frame.to_csv(preprocessed_dir / "Neural_Network_data.csv")
    return frame


@pytest.fixture
def run_filtering(tmp_path, monkeypatch):
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    def run():
        main(
            Heat_Exchanger_type="Heat Exchanger 1",
            High_Fedility_type="LES",
            Reynolds_Number="2243",
            cutoffs=CUTOFFS,
            k_threshold=K_THRESHOLD,
            root_path=tmp_path / "Data",
        )
        return workdir

    return run


def expected_row_count(frame):
    k = frame["k"].to_numpy()
    kept = frame[(k - k.min()) / (k.max() - k.min()) > K_THRESHOLD]
    within = np.ones(len(kept), dtype=bool)
    for column, cutoff in CUTOFFS.items():
        within &= kept[column].to_numpy() <= np.quantile(kept[column].to_numpy(), cutoff)
    return int(within.sum())


def read_split(preprocessed_dir, name):
    return pd.read_csv(preprocessed_dir / name / "data_set.csv", index_col=0)


def test_writes_train_splits_of_filtered_data(raw_frame, run_filtering, preprocessed_dir):
    run_filtering()

    n_filtered = expected_row_count(raw_frame)
    assert 0 < n_filtered < N_ROWS
    for name, fraction in SPLITS.items():
        split = read_split(preprocessed_dir, name)
        assert len(split) == int(n_filtered * fraction), name
        assert not set(DROPPED) & set(split.columns)


def test_normalises_input_features_and_keeps_k_scale(raw_frame, run_filtering, preprocessed_dir):
    run_filtering()

    full = read_split(preprocessed_dir, "100%_Data")
    for column in NORMALISED:
        assert full[column].min() == pytest.approx(0.0, abs=1e-12)
        assert full[column].max() == pytest.approx(1.0)

    k = raw_frame["k"]
    assert full["k"].min() > k.min() + K_THRESHOLD * (k.max() - k.min()) - 1e-12
    assert full["k"].max() <= k.max() + 1e-12


def test_outputs_go_under_root_path_not_cwd(raw_frame, run_filtering, preprocessed_dir):
    workdir = run_filtering()

    assert list(workdir.iterdir()) == []
    arguments = json.loads((preprocessed_dir / "data_filtering_arguments.json").read_text())
    assert arguments["cutoffs"] == CUTOFFS
    for column in raw_frame.columns:
        assert (preprocessed_dir / f"{column}_prefilter.png").is_file()
        assert (preprocessed_dir / f"{column}_postfilter.png").is_file()


def test_closes_histogram_figures(raw_frame, run_filtering):
    run_filtering()
    assert plt.get_fignums() == []
