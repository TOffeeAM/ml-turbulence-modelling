import numpy as np
import pandas as pd
import pytest

from turbulence_model.preprocess import main

NU = 1.5e-5
EXPECTED_COLUMNS = [
    "T_I",
    "k",
    "R_T",
    "I_1",
    "I_2",
    "V_R",
    *(f"V_ij{i}" for i in range(9)),
    *(f"ReTotMean{i}" for i in range(9)),
]


def run_preprocess(root, **kwargs):
    main(root_path=str(root), source_dir="Heat Exchanger 1", type="LES", reynolds_number="2243", **kwargs)


def read_output(preprocessed_dir):
    return pd.read_csv(preprocessed_dir / "Neural_Network_data.csv", index_col=0)


def full_symmetric(components):
    """Build (n, 3, 3) tensors from OpenFOAM symmTensor components (xx xy xz yy yz zz)."""
    xx, xy, xz, yy, yz, zz = components.T
    return np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], -2)


def test_writes_features_computed_from_raw_fields(foam_case, foam_fields, preprocessed_dir):
    run_preprocess(foam_case, nu=NU)

    output = read_output(preprocessed_dir)
    assert list(output.columns) == EXPECTED_COLUMNS
    assert len(output) == len(foam_fields["k"])

    k, omega = foam_fields["k"], foam_fields["omega"]
    np.testing.assert_allclose(output["k"], k)
    np.testing.assert_allclose(output["R_T"], foam_fields["WallDistance"] * np.sqrt(k) / NU)
    np.testing.assert_allclose(output["V_R"], k / (omega * NU))
    assert np.isfinite(output["T_I"]).all()

    strain = full_symmetric(foam_fields["strainRateMean"])
    deviatoric = strain - np.trace(strain, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    normalised_strain = deviatoric / omega[:, None, None]
    np.testing.assert_allclose(output["I_1"], (normalised_strain**2).sum(axis=(1, 2)))
    np.testing.assert_allclose(output[[f"V_ij{i}" for i in range(9)]], normalised_strain.reshape(-1, 9))

    normalised_rotation = foam_fields["omegaTensorMean"] / omega[:, None]
    np.testing.assert_allclose(output["I_2"], (normalised_rotation**2).sum(axis=1))

    np.testing.assert_allclose(output[[f"ReTotMean{i}" for i in range(9)]], foam_fields["ReTotMean"])


def test_prompts_for_viscosity_when_not_given(foam_case, preprocessed_dir, monkeypatch):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or str(NU))

    run_preprocess(foam_case)

    assert len(prompts) == 1
    assert (preprocessed_dir / "Neural_Network_data.csv").is_file()


def test_rejects_fields_with_inconsistent_cell_counts(foam_case, foam_fields, foam_writer):
    frozen = foam_case / "Heat Exchanger 1" / "LES" / "2243" / "raw" / "Frozen_K_Omega"
    foam_writer(frozen, "omega", foam_fields["omega"][:-1])

    with pytest.raises(ValueError, match="Inconsistent data load: variable omega"):
        run_preprocess(foam_case, nu=NU)
