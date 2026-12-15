import matplotlib

# Headless backend: the code under test only saves figures to disk.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

HEAT_EXCHANGER = "Heat Exchanger 1"
FIDELITY = "LES"
REYNOLDS = "2243"
HIGH_FIDELITY_DIR = "High_Fedility"
FROZEN_DIR = "Frozen_K_Omega"

_FOAM_TYPES = {
    1: ("volScalarField", "scalar"),
    3: ("volVectorField", "vector"),
    6: ("volSymmTensorField", "symmTensor"),
    9: ("volTensorField", "tensor"),
}


def write_foam_field(directory, name, values):
    """Write ``values`` as an ASCII OpenFOAM internal field file readable by fluidfoam."""
    values = np.asarray(values, dtype=float)
    n_components = 1 if values.ndim == 1 else values.shape[1]
    foam_class, list_type = _FOAM_TYPES[n_components]
    if n_components == 1:
        body = "\n".join(repr(float(v)) for v in values)
    else:
        body = "\n".join("(" + " ".join(repr(float(c)) for c in row) + ")" for row in values)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        "FoamFile\n{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {foam_class};\n"
        f"    object      {name};\n"
        "}\n\n"
        "dimensions      [0 0 0 0 0 0 0];\n\n"
        f"internalField   nonuniform List<{list_type}> \n{len(values)}\n(\n{body}\n)\n;\n\n"
        "boundaryField\n{\n}\n"
    )


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def foam_fields(rng):
    """Physically plausible raw fields for a small case (all divisors strictly positive)."""
    n_cells = 25
    return {
        "k": rng.uniform(0.1, 1.0, n_cells),
        "omega": rng.uniform(1.0, 5.0, n_cells),
        "WallDistance": rng.uniform(1e-3, 1e-1, n_cells),
        "UMean": rng.uniform(0.5, 2.0, (n_cells, 3)),
        "strainRateMean": rng.normal(size=(n_cells, 6)),
        "omegaTensorMean": rng.normal(size=(n_cells, 9)),
        "ReTotMean": rng.normal(size=(n_cells, 9)),
    }


@pytest.fixture
def foam_case(tmp_path, foam_fields):
    """Raw OpenFOAM case in the directory layout ``preprocess.main`` expects."""
    root = tmp_path / "Data"
    raw = root / HEAT_EXCHANGER / FIDELITY / REYNOLDS / "raw"
    folders = {
        "k": FROZEN_DIR,
        "omega": FROZEN_DIR,
        "WallDistance": FROZEN_DIR,
        "strainRateMean": FROZEN_DIR,
        "omegaTensorMean": FROZEN_DIR,
        "UMean": HIGH_FIDELITY_DIR,
        "ReTotMean": HIGH_FIDELITY_DIR,
    }
    for name, values in foam_fields.items():
        write_foam_field(raw / folders[name], name, values)
    return root


def make_network_dataframe(rng, n_rows):
    """A frame with every column ``preprocess.main`` produces, in the same order."""
    columns = {
        "T_I": rng.uniform(0.01, 1.0, n_rows),
        "k": rng.uniform(0.1, 1.0, n_rows),
        "R_T": rng.uniform(1.0, 100.0, n_rows),
        "I_1": rng.uniform(0.0, 10.0, n_rows),
        "I_2": rng.uniform(0.0, 10.0, n_rows),
        "V_R": rng.uniform(1.0, 50.0, n_rows),
    }
    for prefix in ("V_ij", "ReTotMean"):
        for i in range(9):
            # Keep the values away from zero: training divides by the Reynolds stresses.
            columns[f"{prefix}{i}"] = rng.uniform(0.5, 1.5, n_rows) * rng.choice([-1.0, 1.0], n_rows)
    return pd.DataFrame(columns)


@pytest.fixture
def make_network_frame(rng):
    return lambda n_rows: make_network_dataframe(rng, n_rows)


@pytest.fixture
def foam_writer():
    return write_foam_field


@pytest.fixture
def preprocessed_dir(tmp_path):
    return tmp_path / "Data" / HEAT_EXCHANGER / FIDELITY / REYNOLDS / "preprocessed"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
