import numpy as np
import pytest

from turbulence_model.preprocess import magnitude, orderofMag, symm_tensor_convert, variable_size


def test_magnitude_is_row_wise_sum_of_squares():
    np.testing.assert_allclose(magnitude(np.array([[3.0, 4.0], [1.0, 2.0]])), [25.0, 5.0])


@pytest.mark.parametrize(
    ("number", "expected"),
    [(1, 0), (9.99, 0), (10, 1), (1000, 3), (1e6, 6), (1234.5, 3), (0.05, -2), (0.001, -3)],
)
def test_order_of_magnitude(number, expected):
    # Exact powers of ten (1000, 1e6) regressed with math.log(x, 10) rounding below the integer.
    assert orderofMag(number) == expected


@pytest.mark.parametrize(
    ("field_type", "size"),
    [("scalar", 1), ("vector", 3), ("symmetry_tensor", 6), ("tensor", 9)],
)
def test_variable_size(field_type, size):
    assert variable_size(field_type) == size


def test_symm_tensor_convert_expands_to_full_symmetric_tensor():
    # OpenFOAM symmTensor component order: xx xy xz yy yz zz
    xx, xy, xz, yy, yz, zz = 1.0, 2.0, 3.0, 4.0, 5.0, 6.0
    full = symm_tensor_convert(np.array([[xx, xy, xz, yy, yz, zz]]))
    expected = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    np.testing.assert_array_equal(full.reshape(3, 3), expected)
