import numpy as np

from tulsi import create_gaussian, create_random_gaussians, normalize_grid


def test_create_gaussian_uses_numpy_axis_order_in_two_dimensions():
    gaussian_grid = create_gaussian((5, 7), (2, 3), 1.0)

    assert gaussian_grid.shape == (5, 7)
    assert gaussian_grid.dtype == np.float32
    assert gaussian_grid[2, 3] == 1.0
    assert gaussian_grid[1, 3] == gaussian_grid[2, 2]


def test_create_gaussian_supports_three_and_four_dimensions():
    volume_grid = create_gaussian((3, 5, 7), (1, 2, 3), 1.0)
    four_dimensional_grid = create_gaussian((3, 3, 3, 3), (1, 1, 1, 1), 1.0)

    assert volume_grid.shape == (3, 5, 7)
    assert volume_grid[1, 2, 3] == 1.0
    assert four_dimensional_grid.shape == (3, 3, 3, 3)
    assert four_dimensional_grid[1, 1, 1, 1] == 1.0


def test_random_gaussians_are_reproducible_and_normalized():
    positive_grid = create_random_gaussians((9, 11), 5, 1.0, 3.0, mode="positive", random_seed=10)
    repeated_grid = create_random_gaussians((9, 11), 5, 1.0, 3.0, mode="positive", random_seed=10)
    negative_grid = create_random_gaussians((5, 7, 9), 5, 1.0, 3.0, mode="negative", random_seed=20)
    mixed_grid = create_random_gaussians((5, 7, 9), 5, 1.0, 3.0, mode="mixed", random_seed=30)

    assert np.array_equal(positive_grid, repeated_grid)
    assert np.isclose((positive_grid.min(), positive_grid.max()), (0.0, 1.0)).all()
    assert np.isclose((negative_grid.min(), negative_grid.max()), (-1.0, 0.0)).all()
    assert np.isclose((mixed_grid.min(), mixed_grid.max()), (-1.0, 1.0)).all()


def test_normalize_grid_rescales_integer_values():
    scalar_grid = np.array([[-100, 0, 100]], dtype=np.int8)
    normalized_grid = normalize_grid(scalar_grid, 0, 10)

    assert normalized_grid.dtype == np.float32
    assert np.array_equal(normalized_grid, [[0, 5, 10]])


def test_normalize_grid_maps_constant_values_to_lower_bound():
    scalar_grid = np.ones((3, 4))
    assert np.all(normalize_grid(scalar_grid, -1, 1) == -1)
