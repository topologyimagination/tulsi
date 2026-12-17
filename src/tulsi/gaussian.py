import numpy as np


def create_gaussian(grid_shape, gaussian_center, gaussian_sigma):
    coordinate_grids = np.ogrid[tuple(slice(axis_size) for axis_size in grid_shape)]
    squared_distances = sum((coordinate_grid - center_coordinate) ** 2 for coordinate_grid, center_coordinate in zip(coordinate_grids, gaussian_center))
    return np.exp(-squared_distances / (2 * gaussian_sigma**2)).astype(np.float32)


def normalize_grid(scalar_grid, grid_minimum, grid_maximum):
    current_minimum = float(scalar_grid.min())
    current_maximum = float(scalar_grid.max())
    if current_minimum == current_maximum:
        return np.full(scalar_grid.shape, grid_minimum, dtype=np.float32)
    normalized_grid = (scalar_grid - current_minimum) / (current_maximum - current_minimum)
    return (normalized_grid * (grid_maximum - grid_minimum) + grid_minimum).astype(np.float32)


def create_random_gaussians(grid_shape, gaussian_count, minimum_sigma, maximum_sigma, mode="positive", random_seed=None):
    random_generator = np.random.default_rng(random_seed)
    combined_gaussian_grid = np.zeros(grid_shape, dtype=np.float32)
    mode_parameters = {
        "positive": ((1,), (0.0, 1.0)),
        "negative": ((-1,), (-1.0, 0.0)),
        "mixed": ((1, -1), (-1.0, 1.0)),
    }
    gaussian_sign_choices, normalized_value_range = mode_parameters[mode]
    gaussian_signs = random_generator.choice(gaussian_sign_choices, size=gaussian_count)

    for gaussian_sign in gaussian_signs:
        gaussian_center = tuple(random_generator.integers(0, axis_size) for axis_size in grid_shape)
        gaussian_sigma = random_generator.uniform(minimum_sigma, maximum_sigma)
        combined_gaussian_grid += gaussian_sign * create_gaussian(grid_shape, gaussian_center, gaussian_sigma)

    grid_minimum, grid_maximum = normalized_value_range
    return normalize_grid(combined_gaussian_grid, grid_minimum, grid_maximum)
