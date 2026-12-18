# Tulsi

[Interactive example](https://topologyimagination.github.io/) · [PyPI](https://pypi.org/project/tulsi/)

Generate multidimensional scalar fields with NumPy. Use a single Gaussian to test a filter, or combine seeded peaks and valleys to compare algorithms on the same input.

```bash
python -m pip install tulsi
```

## Generate a test field

```python
import tulsi

scalar_grid = tulsi.create_random_gaussians((80, 224), 9, 6, 14, random_seed=42)
```

This field combines nine Gaussian peaks with standard deviations between 6 and 14 grid cells.

![Nine Gaussian peaks on an 80 by 224 grid, with white contours at equal field values.](https://raw.githubusercontent.com/topologyimagination/tulsi/main/examples/gaussians.png)

All three functions return NumPy arrays with dtype `float32`. Coordinates follow NumPy axis order, so a 2D center is given as `(row, column)`.

## Control the center and width

```python
peak = tulsi.create_gaussian((81, 121), (40, 60), 12)
volume = tulsi.create_gaussian((33, 65, 65), (16, 32, 32), 5)
```

The last argument is the standard deviation along each axis, in grid cells. The value at the center is 1 when the center falls on a grid point.

## Combine peaks and valleys

```python
terrain = tulsi.create_random_gaussians((128, 128), 10, 3, 12, mode="mixed", random_seed=42)
height = tulsi.normalize_grid(terrain, 0, 100)
```

| Mode | Gaussian signs | Output range |
| --- | --- | --- |
| `positive` (default) | Positive | 0 to 1 |
| `negative` | Negative | −1 to 0 |
| `mixed` | Randomly positive or negative | −1 to 1 |

`normalize_grid` rescales the smallest and largest values to the requested bounds and preserves the shape. A constant grid maps to the lower bound.

## Plot the field

Matplotlib is optional. To see the first example in color, install it with `python -m pip install matplotlib` and run the following after generating `scalar_grid`.

```python
import matplotlib.pyplot as plt

plt.imshow(scalar_grid, cmap="viridis")
plt.colorbar(label="Field value")
plt.show()
```

The source distribution includes a full-color contour plot and the script to reproduce it in `examples/`.
