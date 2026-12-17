from pathlib import Path

import matplotlib.pyplot as plt

import tulsi

scalar_grid = tulsi.create_random_gaussians((80, 224), 9, 6, 14, random_seed=42)

figure, axes = plt.subplots(figsize=(10, 4), layout="constrained")
image = axes.imshow(scalar_grid, cmap="viridis", interpolation="bicubic")
axes.contour(scalar_grid, levels=[0.2, 0.4, 0.6, 0.8], colors="white", linewidths=0.8, alpha=0.7)
axes.set_axis_off()
figure.colorbar(image, ax=axes, orientation="horizontal", aspect=55, pad=0.04)
figure.savefig(Path(__file__).with_name("gaussians.png"), dpi=160, bbox_inches="tight")
