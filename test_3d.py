
import numpy as np
import plotly.io as pio

from visualization_3d import create_3d_figure

# Create a sample circular binary mask
y, x = np.ogrid[:256, :256]

mask = (
    (x - 128) ** 2 +
    (y - 128) ** 2 < 50 ** 2
).astype(np.uint8)

# Generate 3D visualization
fig = create_3d_figure(mask)

# Save interactive visualization
pio.write_html(
    fig,
    file="outputs/3d_test.html",
    auto_open=True
)

print("3D visualization generated successfully!")
