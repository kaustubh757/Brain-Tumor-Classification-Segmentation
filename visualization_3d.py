
import numpy as np
import plotly.graph_objects as go

from skimage.measure import marching_cubes
from skimage.transform import resize


def create_3d_figure(mask, depth=10):
    """
    Creates an interactive 3D extrusion from a 2D binary
    segmentation mask.

    Note: This is an illustrative extrusion, not a true
    anatomical 3D reconstruction.
    """

    mask = np.asarray(mask)

    # Convert mask to binary
    mask = mask > 0

    # Handle empty predictions
    if not np.any(mask):
        fig = go.Figure()
        fig.add_annotation(
            text="No segmented region detected",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=18)
        )
        fig.update_layout(
            title="3D Tumor Visualization",
            height=600
        )
        return fig

    # Resize mask to reduce 3D rendering complexity
    mask = resize(
        mask.astype(np.float32),
        (128, 128),
        order=0,
        preserve_range=True,
        anti_aliasing=False
    ) > 0.5

    # Extrude the 2D mask along the depth axis
    volume = np.repeat(
        mask[np.newaxis, :, :],
        depth,
        axis=0
    )

    # Pad volume so marching cubes creates closed surfaces
    volume = np.pad(
        volume.astype(np.float32),
        pad_width=1,
        mode="constant",
        constant_values=0
    )

    # Generate 3D surface mesh
    vertices, faces, normals, values = marching_cubes(
        volume,
        level=0.5
    )

    # Extract mesh coordinates
    x = vertices[:, 2]
    y = vertices[:, 1]
    z = vertices[:, 0]

    # Create interactive 3D mesh
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color="tomato",
                opacity=0.9,
                flatshading=True,
                name="Predicted segmentation"
            )
        ]
    )

    fig.update_layout(
        title="3D Tumor Segmentation Visualization",
        scene=dict(
            xaxis_title="Width",
            yaxis_title="Height",
            zaxis_title="Extrusion Depth",
            aspectmode="data",
            bgcolor="rgb(20, 20, 30)"
        ),
        height=650,
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return fig
