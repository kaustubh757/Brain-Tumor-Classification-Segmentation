import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go

from PIL import Image
from torchvision import models, transforms

from models.resunet import ResUNet
from visualization_3d import create_3d_figure


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Brain Tumor AI Analysis",
    page_icon="🧠",
    layout="wide"
)

# ==========================================
# PATHS AND DEVICE
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEGMENTATION_CHECKPOINT = Path(
    "outputs/ddl/ddl_best_model.pth"
)

CLASSIFICATION_CHECKPOINT = Path(
    "outputs/best_classifier.pth"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}

.title {
    font-size: 36px;
    font-weight: 700;
    color: #58a6ff;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #aab4c3;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: #1c2333;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="title">🧠 Brain Tumor AI Analysis System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Tumor Classification and Segmentation using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# LOAD BOTH TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    # Check checkpoint availability
    if not SEGMENTATION_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Segmentation checkpoint missing: "
            f"{SEGMENTATION_CHECKPOINT}"
        )

    if not CLASSIFICATION_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Classification checkpoint missing: "
            f"{CLASSIFICATION_CHECKPOINT}"
        )

    # Load segmentation model
    seg_checkpoint = torch.load(
        SEGMENTATION_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    segmentation_model = ResUNet().to(DEVICE)

    segmentation_model.load_state_dict(
        seg_checkpoint["model_state_dict"]
    )

    segmentation_model.eval()

    segmentation_size = seg_checkpoint.get(
        "image_size", 256
    )

    # Load classification checkpoint
    cls_checkpoint = torch.load(
        CLASSIFICATION_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = cls_checkpoint["class_names"]
    classification_size = cls_checkpoint["image_size"]

    # Rebuild ResNet18 classifier
    classification_model = models.resnet18(
        weights=None
    )

    classification_model.fc = nn.Linear(
        classification_model.fc.in_features,
        len(class_names)
    )

    classification_model.load_state_dict(
        cls_checkpoint["model_state_dict"]
    )

    classification_model = classification_model.to(DEVICE)
    classification_model.eval()

    return (
        segmentation_model,
        segmentation_size,
        classification_model,
        classification_size,
        class_names
    )


# ==========================================
# CLASSIFICATION PREPROCESSING
# ==========================================

def classify_image(
    image,
    model,
    image_size,
    class_names
):

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

    predicted_index = int(
        probabilities.argmax().item()
    )

    predicted_class = class_names[predicted_index]

    confidence = float(
        probabilities[predicted_index].item()
    ) * 100

    class_probabilities = {
        class_names[i]: float(probabilities[i].item()) * 100
        for i in range(len(class_names))
    }

    return (
        predicted_class,
        confidence,
        class_probabilities
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Model Information")

st.sidebar.success("Deep Delta (DDL) + ResNet18")

st.sidebar.write("**Dataset:** BRISC MRI")
st.sidebar.write("**Segmentation:** Deep Delta Learning (DDL)")
st.sidebar.write("**Classification:** ResNet18")
st.sidebar.write("**Classification classes:** 4")
st.sidebar.write("**Processing device:** " + str(DEVICE))

st.sidebar.divider()

st.sidebar.subheader("Segmentation Test Performance")

st.sidebar.metric("Dice Score", "81.75%")
st.sidebar.metric("IoU", "72.51%")
st.sidebar.metric("Precision", "86.12%")
st.sidebar.metric("Recall", "81.71%")

st.sidebar.divider()

st.sidebar.subheader("Classification Test Performance")

st.sidebar.metric("Test Accuracy", "98.40%")
st.sidebar.metric("Macro F1-score", "98.55%")

st.sidebar.caption(
    "Metrics are from the project's held-out BRISC test evaluations."
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("📤 Upload Brain MRI")

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# SEGMENTATION THRESHOLD
# ==========================================

threshold = st.slider(
    "Segmentation threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)


# ==========================================
# PROCESS IMAGE
# ==========================================

if uploaded_file is not None:

    try:

        with st.spinner("Loading AI models and analyzing MRI..."):

            (
                segmentation_model,
                segmentation_size,
                classification_model,
                classification_size,
                class_names
            ) = load_models()

            # Read uploaded image
            original_image = Image.open(
                uploaded_file
            ).convert("L")

            original_size = original_image.size

            # ==================================
            # TUMOR CLASSIFICATION
            # ==================================

            predicted_class, confidence, class_probabilities = (
                classify_image(
                    original_image,
                    classification_model,
                    classification_size,
                    class_names
                )
            )

            # ==================================
            # SEGMENTATION PREPROCESSING
            # ==================================

            resized_image = original_image.resize(
                (segmentation_size, segmentation_size),
                Image.Resampling.BILINEAR
            )

            image_array = np.asarray(
                resized_image,
                dtype=np.float32
            ) / 255.0

            mean = image_array.mean()
            std = image_array.std()

            image_array = (
                image_array - mean
            ) / (std + 1e-8)

            image_array = np.clip(
                image_array,
                -5.0,
                5.0
            )

            image_tensor = torch.from_numpy(
                image_array
            ).unsqueeze(0).unsqueeze(0).float()

            image_tensor = image_tensor.to(DEVICE)

            # ==================================
            # SEGMENTATION PREDICTION
            # ==================================

            with torch.inference_mode():

                logits = segmentation_model(image_tensor)

                probabilities = torch.sigmoid(
                    logits
                )[0, 0].cpu().numpy()

            # Binary mask
            binary_mask = (
                probabilities >= threshold
            ).astype(np.uint8) * 255

            # Resize mask to original image size
            mask_image = Image.fromarray(
                binary_mask
            ).resize(
                original_size,
                Image.Resampling.NEAREST
            )

            probability_image = Image.fromarray(
                (probabilities * 255).astype(np.uint8)
            ).resize(
                original_size,
                Image.Resampling.BILINEAR
            )

            # ==================================
            # OVERLAY GENERATION
            # ==================================

            original_rgb = original_image.convert("RGB")

            overlay = np.array(original_rgb).copy()

            mask_array = np.array(mask_image) > 0

            overlay[mask_array] = (
                0.35 * overlay[mask_array]
                + 0.65 * np.array([255, 70, 70])
            ).astype(np.uint8)

            overlay_image = Image.fromarray(overlay)

            # ==================================
            # PIXEL STATISTICS
            # ==================================

            tumor_pixels = np.count_nonzero(mask_array)

            total_pixels = mask_array.size

            tumor_percentage = (
                tumor_pixels / total_pixels
            ) * 100

        # ======================================
        # CLASSIFICATION RESULTS
        # ======================================

        st.divider()

        st.header("🔬 Tumor Classification")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Class",
                predicted_class.replace("_", " ").title()
            )

        with col2:

            st.metric(
                "Classification Confidence",
                f"{confidence:.2f}%"
            )

        st.subheader("Class-wise Probabilities")

        for name, probability in class_probabilities.items():

            st.write(
                f"**{name.replace('_', ' ').title()}** "
                f"— {probability:.2f}%"
            )

            st.progress(
                probability / 100
            )

        # ======================================
        # SEGMENTATION RESULTS
        # ======================================

        st.divider()

        st.header("🧩 Tumor Segmentation")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                original_image,
                caption="Original MRI",
                use_container_width=True
            )

        with col2:

            st.image(
                mask_image,
                caption="Predicted Tumor Mask",
                use_container_width=True
            )

        with col3:

            st.image(
                overlay_image,
                caption="Segmentation Overlay",
                use_container_width=True
            )

        # ======================================
        # SEGMENTATION STATISTICS
        # ======================================

        st.divider()

        st.header("📊 Segmentation Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Mask Pixels",
            f"{tumor_pixels:,}"
        )

        col2.metric(
            "Image Pixels",
            f"{total_pixels:,}"
        )

        col3.metric(
            "Predicted Pixel Percentage",
            f"{tumor_percentage:.2f}%"
        )

        st.caption(
            "Pixel percentage represents the fraction of the image "
            "marked by the model. It is not tumor volume, physical "
            "tumor size, or a clinical measurement."
        )

        # ======================================
        # INTERACTIVE 3D VISUALIZATION
        # ======================================

        st.divider()

        st.header("🌐 Interactive 3D Visualization")

        st.info(
            "This visualization extrudes the predicted 2D mask "
            "into a 3D-style mesh. It does not reconstruct the "
            "true anatomical 3D tumor."
        )

        mask_for_3d = np.array(mask_image)

        fig = create_3d_figure(
            mask_for_3d,
            depth=10
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ======================================
        # PROBABILITY MAP
        # ======================================

        with st.expander("View segmentation probability map"):

            st.image(
                probability_image,
                caption="Segmentation Probability Map",
                use_container_width=True
            )

        # ======================================
        # DOWNLOAD RESULTS
        # ======================================

        st.divider()

        st.header("⬇️ Download Results")

        mask_buffer = io.BytesIO()

        mask_image.convert("L").save(
            mask_buffer,
            format="PNG"
        )

        overlay_buffer = io.BytesIO()

        overlay_image.save(
            overlay_buffer,
            format="PNG"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                label="Download Predicted Mask",
                data=mask_buffer.getvalue(),
                file_name="predicted_tumor_mask.png",
                mime="image/png"
            )

        with col2:

            st.download_button(
                label="Download Segmentation Overlay",
                data=overlay_buffer.getvalue(),
                file_name="segmentation_overlay.png",
                mime="image/png"
            )

        st.success("MRI analysis completed successfully!")

    except Exception as error:

        st.error(
            f"An error occurred: {error}"
        )

else:

    st.info(
        "Upload a brain MRI image to begin classification "
        "and segmentation."
    )


# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.warning(
    "Research and educational prototype only. "
    "This application is not a medical diagnostic tool. "
    "Predictions must not be used for clinical decisions."
)

st.caption(
    "Brain Tumor Classification and Segmentation | "
    "ResNet18 + Deep Delta Learning (DDL) | BRISC MRI Dataset"
)
