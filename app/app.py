# ============================================================
# VISIONGUARD AI
# Retinal Fundus Image Classification & Screening
#
# 7 Classes:
#   1. AMD
#   2. Cataract
#   3. DR
#   4. Glaucoma
#   5. Hypertensive Retinopathy
#   6. Normal Fundus
#   7. Pathological Myopia
#
# FEATURES
# ------------------------------------------------------------
# - Automatic model discovery
# - .pth / .pt checkpoint support
# - Model upload
# - NEW button / new analysis page
# - Single image prediction
# - External image automatic preprocessing
# - RGB conversion
# - Black border removal
# - Fundus region detection
# - Aspect ratio correction
# - 384 x 384 resizing
# - ImageNet normalization
# - Batch testing up to 300 images
# - Confidence scores
# - Risk flagging
# - Class probabilities
# - Grad-CAM
# - CSV export
# - Image quality checks
#
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F

import timm

import numpy as np
import pandas as pd

import cv2

from PIL import Image, ImageOps

from pathlib import Path

import tempfile
import os
import gc


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="VisionGuard AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 384

MAX_BATCH_IMAGES = 300

MODEL_NAME = "tf_efficientnetv2_s"


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "AMD",
    "Cataract",
    "DR",
    "Glaucoma",
    "Hypertensive_Retinopathy",
    "Normal_Fundus",
    "Pathological_Myopia"
]


DISPLAY_NAMES = {

    "AMD":
        "Age-related Macular Degeneration",

    "Cataract":
        "Cataract",

    "DR":
        "Diabetic Retinopathy",

    "Glaucoma":
        "Glaucoma",

    "Hypertensive_Retinopathy":
        "Hypertensive Retinopathy",

    "Normal_Fundus":
        "Normal Fundus",

    "Pathological_Myopia":
        "Pathological Myopia"
}


# ============================================================
# RISK CLASSES
# ============================================================

HIGH_RISK_CLASSES = {

    "AMD",

    "DR",

    "Glaucoma",

    "Hypertensive_Retinopathy",

    "Pathological_Myopia"
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

APP_DIR = Path(__file__).resolve().parent

PROJECT_DIR = APP_DIR.parent

MODEL_DIR = APP_DIR / "models"


# ============================================================
# AUTOMATIC MODEL SEARCH
# ============================================================

def find_model_files():
    """
    Search automatically for trained PyTorch models.

    Searches:

        VisionGuard_AI/app/models/
        VisionGuard_AI/app/
        VisionGuard_AI/

    Supported:

        .pth
        .pt
    """

    candidates = []

    search_directories = [

        MODEL_DIR,

        APP_DIR,

        PROJECT_DIR

    ]

    for directory in search_directories:

        if not directory.exists():
            continue

        try:

            for pattern in [
                "*.pth",
                "*.pt"
            ]:

                for file in directory.rglob(pattern):

                    if file.is_file():

                        if file not in candidates:

                            candidates.append(file)

        except Exception:
            pass


    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    unique_files = []

    seen = set()

    for file in candidates:

        try:

            resolved = file.resolve()

            if resolved not in seen:

                seen.add(resolved)

                unique_files.append(file)

        except Exception:

            pass


    # --------------------------------------------------------
    # Sort by name
    # --------------------------------------------------------

    unique_files.sort(
        key=lambda x: x.name.lower()
    )


    return unique_files


# ============================================================
# IMAGE LOADING
# ============================================================

def load_rgb_image(image):

    """
    Convert any supported image into RGB.

    This handles:

        RGB
        RGBA
        Grayscale
        PNG
        JPG
        TIFF
        BMP
    """

    if isinstance(
        image,
        Image.Image
    ):

        image = ImageOps.exif_transpose(
            image
        )

        return image.convert(
            "RGB"
        )


    image = Image.open(
        image
    )

    image = ImageOps.exif_transpose(
        image
    )

    return image.convert(
        "RGB"
    )


# ============================================================
# IMAGE QUALITY CHECK
# ============================================================

def check_image_quality(image):

    """
    Basic image-quality assessment.

    This does NOT diagnose disease.

    It checks:

        - resolution
        - brightness
        - contrast
        - blur
    """

    image_np = np.array(
        image
    )

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    height, width = gray.shape

    resolution_ok = (
        width >= 200
        and
        height >= 200
    )

    brightness = float(
        np.mean(gray)
    )

    contrast = float(
        np.std(gray)
    )

    blur_score = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    return {

        "width": width,

        "height": height,

        "resolution_ok": resolution_ok,

        "brightness": brightness,

        "contrast": contrast,

        "blur_score": blur_score
    }


# ============================================================
# REMOVE BLACK BORDERS
# ============================================================

def remove_black_borders(image):

    """
    Remove large black areas around fundus photographs.
    """

    image_np = np.array(
        image
    )

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    # Threshold
    mask = gray > 10

    if not np.any(mask):

        return image


    ys, xs = np.where(
        mask
    )

    x1 = int(
        xs.min()
    )

    x2 = int(
        xs.max()
    ) + 1

    y1 = int(
        ys.min()
    )

    y2 = int(
        ys.max()
    ) + 1


    cropped = image_np[
        y1:y2,
        x1:x2
    ]


    if cropped.size == 0:

        return image


    return Image.fromarray(
        cropped
    )


# ============================================================
# FUNDUS REGION DETECTION
# ============================================================

def detect_fundus_region(image):

    """
    Attempts to detect the main retinal/fundus field.

    This is useful when external images contain:

        - black background
        - large margins
        - camera borders
        - unused canvas area
    """

    image_np = np.array(
        image
    )

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    # Blur slightly
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Adaptive threshold
    _, threshold = cv2.threshold(
        blurred,
        12,
        255,
        cv2.THRESH_BINARY
    )

    # Morphological cleanup
    kernel = np.ones(
        (7, 7),
        np.uint8
    )

    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_CLOSE,
        kernel
    )

    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel
    )


    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    if not contours:

        return image


    image_area = (
        image_np.shape[0]
        *
        image_np.shape[1]
    )


    valid_contours = []


    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < image_area * 0.05:

            continue

        valid_contours.append(
            contour
        )


    if not valid_contours:

        return image


    largest = max(
        valid_contours,
        key=cv2.contourArea
    )


    x, y, w, h = cv2.boundingRect(
        largest
    )


    # Safety margin
    margin_x = int(
        w * 0.02
    )

    margin_y = int(
        h * 0.02
    )


    x1 = max(
        0,
        x - margin_x
    )

    y1 = max(
        0,
        y - margin_y
    )

    x2 = min(
        image_np.shape[1],
        x + w + margin_x
    )

    y2 = min(
        image_np.shape[0],
        y + h + margin_y
    )


    cropped = image_np[
        y1:y2,
        x1:x2
    ]


    if cropped.size == 0:

        return image


    return Image.fromarray(
        cropped
    )


# ============================================================
# CENTER CROP TO SQUARE
# ============================================================

def make_square(image):

    """
    Convert image to square.

    Uses center crop.
    """

    image_np = np.array(
        image
    )

    height, width = (
        image_np.shape[:2]
    )


    if height == width:

        return image


    if width > height:

        left = (
            width - height
        ) // 2

        image_np = image_np[
            :,
            left:left + height
        ]


    else:

        top = (
            height - width
        ) // 2

        image_np = image_np[
            top:top + width,
            :
        ]


    return Image.fromarray(
        image_np
    )


# ============================================================
# OPTIONAL FUNDUS ENHANCEMENT
# ============================================================

def enhance_fundus_image(image):

    """
    Mild enhancement for external images.

    Operations:

        - LAB conversion
        - CLAHE on luminance channel
        - RGB conversion

    This is intentionally mild to avoid changing
    pathological structures excessively.
    """

    image_np = np.array(
        image
    )

    lab = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(
        l_channel
    )

    enhanced_lab = cv2.merge(
        (
            l_channel,
            a_channel,
            b_channel
        )
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(
        enhanced_rgb
    )


# ============================================================
# COMPLETE EXTERNAL IMAGE PREPROCESSING
# ============================================================

def prepare_external_image(
    image,
    apply_enhancement=True
):

    """
    COMPLETE external-image preprocessing pipeline.

    External image
          ↓
    EXIF orientation correction
          ↓
    RGB conversion
          ↓
    Black border removal
          ↓
    Fundus region detection
          ↓
    Square crop
          ↓
    Optional mild enhancement
          ↓
    384 × 384
          ↓
    Model

    NOTE:

    This function standardizes image format and dimensions.
    It does not make a non-fundus photograph clinically
    suitable for retinal classification.
    """

    # --------------------------------------------------------
    # RGB
    # --------------------------------------------------------

    image = load_rgb_image(
        image
    )


    # --------------------------------------------------------
    # Remove black borders
    # --------------------------------------------------------

    image = remove_black_borders(
        image
    )


    # --------------------------------------------------------
    # Detect fundus field
    # --------------------------------------------------------

    try:

        detected = detect_fundus_region(
            image
        )

        if detected is not None:

            image = detected

    except Exception:

        pass


    # --------------------------------------------------------
    # Square
    # --------------------------------------------------------

    image = make_square(
        image
    )


    # --------------------------------------------------------
    # Mild enhancement
    # --------------------------------------------------------

    if apply_enhancement:

        try:

            image = enhance_fundus_image(
                image
            )

        except Exception:

            pass


    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    image = image.resize(

        (
            IMAGE_SIZE,
            IMAGE_SIZE
        ),

        Image.Resampling.LANCZOS

    )


    return image


# ============================================================
# MODEL TRANSFORMATION
# ============================================================

def transform_for_model(image):

    """
    Convert standardized PIL image to model tensor.

    Steps:

        RGB
        ↓
        384 x 384
        ↓
        [0,1]
        ↓
        ImageNet normalization
        ↓
        CHW tensor
    """

    image = load_rgb_image(
        image
    )


    image = image.resize(

        (
            IMAGE_SIZE,
            IMAGE_SIZE
        ),

        Image.Resampling.LANCZOS

    )


    image_np = np.asarray(
        image
    ).astype(
        np.float32
    ) / 255.0


    mean = np.array(

        [
            0.485,
            0.456,
            0.406
        ],

        dtype=np.float32

    )


    std = np.array(

        [
            0.229,
            0.224,
            0.225
        ],

        dtype=np.float32

    )


    image_np = (
        image_np - mean
    ) / std


    image_np = np.transpose(

        image_np,

        (
            2,
            0,
            1
        )

    )


    tensor = torch.tensor(

        image_np,

        dtype=torch.float32

    )


    return tensor


# ============================================================
# CLEAN STATE DICT
# ============================================================

def clean_state_dict(
    state_dict
):

    """
    Remove common prefixes:

        module.
        model.
        net.
    """

    cleaned = {}


    for key, value in state_dict.items():

        new_key = key


        prefixes = [

            "module.",
            "model.",
            "net."

        ]


        changed = True


        while changed:

            changed = False

            for prefix in prefixes:

                if new_key.startswith(
                    prefix
                ):

                    new_key = new_key[
                        len(prefix):
                    ]

                    changed = True


        cleaned[
            new_key
        ] = value


    return cleaned


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(
    model,
    model_path
):

    """
    Supports:

        torch.save(model.state_dict())

        torch.save({
            "state_dict": ...
        })

        torch.save({
            "model_state_dict": ...
        })

        torch.save({
            "weights": ...
        })

        Full nn.Module
    """

    checkpoint = torch.load(

        model_path,

        map_location=DEVICE,

        weights_only=False

    )


    # --------------------------------------------------------
    # Full model
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        nn.Module
    ):

        return checkpoint


    # --------------------------------------------------------
    # Dictionary checkpoint
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        dict
    ):

        if "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        elif "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "weights" in checkpoint:

            state_dict = checkpoint[
                "weights"
            ]

        else:

            state_dict = checkpoint


        state_dict = clean_state_dict(
            state_dict
        )


        model.load_state_dict(

            state_dict,

            strict=True

        )


        return model


    raise RuntimeError(
        "Unsupported model checkpoint format."
    )


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(
    model_path
):

    """
    Create EfficientNetV2-S and load trained weights.
    """

    model = timm.create_model(

        MODEL_NAME,

        pretrained=False,

        num_classes=len(
            CLASS_NAMES
        )

    )


    model = load_checkpoint(

        model,

        model_path

    )


    model = model.to(
        DEVICE
    )


    model.eval()


    return model


# ============================================================
# CACHE MODEL
# ============================================================

@st.cache_resource(
    show_spinner=False
)
def load_model_from_path(
    model_path_string
):

    model_path = Path(
        model_path_string
    )

    return build_model(
        model_path
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_single(
    model,
    image
):

    tensor = transform_for_model(
        image
    )


    tensor = tensor.unsqueeze(
        0
    )


    tensor = tensor.to(
        DEVICE
    )


    with torch.no_grad():

        outputs = model(
            tensor
        )


        probabilities = F.softmax(

            outputs,

            dim=1

        )


        confidence, prediction = torch.max(

            probabilities,

            dim=1

        )


    class_index = prediction.item()


    predicted_class = CLASS_NAMES[
        class_index
    ]


    confidence_value = (
        confidence.item()
    )


    probability_array = (

        probabilities[
            0
        ]

        .detach()

        .cpu()

        .numpy()

    )


    return (

        predicted_class,

        confidence_value,

        probability_array

    )


# ============================================================
# RISK ASSESSMENT
# ============================================================

def get_risk_status(
    predicted_class,
    confidence
):

    if predicted_class in HIGH_RISK_CLASSES:

        if confidence >= 0.80:

            return "HIGH-RISK FLAG"

        elif confidence >= 0.60:

            return "REVIEW REQUIRED"

        else:

            return "LOW CONFIDENCE"


    else:

        if confidence >= 0.80:

            return "LOW-RISK PREDICTION"

        else:

            return "LOW CONFIDENCE"


# ============================================================
# GRAD-CAM
# ============================================================

class GradCAM:

    def __init__(
        self,
        model,
        target_layer
    ):

        self.model = model

        self.target_layer = target_layer

        self.activations = None

        self.gradients = None


        self.forward_handle = (

            target_layer.register_forward_hook(

                self.forward_hook

            )

        )


        self.backward_handle = (

            target_layer.register_full_backward_hook(

                self.backward_hook

            )

        )


    def forward_hook(
        self,
        module,
        input,
        output
    ):

        self.activations = output


    def backward_hook(
        self,
        module,
        grad_input,
        grad_output
    ):

        self.gradients = grad_output[0]


    def generate(
        self,
        input_tensor,
        class_index
    ):

        self.model.zero_grad(
            set_to_none=True
        )


        output = self.model(
            input_tensor
        )


        score = output[
            0,
            class_index
        ]


        score.backward()


        if self.activations is None:

            raise RuntimeError(
                "Grad-CAM activation not captured."
            )


        if self.gradients is None:

            raise RuntimeError(
                "Grad-CAM gradient not captured."
            )


        activations = self.activations

        gradients = self.gradients


        weights = gradients.mean(

            dim=(2, 3),

            keepdim=True

        )


        cam = (

            weights

            *

            activations

        ).sum(
            dim=1
        )


        cam = F.relu(
            cam
        )


        cam = (

            cam[
                0
            ]

            .detach()

            .cpu()

            .numpy()

        )


        cam -= cam.min()


        maximum = cam.max()


        if maximum > 0:

            cam /= maximum


        return cam


    def remove_hooks(self):

        self.forward_handle.remove()

        self.backward_handle.remove()


# ============================================================
# FIND GRAD-CAM TARGET LAYER
# ============================================================

def get_gradcam_target_layer(
    model
):

    """
    EfficientNetV2-S commonly exposes conv_head.
    """

    if hasattr(
        model,
        "conv_head"
    ):

        return model.conv_head


    convolution_layers = []


    for module in model.modules():

        if isinstance(
            module,
            nn.Conv2d
        ):

            convolution_layers.append(
                module
            )


    if not convolution_layers:

        raise RuntimeError(
            "No convolutional layer found for Grad-CAM."
        )


    return convolution_layers[-1]


# ============================================================
# GENERATE GRAD-CAM
# ============================================================

def generate_gradcam(
    model,
    image
):

    model.eval()


    tensor = transform_for_model(
        image
    )


    tensor = tensor.unsqueeze(
        0
    )


    tensor = tensor.to(
        DEVICE
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            tensor
        )

        predicted_index = (

            output.argmax(
                dim=1
            ).item()

        )


    # --------------------------------------------------------
    # Target layer
    # --------------------------------------------------------

    target_layer = (
        get_gradcam_target_layer(
            model
        )
    )


    gradcam = GradCAM(

        model,

        target_layer

    )


    try:

        heatmap = gradcam.generate(

            tensor,

            predicted_index

        )

    finally:

        gradcam.remove_hooks()


    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    image_np = np.array(
        image
    )


    height, width = (
        image_np.shape[:2]
    )


    heatmap = cv2.resize(

        heatmap,

        (
            width,
            height
        )

    )


    # --------------------------------------------------------
    # Convert
    # --------------------------------------------------------

    heatmap_uint8 = np.uint8(

        255 * heatmap

    )


    heatmap_color = cv2.applyColorMap(

        heatmap_uint8,

        cv2.COLORMAP_JET

    )


    heatmap_color = cv2.cvtColor(

        heatmap_color,

        cv2.COLOR_BGR2RGB

    )


    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(

        image_np,

        0.55,

        heatmap_color,

        0.45,

        0

    )


    overlay = Image.fromarray(
        overlay
    )


    return (

        overlay,

        predicted_index

    )


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:

    st.session_state.page = "home"


# ============================================================
# NEW BUTTON FUNCTION
# ============================================================

def go_to_new_page():

    st.session_state.page = "new"


# ============================================================
# HEADER
# ============================================================

st.title(
    "👁️ VisionGuard AI"
)

st.subheader(
    "AI-Based Retinal Fundus Image Screening"
)


st.write(
    """
VisionGuard AI uses a trained EfficientNetV2-S model
to classify retinal fundus images into seven ocular
conditions and provides visual explainability using
Grad-CAM.
"""
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "⚙️ System Information"
    )


    # --------------------------------------------------------
    # NEW BUTTON
    # --------------------------------------------------------

    if st.button(

        "🆕 New",

        use_container_width=True,

        type="primary"

    ):

        go_to_new_page()

        st.rerun()


    # --------------------------------------------------------
    # HOME BUTTON
    # --------------------------------------------------------

    if st.button(

        "🏠 Home",

        use_container_width=True

    ):

        st.session_state.page = "home"

        st.rerun()


    st.divider()


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    if DEVICE.type == "cuda":

        st.success(
            "GPU Available"
        )

        st.write(

            torch.cuda.get_device_name(
                0
            )

        )

    else:

        st.info(
            "Device: CPU"
        )


    st.write(

        f"Input Size: "
        f"{IMAGE_SIZE} × {IMAGE_SIZE}"

    )


    st.write(

        f"Maximum Batch: "
        f"{MAX_BATCH_IMAGES}"

    )


    st.write(

        f"Architecture: "
        f"{MODEL_NAME}"

    )


    st.divider()


    st.subheader(
        "Supported Conditions"
    )


    for class_name in CLASS_NAMES:

        st.write(

            "• "
            +
            DISPLAY_NAMES[
                class_name
            ]

        )


    st.divider()


    st.warning(
        """
Research and screening support only.

This system is not a substitute for
professional ophthalmological diagnosis.
"""
    )


# ============================================================
# MODEL SECTION
# ============================================================

st.sidebar.header(
    "🧠 Model"
)


# ============================================================
# FIND MODELS
# ============================================================

model_files = find_model_files()


model = None

selected_model_path = None


# ============================================================
# AUTOMATIC MODEL DISCOVERY
# ============================================================

if model_files:

    model_options = [

        str(file)

        for file in model_files

    ]


    selected_model_string = st.sidebar.selectbox(

        "Select trained model",

        model_options

    )


    selected_model_path = Path(

        selected_model_string

    )


    st.sidebar.caption(

        f"Found "
        f"{len(model_files)} "
        f"model file(s)"

    )

else:

    st.sidebar.warning(

        """
No .pth or .pt model was automatically found.
"""

    )


# ============================================================
# MODEL UPLOAD FALLBACK
# ============================================================

uploaded_model = st.sidebar.file_uploader(

    "Or upload your trained model",

    type=[
        "pth",
        "pt"
    ],

    key="model_upload"

)


# ============================================================
# SAVE UPLOADED MODEL
# ============================================================

if uploaded_model is not None:

    try:

        temp_model = tempfile.NamedTemporaryFile(

            delete=False,

            suffix=".pth"

        )


        temp_model.write(

            uploaded_model.getbuffer()

        )


        temp_model.close()


        selected_model_path = Path(

            temp_model.name

        )


        st.sidebar.info(

            "Using uploaded model."

        )


    except Exception as error:

        st.sidebar.error(

            "Could not save uploaded model."

        )

        st.sidebar.exception(
            error
        )


# ============================================================
# LOAD MODEL
# ============================================================

if selected_model_path is not None:

    try:

        with st.spinner(

            "Loading trained model..."

        ):

            model = load_model_from_path(

                str(
                    selected_model_path
                )

            )


        st.sidebar.success(

            "✓ Model loaded successfully"

        )


        st.sidebar.caption(

            f"Model: "
            f"{selected_model_path.name}"

        )


    except Exception as error:

        st.error(
            "❌ Model loading failed."
        )


        st.error(

            f"""
Selected model:

{selected_model_path}

Expected architecture:

{MODEL_NAME}

The checkpoint must contain weights for
the same EfficientNet architecture used
during training.
"""

        )


        with st.expander(
            "Show technical error"
        ):

            st.exception(
                error
            )


        st.stop()


else:

    st.error(

        """
❌ No trained model loaded.

Place your `.pth` or `.pt` file inside:

VisionGuard_AI/
└── app/
    ├── app.py
    └── models/
        └── your_model.pth

Alternatively, upload the model
from the sidebar.
"""

    )

    st.stop()


# ============================================================
# NEW PAGE
# ============================================================

if st.session_state.page == "new":

    st.header(
        "🆕 New Fundus Image Analysis"
    )


    st.write(
        """
Start a completely new analysis by uploading
an external retinal fundus image.
"""
    )


    st.info(
        """
The uploaded image will automatically pass through
the VisionGuard preprocessing pipeline.
"""
    )


    new_file = st.file_uploader(

        "Upload New Fundus Image",

        type=[

            "jpg",
            "jpeg",
            "png",
            "bmp",
            "tif",
            "tiff"

        ],

        key="new_external_image"

    )


    if new_file is not None:

        # ----------------------------------------------------
        # Original
        # ----------------------------------------------------

        original_image = Image.open(
            new_file
        ).convert(
            "RGB"
        )


        # ----------------------------------------------------
        # Quality
        # ----------------------------------------------------

        quality = check_image_quality(
            original_image
        )


        st.subheader(
            "📋 Input Image Information"
        )


        q1, q2, q3, q4 = st.columns(4)


        with q1:

            st.metric(
                "Width",
                quality["width"]
            )


        with q2:

            st.metric(
                "Height",
                quality["height"]
            )


        with q3:

            st.metric(
                "Brightness",
                f"{quality['brightness']:.1f}"
            )


        with q4:

            st.metric(
                "Blur Score",
                f"{quality['blur_score']:.1f}"
            )


        if not quality["resolution_ok"]:

            st.warning(
                """
⚠️ The uploaded image has a relatively
low resolution. Prediction reliability
may be reduced.
"""
            )


        # ----------------------------------------------------
        # Preprocessing
        # ----------------------------------------------------

        with st.spinner(

            "Automatically standardizing image..."

        ):

            processed_image = prepare_external_image(

                original_image,

                apply_enhancement=True

            )


        st.subheader(
            "🔄 Automatic Image Conversion"
        )


        p1, p2 = st.columns(2)


        with p1:

            st.image(

                original_image,

                caption="Original External Image",

                use_container_width=True

            )


        with p2:

            st.image(

                processed_image,

                caption=(
                    "Automatically Standardized "
                    "Model Input"
                ),

                use_container_width=True

            )


        st.success(
            f"""
Image automatically converted to:

RGB
→ Fundus region
→ Square format
→ Enhanced
→ {IMAGE_SIZE} × {IMAGE_SIZE}
→ ImageNet normalization during inference
"""
        )


        st.divider()


        # ----------------------------------------------------
        # Analyze
        # ----------------------------------------------------

        if st.button(

            "🔍 Analyze New Image",

            type="primary",

            use_container_width=True,

            key="analyze_new"

        ):

            with st.spinner(

                "Analyzing retinal image..."

            ):

                (

                    predicted_class,

                    confidence,

                    probabilities

                ) = predict_single(

                    model,

                    processed_image

                )


            risk_status = get_risk_status(

                predicted_class,

                confidence

            )


            st.subheader(
                "🎯 Prediction Result"
            )


            r1, r2, r3 = st.columns(3)


            with r1:

                st.metric(

                    "Predicted Condition",

                    DISPLAY_NAMES[
                        predicted_class
                    ]

                )


            with r2:

                st.metric(

                    "Confidence",

                    f"{confidence * 100:.2f}%"

                )


            with r3:

                st.metric(

                    "Risk Status",

                    risk_status

                )


            if risk_status == "HIGH-RISK FLAG":

                st.error(
                    """
🚨 HIGH-RISK FLAG

The predicted condition belongs to a
high-risk disease category.

Specialist review is recommended.
"""
                )


            elif risk_status == "REVIEW REQUIRED":

                st.warning(
                    """
⚠️ REVIEW REQUIRED

The model prediction has moderate
confidence.

Manual specialist review is recommended.
"""
                )


            elif risk_status == "LOW-RISK PREDICTION":

                st.success(
                    """
✅ LOW-RISK PREDICTION
"""
                )


            else:

                st.warning(
                    """
⚠️ LOW CONFIDENCE

The model is not sufficiently confident.

Manual review is recommended.
"""
                )


            # ------------------------------------------------
            # Probabilities
            # ------------------------------------------------

            st.subheader(
                "📊 Class Probability Distribution"
            )


            probability_df = pd.DataFrame({

                "Condition": [

                    DISPLAY_NAMES[
                        class_name
                    ]

                    for class_name
                    in CLASS_NAMES

                ],

                "Probability (%)": [

                    round(

                        float(
                            probability
                        ) * 100,

                        2

                    )

                    for probability
                    in probabilities

                ]

            })


            probability_df = (

                probability_df

                .sort_values(

                    "Probability (%)",

                    ascending=False

                )

            )


            st.dataframe(

                probability_df,

                use_container_width=True,

                hide_index=True

            )


            st.bar_chart(

                probability_df.set_index(

                    "Condition"

                )

            )


            # ------------------------------------------------
            # Grad-CAM
            # ------------------------------------------------

            st.divider()


            st.subheader(
                "🧠 Grad-CAM Explainability"
            )


            st.write(
                """
Grad-CAM highlights image regions that contributed
to the neural network prediction.

It should be interpreted as model attention,
not as proof of a clinical diagnosis.
"""
            )


            with st.spinner(

                "Generating Grad-CAM..."

            ):

                try:

                    (

                        gradcam_overlay,

                        gradcam_index

                    ) = generate_gradcam(

                        model,

                        processed_image

                    )


                    g1, g2 = st.columns(2)


                    with g1:

                        st.image(

                            processed_image,

                            caption="Model Input",

                            use_container_width=True

                        )


                    with g2:

                        st.image(

                            gradcam_overlay,

                            caption=(
                                "Grad-CAM "
                                "Attention Map"
                            ),

                            use_container_width=True

                        )


                except Exception as error:

                    st.error(
                        "Grad-CAM generation failed."
                    )


                    with st.expander(
                        "Show Grad-CAM error"
                    ):

                        st.exception(
                            error
                        )


    st.divider()


    if st.button(

        "⬅️ Back to Home",

        use_container_width=True

    ):

        st.session_state.page = "home"

        st.rerun()


# ============================================================
# HOME PAGE
# ============================================================

else:

    single_tab, batch_tab = st.tabs(

        [

            "🔬 Single / External Image",

            "📊 Batch Testing"

        ]

    )


    # ========================================================
    # SINGLE IMAGE
    # ========================================================

    with single_tab:

        st.header(
            "🔬 External Fundus Image Testing"
        )


        st.write(
            """
Upload an external fundus photograph.

VisionGuard automatically standardizes the
image before model inference.
"""
        )


        uploaded_file = st.file_uploader(

            "Upload Fundus Image",

            type=[

                "jpg",
                "jpeg",
                "png",
                "bmp",
                "tif",
                "tiff"

            ],

            key="single_image"

        )


        if uploaded_file is not None:

            # ------------------------------------------------
            # Original
            # ------------------------------------------------

            original_image = Image.open(

                uploaded_file

            ).convert(
                "RGB"
            )


            # ------------------------------------------------
            # Quality
            # ------------------------------------------------

            quality = check_image_quality(

                original_image

            )


            # ------------------------------------------------
            # Automatic preprocessing
            # ------------------------------------------------

            with st.spinner(

                "Automatically preprocessing image..."

            ):

                processed_image = (

                    prepare_external_image(

                        original_image,

                        apply_enhancement=True

                    )

                )


            # ------------------------------------------------
            # Pipeline
            # ------------------------------------------------

            st.subheader(

                "🔄 Automatic Image Processing Pipeline"

            )


            col1, col2 = st.columns(2)


            with col1:

                st.image(

                    original_image,

                    caption=(
                        "Original External Image"
                    ),

                    use_container_width=True

                )


            with col2:

                st.image(

                    processed_image,

                    caption=(
                        "Standardized Model Input"
                    ),

                    use_container_width=True

                )


            st.success(

                f"""
Automatic conversion completed.

Original:
{quality['width']} × {quality['height']}

Model input:
{IMAGE_SIZE} × {IMAGE_SIZE}

Color:
RGB

Normalization:
ImageNet

Border removal:
Enabled

Fundus-region detection:
Enabled

Mild enhancement:
Enabled
"""

            )


            # ------------------------------------------------
            # Quality warning
            # ------------------------------------------------

            if not quality["resolution_ok"]:

                st.warning(

                    """
⚠️ Low-resolution image detected.

The model can still process it, but
prediction reliability may be reduced.
"""

                )


            st.divider()


            # ------------------------------------------------
            # Analyze
            # ------------------------------------------------

            analyze = st.button(

                "🔍 Analyze Fundus Image",

                type="primary",

                use_container_width=True,

                key="analyze_single"

            )


            if analyze:

                with st.spinner(

                    "Analyzing retinal image..."

                ):

                    (

                        predicted_class,

                        confidence,

                        probabilities

                    ) = predict_single(

                        model,

                        processed_image

                    )


                risk_status = get_risk_status(

                    predicted_class,

                    confidence

                )


                st.subheader(
                    "🎯 Prediction Result"
                )


                r1, r2, r3 = st.columns(3)


                with r1:

                    st.metric(

                        "Predicted Condition",

                        DISPLAY_NAMES[
                            predicted_class
                        ]

                    )


                with r2:

                    st.metric(

                        "Confidence",

                        f"{confidence * 100:.2f}%"

                    )


                with r3:

                    st.metric(

                        "Risk Status",

                        risk_status

                    )


                if risk_status == "HIGH-RISK FLAG":

                    st.error(
                        """
🚨 HIGH-RISK FLAG

The predicted condition belongs to a
high-risk disease category.

Specialist review is recommended.
"""
                    )


                elif risk_status == "REVIEW REQUIRED":

                    st.warning(
                        """
⚠️ REVIEW REQUIRED

The model prediction has moderate confidence.

Manual specialist review is recommended.
"""
                    )


                elif risk_status == "LOW-RISK PREDICTION":

                    st.success(
                        """
✅ LOW-RISK PREDICTION
"""
                    )


                else:

                    st.warning(
                        """
⚠️ LOW CONFIDENCE

Manual specialist review is recommended.
"""
                    )


                # ------------------------------------------------
                # Probability
                # ------------------------------------------------

                st.subheader(
                    "📊 Class Probability Distribution"
                )


                probability_df = pd.DataFrame({

                    "Condition": [

                        DISPLAY_NAMES[
                            class_name
                        ]

                        for class_name
                        in CLASS_NAMES

                    ],

                    "Probability (%)": [

                        round(

                            float(
                                probability
                            ) * 100,

                            2

                        )

                        for probability
                        in probabilities

                    ]

                })


                probability_df = (

                    probability_df

                    .sort_values(

                        "Probability (%)",

                        ascending=False

                    )

                )


                st.dataframe(

                    probability_df,

                    use_container_width=True,

                    hide_index=True

                )


                st.bar_chart(

                    probability_df.set_index(

                        "Condition"

                    )

                )


                # ------------------------------------------------
                # Grad-CAM
                # ------------------------------------------------

                st.divider()


                st.subheader(
                    "🧠 Grad-CAM Explainability"
                )


                with st.spinner(

                    "Generating Grad-CAM..."

                ):

                    try:

                        (

                            gradcam_overlay,

                            gradcam_index

                        ) = generate_gradcam(

                            model,

                            processed_image

                        )


                        g1, g2 = st.columns(2)


                        with g1:

                            st.image(

                                processed_image,

                                caption="Model Input",

                                use_container_width=True

                            )


                        with g2:

                            st.image(

                                gradcam_overlay,

                                caption=(
                                    "Grad-CAM "
                                    "Attention Map"
                                ),

                                use_container_width=True

                            )


                    except Exception as error:

                        st.error(
                            "Grad-CAM generation failed."
                        )

                        with st.expander(

                            "Show Grad-CAM error"

                        ):

                            st.exception(
                                error
                            )


    # ========================================================
    # BATCH TAB
    # ========================================================

    with batch_tab:

        st.header(
            "📊 Batch Testing"
        )


        st.write(
            """
Upload up to 300 external fundus images.

Each image is automatically standardized
before prediction.
"""
        )


        batch_files = st.file_uploader(

            "Upload up to 300 fundus images",

            type=[

                "jpg",
                "jpeg",
                "png",
                "bmp",
                "tif",
                "tiff"

            ],

            accept_multiple_files=True,

            key="batch_images"

        )


        if batch_files:

            number_of_files = len(
                batch_files
            )


            st.info(

                f"{number_of_files} image(s) selected."

            )


            if number_of_files > MAX_BATCH_IMAGES:

                st.error(

                    f"""
You selected {number_of_files} images.

Maximum allowed:

{MAX_BATCH_IMAGES}

Please upload 300 or fewer images.
"""

                )

                st.stop()


            if st.button(

                "🚀 Run Batch Prediction",

                type="primary",

                use_container_width=True,

                key="run_batch"

            ):

                results = []


                progress = st.progress(
                    0
                )


                status_text = st.empty()


                for index, uploaded_file in enumerate(

                    batch_files

                ):

                    try:

                        status_text.write(

                            f"""
Processing:

{index + 1} / {number_of_files}

{uploaded_file.name}
"""

                        )


                        # ------------------------------------
                        # Load
                        # ------------------------------------

                        image = Image.open(

                            uploaded_file

                        ).convert(
                            "RGB"
                        )


                        # ------------------------------------
                        # Quality
                        # ------------------------------------

                        quality = check_image_quality(

                            image

                        )


                        # ------------------------------------
                        # Preprocess
                        # ------------------------------------

                        processed_image = (

                            prepare_external_image(

                                image,

                                apply_enhancement=True

                            )

                        )


                        # ------------------------------------
                        # Prediction
                        # ------------------------------------

                        (

                            predicted_class,

                            confidence,

                            probabilities

                        ) = predict_single(

                            model,

                            processed_image

                        )


                        # ------------------------------------
                        # Risk
                        # ------------------------------------

                        risk_status = (

                            get_risk_status(

                                predicted_class,

                                confidence

                            )

                        )


                        # ------------------------------------
                        # Result
                        # ------------------------------------

                        results.append({

                            "Image":
                                uploaded_file.name,

                            "Original Width":
                                quality["width"],

                            "Original Height":
                                quality["height"],

                            "Prediction":
                                DISPLAY_NAMES[
                                    predicted_class
                                ],

                            "Confidence (%)":
                                round(

                                    confidence * 100,

                                    2

                                ),

                            "Risk Status":
                                risk_status

                        })


                    except Exception as error:

                        results.append({

                            "Image":
                                uploaded_file.name,

                            "Original Width":
                                0,

                            "Original Height":
                                0,

                            "Prediction":
                                "ERROR",

                            "Confidence (%)":
                                0,

                            "Risk Status":
                                str(error)

                        })


                    progress.progress(

                        int(

                            (
                                index + 1
                            )

                            /

                            number_of_files

                            *

                            100

                        )

                    )


                status_text.success(

                    "✅ Batch prediction completed."

                )


                # ------------------------------------------------
                # Results
                # ------------------------------------------------

                results_df = pd.DataFrame(
                    results
                )


                st.subheader(
                    "📋 Batch Results"
                )


                st.dataframe(

                    results_df,

                    use_container_width=True,

                    hide_index=True

                )


                valid_results = results_df[

                    results_df[
                        "Prediction"
                    ]

                    !=

                    "ERROR"

                ]


                if len(valid_results) > 0:

                    st.divider()


                    # --------------------------------------------
                    # Summary
                    # --------------------------------------------

                    st.subheader(
                        "📈 Batch Summary"
                    )


                    summary = (

                        valid_results[

                            "Prediction"

                        ]

                        .value_counts()

                        .reset_index()

                    )


                    summary.columns = [

                        "Condition",

                        "Number of Images"

                    ]


                    st.dataframe(

                        summary,

                        use_container_width=True,

                        hide_index=True

                    )


                    st.bar_chart(

                        summary.set_index(

                            "Condition"

                        )

                    )


                    # --------------------------------------------
                    # Risk statistics
                    # --------------------------------------------

                    high_risk_count = (

                        valid_results[

                            valid_results[
                                "Risk Status"
                            ]

                            ==

                            "HIGH-RISK FLAG"

                        ]

                        .shape[0]

                    )


                    review_count = (

                        valid_results[

                            valid_results[
                                "Risk Status"
                            ]

                            ==

                            "REVIEW REQUIRED"

                        ]

                        .shape[0]

                    )


                    low_confidence_count = (

                        valid_results[

                            valid_results[
                                "Risk Status"
                            ]

                            ==

                            "LOW CONFIDENCE"

                        ]

                        .shape[0]

                    )


                    c1, c2, c3, c4 = (

                        st.columns(4)

                    )


                    with c1:

                        st.metric(

                            "Images Processed",

                            len(
                                valid_results
                            )

                        )


                    with c2:

                        st.metric(

                            "High-Risk Flags",

                            high_risk_count

                        )


                    with c3:

                        st.metric(

                            "Review Required",

                            review_count

                        )


                    with c4:

                        st.metric(

                            "Low Confidence",

                            low_confidence_count

                        )


                # ------------------------------------------------
                # CSV
                # ------------------------------------------------

                st.divider()


                csv_data = (

                    results_df

                    .to_csv(
                        index=False
                    )

                    .encode(
                        "utf-8"
                    )

                )


                st.download_button(

                    label=(

                        "⬇️ Download "
                        "Prediction CSV"

                    ),

                    data=csv_data,

                    file_name=(

                        "visionguard_batch_predictions.csv"

                    ),

                    mime="text/csv",

                    use_container_width=True

                )


# ============================================================
# FOOTER
# ============================================================

st.divider()


st.caption(
    """
VisionGuard AI | EfficientNetV2-S |
Retinal Fundus Image Classification |
Research & Screening Support

⚠️ AI screening output should not be considered
a definitive medical diagnosis.
"""
)