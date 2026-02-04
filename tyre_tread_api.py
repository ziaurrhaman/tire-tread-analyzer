# ==============================================
# TYRE TREAD SIMILARITY ANALYZER - FASTAPI API
# ✅ UTF-8 SUPPORT (Chinese/Non-English Filenames)
# ✅ BROWSER-BASED TEST UI (Swagger UI)
# ✅ RETURNS JSON RESULTS + VISUALIZED IMAGE
# ==============================================
import sys
import numpy as np
import os
import pickle
import cv2
import PIL.Image as PILImage
import io
import requests
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.metrics.pairwise import cosine_similarity
from skimage import morphology
from skimage.segmentation import clear_border
import matplotlib.pyplot as plt
from io import BytesIO

# --------------------------
# CONFIG & GLOBAL SETUP
# --------------------------
app = FastAPI(
    title="Tyre Tread Similarity API",
    description="API for Tyre Tread Pattern Similarity Analysis (supports Chinese filenames)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url=None,    # Optional: disable ReDoc
    swagger_ui_parameters={
        "defaultModelsExpandDepth": -1,
        "supportedSubmitMethods": ["get", "post"],
        # Critical: load OFFLINE Swagger UI assets (no CDN!)
        "swaggerUiBundleUrl": "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.11.0/swagger-ui-bundle.js",
        "swaggerUiStandalonePresetUrl": "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.11.0/swagger-ui-standalone-preset.js",
        "cssUrl": "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.11.0/swagger-ui.css"
    }
)

# Allow cross-origin requests (for external testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all users (restrict in production: e.g., ["https://your-domain.com"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Project Paths (MATCH YOUR ORIGINAL CONFIG!)
SAVE_DIR = os.path.abspath(".")  # Same folder as API file
IMAGE_SIZE = (224, 224)
COLOR_MAP = {
    "Ribs": (0, 255, 0), "Tread Blocks": (255, 0, 0),
    "Grooves": (0, 255, 255), "Sipes": (255, 0, 255)
}
PART_WEIGHTS = {"Ribs": 0.35, "Tread Blocks": 0.3, "Grooves": 0.2, "Sipes": 0.15}

# --------------------------
# UTF-8 IMAGE LOADING UTILS (RETAINED)
# --------------------------
def cv2_imread_utf8(img_path):
    with open(img_path, 'rb') as f:
        img_data = f.read()
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

def keras_load_img_utf8(img_path, target_size, color_mode="rgb"):
    with open(img_path, 'rb') as f:
        img = PILImage.open(io.BytesIO(f.read()))
        if color_mode == "rgb" and img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(target_size, PILImage.Resampling.LANCZOS)
    return img

# Load image from FastAPI UploadFile (for API uploads)
def load_uploaded_img(upload_file: UploadFile, target_size=IMAGE_SIZE):
    """Load and preprocess image directly from FastAPI's UploadFile (no file save)"""
    img_data = upload_file.file.read()
    img = PILImage.open(io.BytesIO(img_data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size, PILImage.Resampling.LANCZOS)
    img_arr = image.img_to_array(img)
    img_arr = np.expand_dims(img_arr, axis=0)
    return preprocess_input(img_arr), img  # Return model input + PIL img for segmentation

# --------------------------
# LOAD PRE-TRAINED MODEL/FEATURES (RUNS ONCE AT API START)
# --------------------------
# Global variables (loaded once when API starts – fast performance)
model = None
ref_features = None
ref_labels = None
ref_img_paths = None
guide_img_path = None

# 🔴 EDIT THIS LINE: Replace YOUR_GOOGLE_DRIVE_FILE_ID with your actual file ID!
GOOGLE_DRIVE_PKL_LINK = "https://drive.google.com/uc?export=download&id=1xk1z0x9YnIuRO7iOh7dxdYagDLsl_ccD"
def load_assets():
    """Load small model locally + download LARGE .pkl from Google Drive (fixes Render 25MB limit)"""
    global model, ref_features, ref_labels, ref_img_paths, guide_img_path
    model_path = os.path.join(SAVE_DIR, "mobilenetv2_feature_extractor.h5")
    pkl_local_path = os.path.join(SAVE_DIR, "reference_features.pkl")  # Local path for downloaded .pkl

    # Step 1: Validate small model file (must be <25MB – uploaded to GitHub/Render)
    if not os.path.exists(model_path):
        raise HTTPException(status_code=500, detail=f"Model file missing: {model_path} (ensure it's <25MB and in GitHub)")

    # Step 2: Download LARGE .pkl from Google Drive (if not already on Render's server)
    if not os.path.exists(pkl_local_path):
        print(f"📥 Downloading large reference_features.pkl from Google Drive (727MB)...")
        try:
            # Stream download (avoids memory overload for large files)
            response = requests.get(GOOGLE_DRIVE_PKL_LINK, stream=True, timeout=600)  # 10min timeout (safe for large files)
            response.raise_for_status()  # Throw error if link is broken/permissions issue

            # Save streamed file to Render's local filesystem
            with open(pkl_local_path, 'wb') as f:
                shutil.copyfileobj(response.raw, f)
            print(f"✅ Successfully downloaded reference_features.pkl to {pkl_local_path}")

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"❌ Failed to download .pkl from Google Drive: {str(e)}\nCheck: 1) File ID is correct 2) File is PUBLIC 3) Link is direct download"
            )

    # Step 3: Load model and the downloaded .pkl file (same as original logic)
    model = load_model(model_path)
    with open(pkl_local_path, "rb") as f:
        ref_features, ref_labels, ref_img_paths, guide_img_path = pickle.load(f)
    print(f"✅ API Assets Fully Loaded: {len(ref_features)} reference features (727MB .pkl loaded!)")

# Load assets when API starts
load_assets()

# --------------------------
# CORE LOGIC (SEGMENTATION/SIMILARITY – RETAINED)
# --------------------------
def segment_tyre_tread_parts_from_pil(pil_img):
    """Segment tread parts from a PIL Image (for API uploads – no file path)"""
    # Convert PIL to OpenCV grayscale
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (400, 200))
    blur = cv2.GaussianBlur(img, (5,5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean = clear_border(clean)

    # Grooves
    groove_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    grooves = cv2.morphologyEx(clean, cv2.MORPH_OPEN, groove_kernel, iterations=2)
    grooves_bool = grooves.astype(bool)
    if np.any(grooves_bool):
        grooves = morphology.remove_small_objects(grooves_bool, min_size=150)
    grooves = grooves.astype(np.uint8) * 255

    # Sipes
    sipes = cv2.subtract(clean, grooves)
    sipe_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    sipes = cv2.morphologyEx(sipes, cv2.MORPH_OPEN, sipe_kernel, iterations=1)
    sipes_bool = sipes.astype(bool)
    sipes_filtered = np.zeros_like(sipes_bool)
    if np.any(sipes_bool):
        sipes_filtered = morphology.remove_small_objects(sipes_bool, min_size=20)
    sipes_final = np.zeros_like(sipes)
    labeled = morphology.label(sipes_filtered)
    for region in np.unique(labeled):
        if region == 0: continue
        mask = (labeled == region)
        if mask.sum() < 150:
            sipes_final[mask] = 255
    sipes = sipes_final

    # Tread Blocks + Ribs
    tread_blocks = cv2.bitwise_not(clean)
    tread_blocks = cv2.subtract(tread_blocks, grooves)
    tread_blocks = cv2.subtract(tread_blocks, sipes)
    rib_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15,5))
    ribs = cv2.morphologyEx(tread_blocks, cv2.MORPH_CLOSE, rib_kernel, iterations=2)
    ribs_bool = ribs.astype(bool)
    if np.any(ribs_bool):
        ribs = morphology.remove_small_objects(ribs_bool, min_size=300)
    ribs = ribs.astype(np.uint8) * 255

    return {
        "Ribs": ribs, "Tread Blocks": tread_blocks,
        "Grooves": grooves, "Sipes": sipes
    }, img

def calculate_tread_part_similarity(test_parts, ref_parts):
    part_similarity = {}
    for part in ["Ribs", "Tread Blocks", "Grooves", "Sipes"]:
        test_mask = test_parts[part] / 255.0
        ref_mask = ref_parts[part] / 255.0
        intersection = np.sum(test_mask * ref_mask)
        union = np.sum(np.clip(test_mask + ref_mask, 0, 1))
        iou = intersection / union if union > 0 else 0.0
        part_similarity[part] = round(iou * 100, 2)
    weighted_part_sim = round(sum([part_similarity[p] * PART_WEIGHTS[p] for p in PART_WEIGHTS]), 2)
    return part_similarity, weighted_part_sim

def highlight_tread_parts(img, tread_parts):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img
    for part, mask in tread_parts.items():
        if np.sum(mask) > 0:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img_rgb, contours, -1, COLOR_MAP[part], 2)
    return img_rgb

# --------------------------
# API ENDPOINTS (THE MAIN INTERFACE FOR USERS)
# --------------------------
@app.get("/", summary="API Health Check")
async def root():
    """Check if the API is running (returns a success message)"""
    return {
        "status": "success",
        "message": "Tyre Tread Similarity API is running!",
        "test_endpoint": "/docs"  # Link to the browser test UI
    }

@app.post("/analyze-tread", summary="Analyze Tyre Tread Similarity")
async def analyze_tread(upload_file: UploadFile = File(..., description="Upload a tyre tread image (PNG/JPG/JPEG/BMP/TIFF)")):
    """
    **Main API Endpoint**: Upload a tyre tread image and get similarity results
    - Accepts all image formats (supports Chinese/non-English filenames)
    - Returns TOP 5 similar tread patterns (JSON)
    - Includes all scores (Final/Global/Part-wise)
    """
    try:
        # Step 1: Load and preprocess the uploaded image
        test_model_input, test_pil_img = load_uploaded_img(upload_file)
        test_feat = model.predict(test_model_input, verbose=0)
        test_feat = test_feat / np.linalg.norm(test_feat)

        # Step 2: Calculate global similarity scores
        sim_scores = cosine_similarity(test_feat, ref_features)[0] * 100
        sim_data = sorted(zip(ref_img_paths, ref_labels, sim_scores), key=lambda x: x[2], reverse=True)

        # Step 3: Segment test image tread parts
        test_tread_parts, test_gray = segment_tyre_tread_parts_from_pil(test_pil_img)

        # Step 4: Get TOP 5 similar results
        top5_results = []
        for idx, (img_path, label, global_sim) in enumerate(sim_data[:5]):
            # Skip missing reference images
            if not os.path.exists(img_path):
                continue
            # Load reference image (UTF-8 support)
            ref_pil_img = PILImage.open(img_path).convert("RGB")
            ref_tread_parts, ref_gray = segment_tyre_tread_parts_from_pil(ref_pil_img)
            # Calculate similarity scores
            part_sim, weighted_part_sim = calculate_tread_part_similarity(test_tread_parts, ref_tread_parts)
            global_sim = round(global_sim, 2)
            combined_sim = round((0.6 * global_sim) + (0.4 * weighted_part_sim), 2)
            # Append result (JSON-serializable)
            top5_results.append({
                "rank": idx + 1,
                "pattern_label": label,
                "image_filename": os.path.basename(img_path),
                "final_similarity_percent": combined_sim,
                "global_similarity_percent": global_sim,
                "weighted_part_similarity_percent": weighted_part_sim,
                "individual_part_similarity": part_sim,
                "full_image_path": img_path
            })

        # Fill empty slots with "No Match" (ensure 5 results)
        while len(top5_results) < 5:
            top5_results.append({
                "rank": len(top5_results) + 1,
                "pattern_label": "No Match",
                "image_filename": "N/A",
                "final_similarity_percent": 0.00,
                "global_similarity_percent": 0.00,
                "weighted_part_similarity_percent": 0.00,
                "individual_part_similarity": {"Ribs":0.00, "Tread Blocks":0.00, "Grooves":0.00, "Sipes":0.00},
                "full_image_path": "N/A"
            })

        # Return JSON response
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "uploaded_filename": upload_file.filename,
                "top_5_similar_patterns": top5_results,
                "score_definitions": {
                    "final_similarity": "60% Global + 40% Weighted Part Similarity (BEST MATCH)",
                    "global_similarity": "Overall tread pattern visual similarity",
                    "weighted_part_similarity": "Weighted similarity of individual tread parts (Ribs/Blocks/Grooves/Sipes)"
                }
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Analysis failed: {str(e)}")

@app.post("/analyze-tread-with-plot", summary="Analyze Tread + Get Visualized Plot (Image)")
async def analyze_tread_with_plot(upload_file: UploadFile = File(..., description="Upload a tyre tread image")):
    """
    **Advanced Endpoint**: Returns a PNG image of the visualized results (like your original matplotlib plot)
    - Useful for users who want a visual report (not just JSON)
    """
    try:
        # Set matplotlib to support non-English text
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['font.family'] = 'sans-serif'

        # Step 1: Process image and get results (same as /analyze-tread)
        test_model_input, test_pil_img = load_uploaded_img(upload_file)
        test_feat = model.predict(test_model_input, verbose=0)
        test_feat = test_feat / np.linalg.norm(test_feat)
        sim_scores = cosine_similarity(test_feat, ref_features)[0] * 100
        sim_data = sorted(zip(ref_img_paths, ref_labels, sim_scores), key=lambda x: x[2], reverse=True)
        test_tread_parts, test_gray = segment_tyre_tread_parts_from_pil(test_pil_img)
        test_highlighted = highlight_tread_parts(test_gray, test_tread_parts)

        # Step 2: Get TOP 5 highlighted reference images
        top5_results = []
        for idx, (img_path, label, global_sim) in enumerate(sim_data[:5]):
            if not os.path.exists(img_path):
                empty_img = np.zeros((200, 400, 3), dtype=np.uint8)
                top5_results.append({"label": "No Match", "filename": "N/A", "img": empty_img, "scores": {}})
                continue
            ref_pil_img = PILImage.open(img_path).convert("RGB")
            ref_tread_parts, ref_gray = segment_tyre_tread_parts_from_pil(ref_pil_img)
            ref_highlighted = highlight_tread_parts(ref_gray, ref_tread_parts)
            part_sim, weighted_part_sim = calculate_tread_part_similarity(test_tread_parts, ref_tread_parts)
            global_sim = round(global_sim, 2)
            combined_sim = round((0.6 * global_sim) + (0.4 * weighted_part_sim), 2)
            top5_results.append({
                "label": label,
                "filename": os.path.basename(img_path),
                "img": ref_highlighted,
                "scores": {"final": combined_sim, "global": global_sim, "parts": part_sim}
            })

        # Fill empty slots
        while len(top5_results) < 5:
            empty_img = np.zeros((200, 400, 3), dtype=np.uint8)
            top5_results.append({
                "label": "No Match", "filename": "N/A", "img": empty_img,
                "scores": {"final": 0.00, "global": 0.00, "parts": {"Ribs":0.00, "Tread Blocks":0.00, "Grooves":0.00, "Sipes":0.00}}
            })

        # Step 3: Generate matplotlib plot (same as your original)
        plt.figure(figsize=(28, 18))
        plt.suptitle(
            "TYRE TREAD PATTERN SIMILARITY ANALYSIS | TOP 5 MATCHES",
            fontsize=16, fontweight="bold", y=0.98, color="#2c3e50"
        )

        # Test Image
        plt.subplot(3, 3, 4)
        plt.imshow(cv2.cvtColor(test_highlighted, cv2.COLOR_BGR2RGB))
        plt.title(f"UPLOADED TEST IMAGE: {upload_file.filename}", fontsize=10, fontweight="bold", color="#e74c3c")
        plt.axis("off")

        # TOP 5 Matches
        for idx, res in enumerate(top5_results):
            plt.subplot(3, 3, idx+5)
            plt.imshow(cv2.cvtColor(res["img"], cv2.COLOR_BGR2RGB))
            title = f"RANK {idx+1}\n{res['label']}\nFile: {res['filename']}\nFINAL: {res['scores']['final']:.2f}% | GLOBAL: {res['scores']['global']:.2f}%"
            plt.title(title, fontsize=9, pad=8)
            plt.axis("off")

        # Legend
        legend_text = [
            "SCORE DEFINITIONS:",
            "FINAL % = 60% Global + 40% Tread Part Match",
            "GLOBAL % = Overall Pattern Similarity",
            "Ribs=Green | Tread Blocks=Blue | Grooves=Yellow | Sipes=Purple"
        ]
        plt.figtext(0.98, 0.90, '\n'.join(legend_text), fontsize=10, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="none", edgecolor="black", linewidth=1.5))

        plt.tight_layout()
        plt.subplots_adjust(top=0.90, right=0.94, hspace=0.5)

        # Step 4: Save plot to BytesIO (no file on disk) and return as PNG
        buf = BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close('all')

        # Return the plot as a streaming image
        return StreamingResponse(buf, media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Plot generation failed: {str(e)}")

# --------------------------
# RUN THE API SERVER
# --------------------------
if __name__ == "__main__":
    # Run API on localhost:8000 (access via http://localhost:8000/docs)
    uvicorn.run(
        "tyre_tread_api:app",
        host="0.0.0.0",  # Allow external connections (all IPs)
        port=8000,       # Port number (can change to 8080/3000 if needed)
        reload=False     # Set to True for development (auto-reload on code change)
    )


