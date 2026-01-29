import os
os.environ["SHAPE_RESTORE_SHX"] = "YES"

import re
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
import geopandas as gpd
import matplotlib.pyplot as plt
from datetime import datetime
import cv2
from sklearn.cluster import KMeans


# PATH SETTINGS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FOREST_FOLDER = BASE_DIR
BOUNDARY_FOLDER = os.path.join(BASE_DIR, "Boundaries")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


#  IMAGE SAVING FUNCTIONS (Safe Saving without RAM crash)

def save_image(img, out_path, cmap=None, max_size=900):
    """
    Saves an image safely by downsampling (to avoid memory errors)
    """
    h, w = img.shape[:2]

    scale = min(max_size / max(h, w), 1.0)
    new_w = int(w * scale)
    new_h = int(h * scale)

    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    plt.figure(figsize=(8, 6))
    plt.imshow(img_resized, cmap=cmap if cmap else None)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_before_after(img_before, img_after, title_before, title_after, out_path, max_size=900):
    """
    Save BEFORE and AFTER images side-by-side
    """

    def resize(img):
        h, w = img.shape[:2]
        scale = min(max_size / max(h, w), 1.0)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    img_before = resize(img_before)
    img_after = resize(img_after)

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(img_before)
    plt.title(title_before)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img_after)
    plt.title(title_after)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_before_after_change(img_before, img_after, img_change, out_path, max_size=900):
    """
    Save BEFORE + AFTER + CHANGE in one single row
    """

    def resize(img):
        h, w = img.shape[:2]
        scale = min(max_size / max(h, w), 1.0)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    img_before = resize(img_before)
    img_after = resize(img_after)
    img_change = resize(img_change)

    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(img_before)
    plt.title("BEFORE Landcover")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(img_after)
    plt.title("AFTER Landcover")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img_change, cmap="gray")
    plt.title("CHANGE MASK (White=Changed)")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# STEP 1: LOAD ALL SHAPEFILES

shp_files = [
    os.path.join(BOUNDARY_FOLDER, f)
    for f in os.listdir(BOUNDARY_FOLDER)
    if f.endswith(".shp")
]

if not shp_files:
    raise FileNotFoundError(" No .shp files found inside Boundaries folder!")

print(" Found shapefiles:")
for shp in shp_files:
    print(" -", os.path.basename(shp))


# STEP 2: LOAD ALL TIFF IMAGES

tif_files = [
    os.path.join(FOREST_FOLDER, f)
    for f in os.listdir(FOREST_FOLDER)
    if f.endswith(".tif")
]

if len(tif_files) < 2:
    raise ValueError(" Need at least 2 .tif images for change detection!")

print("\nFound TIFF images:")
for tif in tif_files:
    print(" -", os.path.basename(tif))


# STEP 3: SORT TIFF IMAGES BY DATE FROM NAME


def extract_date_from_name(filename):
    """
    Looks for a date like 25-APR-2024 inside filename and returns datetime object
    """
    match = re.search(r"(\d{2}-[A-Z]{3}-\d{4})", filename)
    if match:
        return datetime.strptime(match.group(1), "%d-%b-%Y")
    return None

tif_files = sorted(
    tif_files,
    key=lambda x: extract_date_from_name(os.path.basename(x)) or datetime.min
)

print("\n TIFF images sorted by date:")
for tif in tif_files:
    print(" -", os.path.basename(tif), "=>", extract_date_from_name(os.path.basename(tif)))


# STEP 4: FUNCTIONS FOR CLIPPING + RESAMPLING

def read_boundary(shp_path):
    """
    Reads shapefile and ensures CRS is available
    """
    try:
        gdf = gpd.read_file(shp_path)
    except Exception:
        gdf = gpd.read_file(shp_path, engine="fiona")

    # If CRS missing, assign EPSG:4326
    if gdf.crs is None:
        print(f" CRS missing for {os.path.basename(shp_path)} → Assigning EPSG:4326")
        gdf = gdf.set_crs(epsg=4326)

    return gdf


def clip_image_to_boundary(tif_path, gdf):
    """
    Clips the raster based on boundary polygon(s)
    """
    with rasterio.open(tif_path) as src:
        gdf = gdf.to_crs(src.crs)  # match CRS with raster
        clipped_img, clipped_transform = mask(src, gdf.geometry, crop=True)

        meta = src.meta.copy()
        meta.update({
            "height": clipped_img.shape[1],
            "width": clipped_img.shape[2],
            "transform": clipped_transform
        })

    return clipped_img, meta


def resample_raster_to_reference(src_img, src_meta, ref_meta):
    """
    Resample AFTER image into BEFORE image size/grid
    """
    bands, _, _ = src_img.shape
    ref_h, ref_w = ref_meta["height"], ref_meta["width"]

    dst = np.zeros((bands, ref_h, ref_w), dtype=np.float32)

    for b in range(bands):
        reproject(
            source=src_img[b].astype(np.float32),
            destination=dst[b],
            src_transform=src_meta["transform"],
            src_crs=src_meta["crs"],
            dst_transform=ref_meta["transform"],
            dst_crs=ref_meta["crs"],
            resampling=Resampling.bilinear
        )

    return dst


# STEP 5: CHANGE DETECTION FUNCTION

def detect_changes(before_img, after_img, threshold=0.25):
    """
    Computes absolute difference map and creates change mask
    """
    before_gray = np.mean(before_img, axis=0).astype(np.float32)
    after_gray = np.mean(after_img, axis=0).astype(np.float32)

    diff = np.abs(after_gray - before_gray)

    # normalize between 0 and 1
    diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-10)

    change_mask = (diff_norm > threshold).astype(np.uint8)

    return diff_norm, change_mask


# STEP 6: KMEANS LAND COVER SEGMENTATION

def kmeans_landcover(img, k=3, sample_pixels=60000):
    """
    Separates image into landcover types using KMeans:
    - vegetation
    - water
    - other
    """
    bands, h, w = img.shape

    X = img.reshape(bands, -1).T.astype(np.float32)

    # normalize data
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)

    # sample pixels to train faster
    idx = np.random.choice(X.shape[0], size=min(sample_pixels, X.shape[0]), replace=False)
    X_sample = X[idx]

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_sample)

    labels = kmeans.predict(X).reshape(h, w)

    centers = kmeans.cluster_centers_
    brightness = centers.mean(axis=1)

    water_cluster = np.argmin(brightness)       # darkest cluster
    vegetation_cluster = np.argmax(brightness)  # brightest cluster

    water = (labels == water_cluster).astype(np.uint8)
    vegetation = (labels == vegetation_cluster).astype(np.uint8)
    other = ((labels != water_cluster) & (labels != vegetation_cluster)).astype(np.uint8)

    return vegetation, water, other


def calculate_landcover_percent(veg, water, other):
    total = veg.size
    return (
        100 * veg.sum() / total,
        100 * water.sum() / total,
        100 * other.sum() / total
    )


def create_landcover_rgb(veg, water, other):
    """
    Convert masks to RGB image
    veg = green
    water = blue
    other = gray
    """
    h, w = veg.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    rgb[veg == 1] = [0, 1, 0]
    rgb[water == 1] = [0, 0, 1]
    rgb[other == 1] = [0.5, 0.5, 0.5]

    return rgb


# MAIN PROCESS

before_tif = tif_files[0]
after_tif = tif_files[-1]

print("\n COMPARING:")
print("BEFORE:", os.path.basename(before_tif))
print("AFTER :", os.path.basename(after_tif))

report_path = os.path.join(OUTPUT_FOLDER, "report.txt")
report_lines = [
    f"BEFORE IMAGE: {os.path.basename(before_tif)}",
    f"AFTER IMAGE : {os.path.basename(after_tif)}",
    ""
]

for shp in shp_files:
    boundary_name = os.path.splitext(os.path.basename(shp))[0]

    print("\n===================================")
    print(f"Processing Boundary: {boundary_name}")
    print("===================================")

    report_lines.append("===================================")
    report_lines.append(f"Boundary: {boundary_name}")
    report_lines.append("===================================")

    # Load boundary polygon
    gdf = read_boundary(shp)

    # Clip rasters
    before_crop, before_meta = clip_image_to_boundary(before_tif, gdf)
    after_crop, after_meta = clip_image_to_boundary(after_tif, gdf)

    # Resample after-image to match before-image size
    after_resampled = resample_raster_to_reference(after_crop, after_meta, before_meta)

    # Landcover maps
    veg_b, water_b, other_b = kmeans_landcover(before_crop)
    veg_a, water_a, other_a = kmeans_landcover(after_resampled)

    # Stats
    veg_bp, water_bp, other_bp = calculate_landcover_percent(veg_b, water_b, other_b)
    veg_ap, water_ap, other_ap = calculate_landcover_percent(veg_a, water_a, other_a)

    report_lines.append("STATISTICS:")
    report_lines.append(f"  BEFORE -> Greenery: {veg_bp:.2f}%, Water: {water_bp:.2f}%, Others: {other_bp:.2f}%")
    report_lines.append(f"  AFTER  -> Greenery: {veg_ap:.2f}%, Water: {water_ap:.2f}%, Others: {other_ap:.2f}%")
    report_lines.append(f"  CHANGE -> Greenery: {(veg_ap-veg_bp):+.2f}%, Water: {(water_ap-water_bp):+.2f}%")
    report_lines.append("")

    # Create RGB landcover images
    lc_before = create_landcover_rgb(veg_b, water_b, other_b)
    lc_after = create_landcover_rgb(veg_a, water_a, other_a)

    # Save landcover images
    save_image(lc_before, os.path.join(OUTPUT_FOLDER, f"{boundary_name}_landcover_before.png"))
    save_image(lc_after, os.path.join(OUTPUT_FOLDER, f"{boundary_name}_landcover_after.png"))

    # Save before/after comparison
    save_before_after(
        lc_before,
        lc_after,
        f"{boundary_name} BEFORE",
        f"{boundary_name} AFTER",
        os.path.join(OUTPUT_FOLDER, f"{boundary_name}_before_after_landcover.png")
    )

    # Change detection
    diff_map, change_mask = detect_changes(before_crop, after_resampled, threshold=0.25)
    change_percent = (change_mask.sum() / change_mask.size) * 100

    report_lines.append(f"Overall change detected: {change_percent:.2f}%")
    report_lines.append("")

    # Save change maps
    save_image(diff_map, os.path.join(OUTPUT_FOLDER, f"{boundary_name}_difference.png"), cmap="hot")
    save_image(change_mask, os.path.join(OUTPUT_FOLDER, f"{boundary_name}_change_mask.png"), cmap="gray")

    # Save all three in one image
    save_before_after_change(
        lc_before,
        lc_after,
        change_mask,
        os.path.join(OUTPUT_FOLDER, f"{boundary_name}_before_after_change.png")
    )

    print(f"Outputs saved for boundary: {boundary_name}")


# SAVE REPORT

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print("\nFULL ANALYSIS COMPLETED")
print(f"Output Folder: {OUTPUT_FOLDER}")
print(f"Report File  : {report_path}")
