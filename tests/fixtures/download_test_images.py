"""Download test car images from the web for integration testing.

Images are cached in tests/fixtures/images/ so downloads happen once.
Can be used as a standalone script or as a pytest fixture via conftest.

Usage:
    python tests/fixtures/download_test_images.py
    python tests/fixtures/download_test_images.py --refresh
"""

import argparse
import json
import urllib.request
from pathlib import Path

# Directory where images are cached
IMAGES_DIR = Path(__file__).parent / "images"
MANIFEST_PATH = IMAGES_DIR / "manifest.json"

# Public domain / freely licensed car images for testing.
# These are from Unsplash (free license) and other open sources.
# We use small/thumbnail versions to keep downloads fast.
TEST_IMAGES = [
    {
        "filename": "white_suv_01.jpg",
        "url": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=640",
        "description": "White SUV in parking lot",
        "expected_vehicles": 1,
    },
    {
        "filename": "sedan_parking_lot_01.jpg",
        "url": "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=640",
        "description": "Red sports car",
        "expected_vehicles": 1,
    },
    {
        "filename": "parking_lot_multiple_01.jpg",
        "url": "https://images.unsplash.com/photo-1590674899484-d5640e854abe?w=640",
        "description": "Multiple cars in parking lot",
        "expected_vehicles": 2,
    },
    {
        "filename": "white_car_02.jpg",
        "url": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=640",
        "description": "White car on road",
        "expected_vehicles": 1,
    },
    {
        "filename": "suv_with_rack_01.jpg",
        "url": "https://images.unsplash.com/photo-1519641471654-76ce0107ad1b?w=640",
        "description": "SUV with roof rack",
        "expected_vehicles": 1,
    },
    {
        "filename": "pickup_truck_01.jpg",
        "url": "https://images.unsplash.com/photo-1558618666-fcd25c85f82e?w=640",
        "description": "Pickup truck",
        "expected_vehicles": 1,
    },
    {
        "filename": "empty_lot_01.jpg",
        "url": "https://images.unsplash.com/photo-1573348722427-f1d6819fdf98?w=640",
        "description": "Empty or nearly empty parking area",
        "expected_vehicles": 0,
    },
    {
        "filename": "sedan_02.jpg",
        "url": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=640",
        "description": "Sedan close-up",
        "expected_vehicles": 1,
    },
]


def download_images(refresh: bool = False) -> list[dict]:
    """Download test images if not already cached. Returns manifest entries."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    for entry in TEST_IMAGES:
        dest = IMAGES_DIR / entry["filename"]
        if dest.exists() and not refresh:
            manifest.append(entry)
            continue

        print(f"Downloading {entry['filename']}...")
        try:
            req = urllib.request.Request(
                entry["url"],
                headers={"User-Agent": "parking-test-suite/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                dest.write_bytes(resp.read())
            manifest.append(entry)
            print(f"  -> Saved to {dest}")
        except Exception as e:
            print(f"  -> FAILED: {e}")
            # Don't include failed downloads in manifest
            continue

    # Write manifest for test consumption
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"\nDownloaded {len(manifest)}/{len(TEST_IMAGES)} images")
    return manifest


def load_manifest() -> list[dict]:
    """Load the cached manifest, or return empty list if not downloaded yet."""
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download test car images")
    parser.add_argument("--refresh", action="store_true", help="Re-download all images")
    args = parser.parse_args()
    download_images(refresh=args.refresh)
