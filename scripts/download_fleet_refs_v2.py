"""Additional / retry downloads. Slower pace to avoid Wikimedia rate limits."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

UA = "ParkingResearchBot/1.0 (cozger@health.ucsd.edu) curl/python-urllib"
MIN_BYTES = 20_000
ROOT = Path("D:/Projects/parking/data/reference/fleet_refs")


def commons_orig(thumb_url: str) -> str:
    if "/thumb/" not in thumb_url:
        return thumb_url
    head, tail = thumb_url.split("/thumb/", 1)
    parts = tail.split("/")
    if len(parts) >= 4:
        return f"{head}/{parts[0]}/{parts[1]}/{parts[2]}"
    return thumb_url


def download(url: str, out_path: Path, retries: int = 4) -> bool:
    if out_path.exists() and out_path.stat().st_size >= MIN_BYTES:
        with out_path.open("rb") as f:
            magic = f.read(4)
        if magic[:2] == b"\xff\xd8" or magic[:4] == b"\x89PNG" or magic[:4] == b"RIFF":
            print(f"  skip (exists): {out_path.name}")
            return True
    url = commons_orig(url)
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < MIN_BYTES:
                print(f"  too small ({len(data)}B): {out_path.name}")
                return False
            if data[:2] not in (b"\xff\xd8",) and data[:4] != b"\x89PNG" and data[:4] != b"RIFF":
                print(f"  not jpeg/png/webp: {out_path.name}")
                return False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(data)
            print(f"  ok ({len(data)//1024}KB): {out_path.name}")
            return True
        except (URLError, HTTPError, TimeoutError) as e:
            msg = str(e)
            print(f"  attempt {attempt+1} failed: {msg}")
            # backoff longer on 429
            if "429" in msg:
                time.sleep(8 * (attempt + 1))
            else:
                time.sleep(2 * (attempt + 1))
    return False


JOBS: dict[str, list[tuple[str, str]]] = {
    # Retry the wikimedia downloads that 429'd
    "tacoma/gen3_2016_2023": [
        ("tacoma_gen3_03_sr5_3qfront.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/a1/2019_Toyota_Tacoma_SR5_4WD_Access_Cab%2C_front_right%2C_09-03-2022.jpg"),
    ],
    "f250": [
        ("f250_02_doublecab17.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/45/%2717_Ford_F-250_Super_Duty_Double_Cab.jpg"),
        ("f250_07_cbd_crew.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/28/%2717-%2719_Ford_F-250_Super_Duty_Crew_Cab_CBD.jpg"),
        ("f250_14_xlt19.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/43/19_Ford_F-250_Super_Duty_XLT.jpg"),
    ],
    "frontier": [
        ("frontier_07_sv.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/55/11_Nissan_Frontier_SV.jpg"),
    ],
    "smart_fortwo": [
        ("smart_fortwo_10_2008_brabus.JPG", "https://upload.wikimedia.org/wikipedia/commons/5/54/2008_Smart_Fortwo_Coupe_BRABUS_01.JPG"),
    ],
    "ranger": [
        ("ranger_07_0607b.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/58/06-07_Ford_Ranger.jpg"),
    ],
    # New: 4th gen tacoma — get a bunch more
    "tacoma/gen4_2024+": [
        ("tacoma_gen4_02_trd_off_black_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/25/2024_Toyota_Tacoma_TRD_Off_Road_black_rear.jpg"),
        ("tacoma_gen4_03_trd_off.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/3c/2024_Toyota_Tacoma_TRD_Off-Road.jpg"),
        ("tacoma_gen4_04_trd_sport_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/e6/2024_Toyota_Tacoma_TRD_Sport_front_view.jpg"),
        ("tacoma_gen4_05_trd_sport_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/b/bc/2024_Toyota_Tacoma_TRD_Sport_rear_view.jpg"),
        ("tacoma_gen4_06_sr5_silver_2025.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/9d/2025_Toyota_Tacoma_Double_Cab_SR5_4x4_in_Celestial_Silver_Metallic%2C_front_right%2C_2025-10-17.jpg"),
        ("tacoma_gen4_07_sr_xtracab_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/ea/2025_Toyota_Tacoma_SR_Xtracab%2C_front_5.4.25.jpg"),
        ("tacoma_gen4_08_sr_xtracab_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/ee/2025_Toyota_Tacoma_SR_Xtracab%2C_rear_5.4.25.jpg"),
        ("tacoma_gen4_09_limited.jpg", "https://upload.wikimedia.org/wikipedia/commons/1/17/24_Toyota_Tacoma_Limited.jpg"),
        ("tacoma_gen4_10_trd_sport.jpg", "https://upload.wikimedia.org/wikipedia/commons/c/c9/24_Toyota_Tacoma_TRD_Sport.jpg"),
        ("tacoma_gen4_11_sr5_2025.jpg", "https://upload.wikimedia.org/wikipedia/commons/0/07/25_Toyota_Tacoma_SR5.jpg"),
        ("tacoma_gen4_12_doublecab.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/3a/Toyota_Tacoma_N400_Double_Cab.jpg"),
        ("tacoma_gen4_13_trd_off_dsc.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f1/Toyota_Tacoma_TRD_Off_Road_%28N400%29_DSC_7353.jpg"),
        ("tacoma_gen4_14_trd_off_4444.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f9/Toyota_Tacoma_TRD_Off_Road_%28N400%29_IMG_4444.jpg"),
        ("tacoma_gen4_15_trd_off_9735.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/40/Toyota_Tacoma_TRD_Off_Road_%28N400%29_IMG_9735.jpg"),
    ],
    # GEM e2 (very similar morphology to e4 except 2-seater; only as last-resort fillers; skip e2)
    # GEM e4 manufacturer photos
    "gem_e4": [
        ("gem_e4_04_frost_3qfront.png", "https://www.gemcar.com/wp-content/uploads/2024/05/GEM-e4-MY24-studio-front3q-Arctic-Frost-Gloss-Premium-Seats-Black-Gray-Panoramic-Roof-Bumper-1200x675-c2b5ff2-1-1024x576.png"),
        ("gem_e4_05_frost_beauty.jpg", "https://www.gemcar.com/wp-content/uploads/2024/03/GEM-e4-arctic-frost-beauty-shot-MY24-1000x667-1aefa07.jpg"),
        ("gem_e4_06_frost_street.jpg", "https://www.gemcar.com/wp-content/uploads/2024/04/GEM-e4-MY24-artic-frost-lifestyle-couple-driving-street-panoramic-skyroof-1200x800-5b2df79.jpg"),
        ("gem_e4_07_frost_garage.jpg", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-MY24-lifestyle-arctic-frost-standard-charger-110v-outlet-garage-1200x800-5b2df79-e1690314650897.jpg"),
        ("gem_e4_08_frost_front.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-MY24-artic-frost-lifestyle-people-driving-front-view-headlights-rugged-bumper-7000x4669-16fd7e4.png"),
        ("gem_e4_09_frost_parked.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-MY24-artic-frost-lifestyle-parked-friends-exiting-car-parked-1200x800-9b9f185-2.png"),
        ("gem_e4_10_drive_front.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-MY24-lifestyle-driving-front-view-windshield-1200x800-9b9f185-1.png"),
        ("gem_e4_11_frost_passengers.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-MY24-lifestyle-artic-frost-passengers-driving-road-1200x800-9b9f185.png"),
        ("gem_e4_12_back.jpg", "https://www.gemcar.com/wp-content/uploads/2024/04/GEM-e4-MY24-artic-frost-detail-parked-back-view-600x400-bf06395.jpg"),
        ("gem_e4_13_color_lineup.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-color-lineup-website-model-pg-1.png"),
        ("gem_e4_14_topdown.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-e4-top-down-e1690319210371-576x1024.png"),
    ],
    "gem_eLXD": [
        ("gem_eLXD_03_model_page.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-eLXD-website-model-page-1024x576.png"),
        ("gem_eLXD_04_black_3qfront.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-eLXD-MY24-beauty-black-lbox-right-front-1200x800-9b9f185-1-1.png"),
        ("gem_eLXD_05_park_side.png", "https://www.gemcar.com/wp-content/uploads/2025/09/GEM-eL-XD-MY25-Park-Maintenance-Utility-Vehicle-Ladder-Storage-Side-600x400-9801ebf.png"),
        ("gem_eLXD_06_side.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-elXD-MY24-detail-lbox-black-white-side-view-1200x800-9b9f185-1-e1703882677643.png"),
        ("gem_eLXD_07_white_rear.png", "https://www.gemcar.com/wp-content/uploads/2025/09/GEM-eL-XD-MY25-White-Doors-Driving-Beacon-Light-Tools-Rear-Cargo-600x400-9801ebf.png"),
        ("gem_eLXD_08_black_lifestyle.jpg", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-eL-XD-Black-delivery-L-box-14-in-wheels-full-doors-man-walking-loading-zone-application-shot-MY24-1200x800-5b2df79-e1690391191888.jpg"),
        ("gem_eLXD_09_rear_open.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-eLXD-MY24-beauty-lbox-rear-open-backk-1200x800-9b9f185-e1690393557700.png"),
        ("gem_eLXD_10_park_road.png", "https://www.gemcar.com/wp-content/uploads/2025/09/GEM-eL-XD-MY25-Park-Maintenance-Utility-Vehicle-Park-Road-Side-600x400-9801ebf.png"),
        ("gem_eLXD_11_rear_loading.png", "https://www.gemcar.com/wp-content/uploads/2023/07/GEM-eLXD-MY24-lifestyle-rear-top-view-loading-boxes-1200x800-9b9f185-1.png"),
        ("gem_eLXD_12_park_landscape.jpg", "https://www.gemcar.com/wp-content/uploads/2025/01/GEM-eL-XD-MY25-Park-Maintenance-Utility-Vehicle-Park-Landscaping-1201x800-5b2df79-e1738179413257-1024x468.jpg"),
    ],
}


def main() -> int:
    total_ok = 0
    total_fail = 0
    failed = []
    for subdir, items in JOBS.items():
        print(f"\n=== {subdir} ===")
        outdir = ROOT / subdir
        outdir.mkdir(parents=True, exist_ok=True)
        for name, url in items:
            out_path = outdir / name
            if download(url, out_path):
                total_ok += 1
            else:
                total_fail += 1
                failed.append((subdir, name, url))
            time.sleep(1.0)  # slower pace
    print(f"\n=== TOTAL: {total_ok} ok, {total_fail} fail ===")
    if failed:
        print("Failed:")
        for s, n, u in failed:
            print(f"  {s}/{n}  {u}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
