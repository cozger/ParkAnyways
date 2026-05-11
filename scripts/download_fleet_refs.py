"""Download reference photos for UCSD parking enforcement fleet vehicles.

Pulls images from Wikimedia Commons (primary) into per-vehicle dirs under
data/reference/fleet_refs/. Skips files that already exist and are >20KB.
"""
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
    """Convert a /thumb/<hash>/<name>/<NNNpx-name> URL to the original full-res URL."""
    if "/thumb/" not in thumb_url:
        return thumb_url
    head, tail = thumb_url.split("/thumb/", 1)
    parts = tail.split("/")
    # parts looks like: ['9', '92', 'GEM_e4.jpg', '120px-GEM_e4.jpg']
    if len(parts) >= 4:
        return f"{head}/{parts[0]}/{parts[1]}/{parts[2]}"
    return thumb_url


def download(url: str, out_path: Path, retries: int = 3) -> bool:
    if out_path.exists() and out_path.stat().st_size >= MIN_BYTES:
        # verify it isn't an HTML error page
        with out_path.open("rb") as f:
            magic = f.read(4)
        if magic[:2] == b"\xff\xd8" or magic[:4] == b"\x89PNG":
            print(f"  skip (exists): {out_path.name}")
            return True
    url = commons_orig(url)
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < MIN_BYTES:
                print(f"  too small ({len(data)}B): {url}")
                return False
            if data[:2] not in (b"\xff\xd8",) and data[:4] != b"\x89PNG":
                print(f"  not jpeg/png: {url}")
                return False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(data)
            print(f"  ok ({len(data)//1024}KB): {out_path.name}")
            return True
        except (URLError, HTTPError, TimeoutError) as e:
            print(f"  attempt {attempt+1} failed: {e}")
            time.sleep(1.5 * (attempt + 1))
    return False


# Per-vehicle URL lists. Use thumb URLs from commons; script converts to orig.
JOBS: dict[str, list[tuple[str, str]]] = {
    "gem_e4": [
        ("gem_e4_01_3qfront.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/92/GEM_e4.jpg"),
        ("gem_e4_02_side.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/94/2016_GEM_E4.jpg"),
        ("gem_e4_03_parade.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/3c/2016July4-Parade-33.jpg"),
    ],
    "gem_eLXD": [
        ("gem_eLXD_01_3q.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/a7/GEM_eLXD_electric_5314_DC_03_2009.jpg"),
        ("gem_eLXD_02_3q.jpg", "https://upload.wikimedia.org/wikipedia/commons/b/b6/GEM_eLXD_electric_5312_DC_03_2009.jpg"),
    ],
    "tacoma/gen2_2005_2015": [
        ("tacoma_gen2_01_nhtsa.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/e0/2009_Toyota_Tacoma_--_NHTSA.jpg"),
        ("tacoma_gen2_02_extcab.jpg", "https://upload.wikimedia.org/wikipedia/commons/0/0c/2009_Toyota_Tacoma_ext_cab.jpg"),
        ("tacoma_gen2_03_3qrear.jpg", "https://upload.wikimedia.org/wikipedia/commons/7/73/2010_Toyota_Tacoma_Double_Cab_Long_Bed_V6%2C_Rear_Left.jpg"),
        ("tacoma_gen2_04_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/e4/2012_Toyota_Tacoma_--_10-19-2011.jpg"),
        ("tacoma_gen2_05_trdpro.jpg", "https://upload.wikimedia.org/wikipedia/commons/8/8e/Toyota_Tacoma_TRD_Pro_%2816468182625%29.jpg"),
        ("tacoma_gen2_06_xrunner.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/54/Toyota-Tacoma-XRunner.jpg"),
    ],
    "tacoma/gen3_2016_2023": [
        ("tacoma_gen3_01_trd_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f8/2016_Toyota_Tacoma_TRD_Sport_Access_Cab_3.5L_front_5.14.19.jpg"),
        ("tacoma_gen3_02_trd_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/b/ba/2016_Toyota_Tacoma_TRD_Sport_Access_Cab_3.5L_rear_5.14.19.jpg"),
        ("tacoma_gen3_03_sr5_3qfront.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/a1/2019_Toyota_Tacoma_SR5_4WD_Access_Cab%2C_front_right%2C_09-03-2022.jpg"),
        ("tacoma_gen3_04_doublecab.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/ae/2018_Toyota_Tacoma_TRD_Sport_Double_Cab_3.5L_front%2C_Hagerty_6.1.19.jpg"),
        ("tacoma_gen3_05_sr.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f1/22_Toyota_Tacoma_SR.jpg"),
        ("tacoma_gen3_06_trd.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/49/Toyota_Tacoma_%28N300%29_TRD_IMG_6050.jpg"),
        ("tacoma_gen3_07_side.jpg", "https://upload.wikimedia.org/wikipedia/commons/e/ee/Toyota_Tacoma_%28N300%29_IMG_4118.jpg"),
        ("tacoma_gen3_08_pro_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/6/6d/2020_Toyota_Tacoma_TRD_Pro_front_NYIAS_2019.jpg"),
        ("tacoma_gen3_09_pro.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f1/Toyota_Tacoma_TRD_Pro_1X7A0433.jpg"),
        ("tacoma_gen3_10_lifeguard.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/2f/Toyota_Tacoma_Huntington_Beach_Lifeguard.jpg"),
        ("tacoma_gen3_11_trd_3q.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/5d/Toyota_Tacoma_%28N300%29_TRD_1X7A2438.jpg"),
    ],
    "tacoma/gen4_2024+": [
        ("tacoma_gen4_01_trd_offroad.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/57/Toyota_Tacoma_TRD_Off_Road_%28N400%29_IMG_9727_%28cropped%29.jpg"),
    ],
    "f250": [
        ("f250_01_crew17.jpg", "https://upload.wikimedia.org/wikipedia/commons/b/b0/%2717_Ford_F_250_Super_Duty_Crew_Cab.jpg"),
        ("f250_02_doublecab17.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/45/%2717_Ford_F-250_Super_Duty_Double_Cab.jpg"),
        ("f250_03_trj17.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/ad/%2717_Ford_F-250_Super_Duty_TRJ_Telecom.jpg"),
        ("f250_04_crewpng17.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/5f/%2717_Ford_Super_Duty_Crew_Cab_F-250.png"),
        ("f250_05_crew17b.jpg", "https://upload.wikimedia.org/wikipedia/commons/1/1b/%2717_Ford_Super_Duty_F-250_Crew_Cab.jpg"),
        ("f250_06_regular17.jpg", "https://upload.wikimedia.org/wikipedia/commons/d/d8/%2717_Ford_Super_Duty_Regular_Cab.jpg"),
        ("f250_07_cbd_crew.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/28/%2717-%2719_Ford_F-250_Super_Duty_Crew_Cab_CBD.jpg"),
        ("f250_08_cn_crewpng.png", "https://upload.wikimedia.org/wikipedia/commons/4/40/%2717-%2719_Ford_F-250_Super_Duty_Crew_Cab_CN.png"),
        ("f250_09_ext4x4.png", "https://upload.wikimedia.org/wikipedia/commons/1/1b/%2717-%2719_Ford_F-250_Super_Duty_Extended_Cab_4x4.png"),
        ("f250_10_gilbert_reg.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/fe/%2717-%2719_Ford_F-250_Super_Duty_Gilbert_Miller_Regular_Cab.jpg"),
        ("f250_11_pep_crew.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/a7/%2717-%2719_Ford_F-250_Super_Duty_PEP_Crew_Cab.jpg"),
        ("f250_12_xl_crew.JPG", "https://upload.wikimedia.org/wikipedia/commons/1/17/%2717-%2719_Ford_F-250_Super_Duty_XL_Crew_Cab_MEL.JPG"),
        ("f250_13_crew2022.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/55/%2720-%2722_Ford_F-250_Super_Duty_Crew.jpg"),
        ("f250_14_xlt19.jpg", "https://upload.wikimedia.org/wikipedia/commons/4/43/19_Ford_F-250_Super_Duty_XLT.jpg"),
        ("f250_15_oxfordwhite17.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/50/2017_Ford_F-250_in_Oxford_White_%28CN_Rail%29%2C_Front_Right%2C_05-21-2022.jpg"),
    ],
    "frontier": [
        ("frontier_01_nismo_rear.JPG", "https://upload.wikimedia.org/wikipedia/commons/4/46/%2705-%2708_Nissan_Frontier_Nismo_--_Rear.JPG"),
        ("frontier_02_extcab.JPG", "https://upload.wikimedia.org/wikipedia/commons/8/83/%2708_Nissan_Frontier_Extended_Cab_%28Loaner%29.JPG"),
        ("frontier_03_crewcab.JPG", "https://upload.wikimedia.org/wikipedia/commons/c/cc/%2709_Nissan_Frontier_Crew_Cab_%28MIAS%29.JPG"),
        ("frontier_04_0507.jpg", "https://upload.wikimedia.org/wikipedia/commons/d/d8/05-07_Nissan_Frontier.jpg"),
        ("frontier_05_xe_extcab.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/57/05-08_Nissan_Frontier_XE_extended_cab.jpg"),
        ("frontier_06_s.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/92/11_Nissan_Frontier_S.jpg"),
        ("frontier_07_sv.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/55/11_Nissan_Frontier_SV.jpg"),
        ("frontier_08_sl.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/3a/12_Nissan_Frontier_SL.jpg"),
        ("frontier_09_pro4x.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/3e/16_Nissan_Frontier_PRO-4X.jpg"),
        ("frontier_10_sv2020.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/a8/20_Nissan_Frontier_SV.jpg"),
    ],
    "smart_fortwo": [
        # third gen (W453/C453) - 2014+; many of these are 2nd gen but morphology still useful
        ("smart_fortwo_01_2016_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/1/1b/2016_Smart_Fortwo_Passion_Automatic_1.0_Front.jpg"),
        ("smart_fortwo_02_passion_front.JPG", "https://upload.wikimedia.org/wikipedia/commons/2/21/Smart_Fortwo_passion_front.JPG"),
        ("smart_fortwo_03_2011_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/1/1b/2011_Smart_Fortwo_Passion_MHD_Automatic_1.0_Rear.jpg"),
        ("smart_fortwo_04_ed_2013.JPG", "https://upload.wikimedia.org/wikipedia/commons/9/91/2013_Smart_Fortwo_Electric_Drive_--_2012_NYIAS.JPG"),
        ("smart_fortwo_05_coupe453_front.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/2a/Smart_Fortwo_Coup%C3%A9_Prime_%28C_453%29_%E2%80%93_Frontansicht%2C_16._Juni_2015%2C_D%C3%BCsseldorf.jpg"),
        ("smart_fortwo_06_coupe453_rear.jpg", "https://upload.wikimedia.org/wikipedia/commons/1/1b/Smart_Fortwo_Coup%C3%A9_Prime_%28C_453%29_%E2%80%93_Heckansicht%2C_16._Juni_2015%2C_D%C3%BCsseldorf.jpg"),
        ("smart_fortwo_07_brabus_cabrio.jpg", "https://upload.wikimedia.org/wikipedia/commons/a/ad/Smart_Brabus_Fortwo_Cabrio_%28A_453%29_%E2%80%93_Heckansicht%2C_19._September_2015%2C_Frankfurt.jpg"),
        ("smart_fortwo_08_453_iaa2019.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/99/Smart_Fortwo_453_IAA_2019_JM_0681.jpg"),
        ("smart_fortwo_09_453_iaa2019b.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/92/Smart_Fortwo_453_IAA_2019_JM_0683.jpg"),
        ("smart_fortwo_10_2008_brabus.JPG", "https://upload.wikimedia.org/wikipedia/commons/5/54/2008_Smart_Fortwo_Coupe_BRABUS_01.JPG"),
        ("smart_fortwo_11_parking.JPG", "https://upload.wikimedia.org/wikipedia/commons/b/b8/Smart_parking.JPG"),
        ("smart_fortwo_12_2008_cabrio.jpg", "https://upload.wikimedia.org/wikipedia/commons/8/8b/2008_Smart_ForTwo_Passion_convertible_--_04-22-2011_2.jpg"),
    ],
    "ranger": [
        ("ranger_01_2003_pair.jpg", "https://upload.wikimedia.org/wikipedia/commons/8/82/2003_Ford_Ranger_%26_1997_Mazda_B2300_Pick-Up_%2826494425712%29.jpg"),
        ("ranger_02_0105_a.jpg", "https://upload.wikimedia.org/wikipedia/commons/8/88/2001-05_Ford_Ranger.jpg"),
        ("ranger_03_0105_b.jpg", "https://upload.wikimedia.org/wikipedia/commons/0/04/01-05_Ranger.jpg"),
        ("ranger_04_0608.jpg", "https://upload.wikimedia.org/wikipedia/commons/f/f3/06-08_Ford_Ranger.jpg"),
        ("ranger_05_0607.jpg", "https://upload.wikimedia.org/wikipedia/commons/0/07/2006-07_Ford_Ranger.jpg"),
        ("ranger_06_extcab.JPG", "https://upload.wikimedia.org/wikipedia/commons/2/2e/Ford_Ranger_Ext_Cab.JPG"),
        ("ranger_07_0607b.jpg", "https://upload.wikimedia.org/wikipedia/commons/5/58/06-07_Ford_Ranger.jpg"),
        ("ranger_08_0607c.jpg", "https://upload.wikimedia.org/wikipedia/commons/3/35/2006-2007_Ford_Ranger.jpg"),
        ("ranger_09_fx4_extcab.JPG", "https://upload.wikimedia.org/wikipedia/commons/d/d1/Ford_Ranger_FX4_Extended_Cab.JPG"),
        ("ranger_10_2011_xlt.jpg", "https://upload.wikimedia.org/wikipedia/commons/9/99/2011_Ford_Ranger_XLT_--_NHTSA.jpg"),
        ("ranger_11_first.jpg", "https://upload.wikimedia.org/wikipedia/commons/6/6e/Ford-Ranger-1.jpg"),
        ("ranger_12_second.jpg", "https://upload.wikimedia.org/wikipedia/commons/2/2d/Ford_Ranger_.jpg"),
    ],
}


def main() -> int:
    total_ok = 0
    total_fail = 0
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
            time.sleep(0.4)
    print(f"\n=== TOTAL: {total_ok} ok, {total_fail} fail ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
