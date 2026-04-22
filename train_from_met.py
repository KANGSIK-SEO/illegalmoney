"""
MET Museum API에서 유럽 회화 이미지를 받아 위작 감별 모델 학습
"""
import sys
import time
import urllib.request
from pathlib import Path
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from app.detector import AnomalyDetector

MET_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1/search"
MET_OBJECT = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
MODEL_PATH = Path("models/detector.pkl")
TARGET_COUNT = 200
MAX_WORKERS = 6  # i5 6코어


def fetch_object_ids(limit: int) -> list[int]:
    print(f"MET API에서 유럽 회화 ID 수집 중...")
    params = {
        "hasImages": "true",
        "isPublicDomain": "true",
        "departmentId": 9,
        "q": "painting",
    }
    res = requests.get(MET_SEARCH, params=params, timeout=10)
    ids = res.json().get("objectIDs", [])
    print(f"  총 {len(ids)}개 발견 → {limit}개 사용")
    return ids[:limit * 3]  # 다운로드 실패 대비 여유분


def fetch_image(object_id: int) -> Image.Image | None:
    try:
        res = requests.get(MET_OBJECT.format(object_id), timeout=8)
        data = res.json()
        url = data.get("primaryImageSmall") or data.get("primaryImage")
        if not url:
            return None
        img_res = requests.get(url, timeout=10)
        img = Image.open(BytesIO(img_res.content)).convert("RGB")
        return img
    except Exception:
        return None


def download_images(ids: list[int], target: int) -> list[Image.Image]:
    images = []
    failed = 0
    print(f"이미지 다운로드 중 (목표: {target}장, 워커: {MAX_WORKERS}개)...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_image, oid): oid for oid in ids}
        for future in as_completed(futures):
            if len(images) >= target:
                break
            img = future.result()
            if img:
                images.append(img)
                print(f"  [{len(images)}/{target}] 완료", end="\r")
            else:
                failed += 1

    print(f"\n  다운로드 완료: {len(images)}장 성공, {failed}개 실패")
    return images[:target]


def main():
    MODEL_PATH.parent.mkdir(exist_ok=True)

    ids = fetch_object_ids(TARGET_COUNT)

    t0 = time.time()
    images = download_images(ids, TARGET_COUNT)

    if len(images) < 5:
        print("이미지가 너무 적습니다. 네트워크를 확인하세요.")
        sys.exit(1)

    print(f"\n모델 학습 중 ({len(images)}장)...")
    detector = AnomalyDetector()
    detector.fit(images)

    elapsed = time.time() - t0
    print(f"  학습 완료! ({elapsed:.1f}초)")
    print(f"  이상치 임계값: {detector.threshold:.4f}")

    detector.save(MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")
    print("이제 Docker 컨테이너에서 사용 가능합니다.")


if __name__ == "__main__":
    main()
