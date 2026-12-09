"""Open Images 강아지 박스 중 마스크가 없는 것에 SAM으로 마스크를 만든다.

실행: (sam 폴더의 가상 환경을 켠 뒤) python sam_masks.py
입력: images/pictures (정리 후 남은 사진)
      images/validation-annotations-bbox.csv (Open Images 박스)
      images/dog_masks.csv (Open Images 마스크가 이미 있는 박스 목록)
      sam 폴더의 SAM 모델 파일 (sam_vit_h_4b8939.pth 또는 sam_vit_b_01ec64.pth 등)
출력: images/sam_masks/<사진ID>_sam_<번호>.png (흑백, 0 = 배경, 255 = 강아지)
      images/sam_masks.csv (마스크별 박스 좌표, SAM 품질 점수)
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry


SAM_DIR = Path(__file__).resolve().parent          # 이 파일이 있는 sam 폴더
IMAGES_DIR = SAM_DIR.parent / "images"
PICTURE_DIR = IMAGES_DIR / "pictures"
BBOX_CSV = IMAGES_DIR / "validation-annotations-bbox.csv"
EXISTING_MASKS_CSV = IMAGES_DIR / "dog_masks.csv"
OUTPUT_DIR = IMAGES_DIR / "sam_masks"
OUTPUT_CSV = IMAGES_DIR / "sam_masks.csv"

DOG_LABEL = "/m/0bt9lr"   # Open Images의 Dog 클래스 ID

# SAM 공식 모델 파일 이름 → 모델 종류. sam 폴더에 있는 파일 중 위에서부터 먼저 찾은 것을 쓴다.
CHECKPOINTS = [
    ("sam_vit_h_4b8939.pth", "vit_h"),
    ("sam_vit_l_0b3195.pth", "vit_l"),
    ("sam_vit_b_01ec64.pth", "vit_b"),
]

# 같은 박스가 두 CSV에 소수점 자릿수만 다르게 적혀 있어서(6자리 / 8자리) 차이를 허용한다.
# 자릿수 차이로 생기는 오차는 0.000001 이하라서, 이보다 훨씬 큰 0.001로 둔다.
SAME_BOX_TOLERANCE = 0.001

COLUMNS = ["mask_file", "image_id", "x1", "y1", "x2", "y2", "sam_score", "model"]


def read_image(path):
    """한글 경로에서도 읽히도록 바이트로 읽어 해석한다. 없거나 실패하면 None."""
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_png(path, image):
    """한글 경로에서도 저장되도록 PNG로 인코딩한 뒤 파일에 쓴다."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 인코딩 실패: {path}")
    encoded.tofile(str(path))


def find_checkpoint():
    for file_name, model_type in CHECKPOINTS:
        path = SAM_DIR / file_name
        if path.is_file():
            return path, model_type
    names = ", ".join(name for name, _ in CHECKPOINTS)
    raise FileNotFoundError(f"sam 폴더에 SAM 모델 파일이 없습니다. 필요한 파일 중 하나: {names}")


def box_of(row, prefix=""):
    """CSV 한 줄에서 박스 좌표 (x최소, x최대, y최소, y최대)를 0~1 비율 실수로 꺼낸다."""
    return tuple(float(row[prefix + key]) for key in ("XMin", "XMax", "YMin", "YMax"))


def load_existing_boxes():
    """Open Images 마스크가 이미 있는 박스를 사진ID별로 모은다."""
    existing = {}
    with open(EXISTING_MASKS_CSV, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            existing.setdefault(row["ImageID"], []).append(box_of(row, prefix="Box"))
    return existing


def has_existing_mask(box, existing_boxes):
    return any(
        all(abs(a - b) <= SAME_BOX_TOLERANCE for a, b in zip(box, other))
        for other in existing_boxes
    )


def collect_targets(remaining_ids, existing):
    """마스크를 새로 만들 강아지 박스를 고른다. 건너뛴 이유도 센다."""
    targets = []
    skipped = {"이미 마스크 있음": 0, "여러 마리 묶음 박스": 0, "그림·인형 등": 0}
    box_count = {}   # 사진ID별로 몇 번째 강아지 박스인지
    with open(BBOX_CSV, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            if row["LabelName"] != DOG_LABEL or image_id not in remaining_ids:
                continue
            index = box_count.get(image_id, 0)
            box_count[image_id] = index + 1
            box = box_of(row)
            if has_existing_mask(box, existing.get(image_id, [])):
                skipped["이미 마스크 있음"] += 1
            elif row["IsGroupOf"] == "1":
                skipped["여러 마리 묶음 박스"] += 1
            elif row["IsDepiction"] == "1":
                skipped["그림·인형 등"] += 1
            else:
                targets.append((image_id, index, box))
    return targets, skipped


def main():
    remaining_ids = {path.stem for path in PICTURE_DIR.glob("*.jpg")}
    print(f"남은 사진 {len(remaining_ids)}장")

    targets, skipped = collect_targets(remaining_ids, load_existing_boxes())
    print(f"SAM 대상 박스 {len(targets)}개 / 건너뜀 {skipped}")

    checkpoint, model_type = find_checkpoint()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"모델 {model_type} ({checkpoint.name}), 장치 {device}")
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device)
    predictor = SamPredictor(sam)

    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = []
    current_id = None
    for image_id, index, (x_min, x_max, y_min, y_max) in targets:
        if image_id != current_id:
            # 사진이 바뀔 때만 사진을 새로 넣는다. 같은 사진의 박스끼리는 계산을 재사용한다.
            picture = read_image(PICTURE_DIR / f"{image_id}.jpg")
            if picture is None:
                print(f"  {image_id}: 사진 읽기 실패, 건너뜀")
                current_id = None
                continue
            predictor.set_image(picture, image_format="BGR")
            current_id = image_id
            height, width = picture.shape[:2]

        # 0~1 비율 좌표 → 픽셀 좌표 [x1, y1, x2, y2]
        box = np.array([x_min * width, y_min * height, x_max * width, y_max * height])
        with torch.inference_mode():
            masks, scores, _ = predictor.predict(box=box, multimask_output=False)

        mask_file = f"{image_id}_sam_{index}.png"
        write_png(OUTPUT_DIR / mask_file, masks[0].astype(np.uint8) * 255)
        rows.append({
            "mask_file": mask_file, "image_id": image_id,
            "x1": round(box[0]), "y1": round(box[1]), "x2": round(box[2]), "y2": round(box[3]),
            "sam_score": round(float(scores[0]), 4), "model": model_type,
        })
        print(f"  {mask_file}  점수 {scores[0]:.3f}")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"마스크 {len(rows)}개 저장 → {OUTPUT_DIR}")
    print(f"{OUTPUT_CSV} 저장")


if __name__ == "__main__":
    main()
