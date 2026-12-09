"""가림 증강용 실루엣 후보를 검사해 CSV로 정리한다. 거르지는 않고 기록만 한다.

실행: python silhouette_stats.py
입력: images 폴더의 사진과 마스크 (MASK_SOURCES에 등록된 출처마다)
출력: images/silhouette_stats.csv
"""

import csv
from pathlib import Path

import cv2
import numpy as np


# 이 파일(mat 폴더)의 한 단계 위 = creamoff 폴더
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_DIR / "images"
OUTPUT_CSV = IMAGES_DIR / "silhouette_stats.csv"


def open_images_id(mask_path):
    """Open Images 마스크 이름 '<사진ID>_<클래스>_<박스ID>.png'에서 사진ID를 꺼낸다."""
    return mask_path.stem.split("_")[0]


# 마스크 출처 목록. 나중에 Grounded SAM 등으로 만든 마스크는 여기에 한 줄 추가한다.
# 마스크 형식 조건: 흑백 PNG, 0 = 배경, 0이 아닌 값 = 강아지. 사진과 크기는 달라도 됨.
MASK_SOURCES = [
    {
        "name": "openimages",                     # CSV의 source 열에 기록되는 이름
        "mask_dir": IMAGES_DIR / "dog_masks",     # 마스크 폴더
        "picture_dir": IMAGES_DIR / "pictures",   # 사진 폴더
        "picture_ext": ".jpg",                    # 사진 확장자
        "image_id": open_images_id,               # 마스크 파일 이름 → 사진ID 변환 함수
    },
    {
        "name": "sam",                            # sam/sam_masks.py가 만든 마스크
        "mask_dir": IMAGES_DIR / "sam_masks",
        "picture_dir": IMAGES_DIR / "pictures",
        "picture_ext": ".jpg",
        "image_id": open_images_id,               # '<사진ID>_sam_<번호>.png'도 맨 앞이 사진ID
    },
    # 예시 (Grounded SAM 결과를 추가할 때):
    # {
    #     "name": "grounded_sam",
    #     "mask_dir": IMAGES_DIR / "gsam_masks",
    #     "picture_dir": IMAGES_DIR / "gsam_pictures",
    #     "picture_ext": ".jpg",
    #     "image_id": lambda mask_path: mask_path.stem.rsplit("_", 1)[0],
    # },
]

COLUMNS = [
    "source", "mask_file", "image_id", "error",
    "picture_w", "picture_h", "mask_w", "mask_h", "aspect_diff",
    "area_px", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    "piece_count", "largest_piece_ratio", "cut_sides",
]


def read_image(path, flags):
    """경로에 한글이 있어도 읽히도록 파일을 바이트로 읽은 뒤 해석한다. 없거나 실패하면 None."""
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def measure(mask_path, source):
    """마스크 하나를 검사해 CSV 한 줄(딕셔너리)을 만든다."""
    image_id = source["image_id"](mask_path)
    row = {"source": source["name"], "mask_file": mask_path.name, "image_id": image_id, "error": ""}

    picture_path = source["picture_dir"] / (image_id + source["picture_ext"])
    picture = read_image(picture_path, cv2.IMREAD_COLOR)
    if picture is None:
        row["error"] = "사진 없음"
        return row
    mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        row["error"] = "마스크 읽기 실패"
        return row

    picture_h, picture_w = picture.shape[:2]
    mask_h, mask_w = mask.shape[:2]
    row.update(picture_w=picture_w, picture_h=picture_h, mask_w=mask_w, mask_h=mask_h)
    # 가로세로 비율 차이. 0에 가까우면 같은 사진, 크면 회전 등으로 어긋난 것
    row["aspect_diff"] = round(abs(picture_w / picture_h - mask_w / mask_h), 4)

    # 마스크를 사진 크기로 맞춘 뒤 0/1로 바꾼다. INTER_NEAREST는 값을 섞지 않는다.
    mask = cv2.resize(mask, (picture_w, picture_h), interpolation=cv2.INTER_NEAREST)
    binary = (mask > 0).astype(np.uint8)
    area = int(binary.sum())
    row["area_px"] = area
    if area == 0:
        row["error"] = "빈 마스크"
        return row

    # 강아지 영역을 감싸는 가장 작은 직사각형
    x, y, w, h = cv2.boundingRect(binary)
    row.update(bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h)

    # 서로 떨어진 덩어리 수와, 가장 큰 덩어리가 전체에서 차지하는 비율
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    piece_areas = stats[1:, cv2.CC_STAT_AREA]   # 0번은 배경이라 제외
    row["piece_count"] = len(piece_areas)
    row["largest_piece_ratio"] = round(float(piece_areas.max()) / area, 4)

    # 마스크가 사진의 어느 변에 닿았는지 (T=위, B=아래, L=왼쪽, R=오른쪽)
    sides = ""
    if binary[0, :].any():
        sides += "T"
    if binary[-1, :].any():
        sides += "B"
    if binary[:, 0].any():
        sides += "L"
    if binary[:, -1].any():
        sides += "R"
    row["cut_sides"] = sides
    return row


def main():
    rows = []
    for source in MASK_SOURCES:
        mask_paths = sorted(source["mask_dir"].glob("*.png"))
        print(f"[{source['name']}] 마스크 {len(mask_paths)}개")
        for mask_path in mask_paths:
            rows.append(measure(mask_path, source))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    errors = [row for row in rows if row["error"]]
    print(f"전체 {len(rows)}개 / 오류 {len(errors)}개")
    for row in errors:
        print(f"  {row['mask_file']}: {row['error']}")
    print(f"{OUTPUT_CSV} 저장")


if __name__ == "__main__":
    main()
