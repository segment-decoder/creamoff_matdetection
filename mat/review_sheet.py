"""실루엣 최종 점검용 검토 이미지를 만든다.

실행: python silhouette_stats.py  (먼저 실행해서 images/silhouette_stats.csv를 최신으로 만든다)
      python review_sheet.py
입력: images/silhouette_stats.csv (error가 빈 행만 사용), images/sam_masks.csv (있으면 SAM 점수 표시)
출력: images/review/sheet_01.jpg, sheet_02.jpg, ...  (칸마다 사진 위에 마스크를 겹친 그림)
      images/review/review_index.csv  (번호 ↔ 마스크 파일. exclude 열에 1을 적어 제외 표시)
"""

import csv

import cv2
import numpy as np

from silhouette_stats import IMAGES_DIR, MASK_SOURCES, OUTPUT_CSV as STATS_CSV, read_image


REVIEW_DIR = IMAGES_DIR / "review"
INDEX_CSV = REVIEW_DIR / "review_index.csv"
SAM_CSV = IMAGES_DIR / "sam_masks.csv"

# 화면 배치용 값 (학습과 무관, 보기 편하게 정한 값)
CELL = 300            # 칸 하나의 크기 (픽셀, 정사각형)
COLUMNS_PER_SHEET = 6
ROWS_PER_SHEET = 5
CROP_MARGIN = 0.25    # 강아지 외접 사각형 둘레에 사각형 크기의 이 비율만큼 주변을 더 보여 줌
LABEL_HEIGHT = 44     # 칸 아래 글자 영역 높이

# 먼저 눈여겨볼 마스크 표시 기준 (제외 기준 아님. 앞서 분포를 보고 검토 우선순위로 정한 값)
CHECK_PIECE_RATIO = 0.9    # 가장 큰 조각 비율이 이보다 낮으면 표시
CHECK_CUT_SIDES = 3        # 잘린 변이 이 개수 이상이면 표시

MASK_COLOR = (255, 0, 255)     # 마스크 칠하는 색 (BGR, 분홍)
CONTOUR_COLOR = (0, 255, 255)  # 마스크 외곽선 색 (노랑)
CHECK_BORDER = (0, 0, 255)     # 눈여겨볼 칸의 테두리 색 (빨강)


def load_sam_scores():
    """SAM 마스크 파일 이름 → SAM 품질 점수. 파일이 없으면 빈 사전."""
    if not SAM_CSV.is_file():
        return {}
    with open(SAM_CSV, encoding="utf-8-sig") as file:
        return {row["mask_file"]: row["sam_score"] for row in csv.DictReader(file)}


def needs_check(row):
    return (float(row["largest_piece_ratio"]) < CHECK_PIECE_RATIO
            or len(row["cut_sides"]) >= CHECK_CUT_SIDES)


def make_cell(row, source):
    """사진 위에 마스크를 겹치고, 강아지 주변만 잘라 정사각형 칸으로 만든다."""
    picture = read_image(source["picture_dir"] / (row["image_id"] + source["picture_ext"]), cv2.IMREAD_COLOR)
    mask = read_image(source["mask_dir"] / row["mask_file"], cv2.IMREAD_GRAYSCALE)
    if picture is None or mask is None:
        return None
    height, width = picture.shape[:2]
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0

    # 마스크 부분을 반투명 분홍으로 칠하고, 외곽선을 노랗게 그린다.
    overlay = picture.copy()
    overlay[mask] = (0.5 * picture[mask] + 0.5 * np.array(MASK_COLOR)).astype(np.uint8)
    x, y, w, h = (int(row[key]) for key in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # 칸으로 줄였을 때 선 굵기가 1~2픽셀이 되도록, 강아지 크기에 맞춰 굵기를 정한다.
    line = max(1, round(max(w, h) / CELL))
    cv2.drawContours(overlay, contours, -1, CONTOUR_COLOR, line)

    # 강아지 외접 사각형 + 주변 여유만 잘라낸다 (사진 밖으로는 나가지 않게).
    pad_x, pad_y = round(w * CROP_MARGIN), round(h * CROP_MARGIN)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    crop = overlay[y1:y2, x1:x2]

    # 긴 변을 칸 크기에 맞춰 줄이고, 남는 곳은 회색으로 채운다.
    scale = CELL / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                      interpolation=cv2.INTER_AREA)
    cell = np.full((CELL, CELL, 3), 128, dtype=np.uint8)
    top = (CELL - crop.shape[0]) // 2
    left = (CELL - crop.shape[1]) // 2
    cell[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
    return cell


def add_label(cell, number, row, sam_score, flagged):
    """칸 아래에 번호와 정보를 적는다. OpenCV는 한글을 못 그려서 영문·숫자만 쓴다."""
    labeled = np.full((CELL + LABEL_HEIGHT, CELL, 3), 255, dtype=np.uint8)
    labeled[:CELL] = cell
    line1 = f"#{number}  {row['source']}  {row['image_id'][:8]}"
    line2 = f"piece {float(row['largest_piece_ratio']):.2f}  cut {row['cut_sides'] or '-'}"
    if sam_score:
        line2 += f"  sam {float(sam_score):.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(labeled, line1, (4, CELL + 18), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(labeled, line2, (4, CELL + 38), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if flagged:
        cv2.rectangle(labeled, (0, 0), (CELL - 1, CELL + LABEL_HEIGHT - 1), CHECK_BORDER, 4)
    return labeled


def save_sheet(cells, sheet_number):
    """칸들을 COLUMNS_PER_SHEET개씩 한 줄로 붙여 한 장으로 저장한다. 빈 칸은 흰색."""
    per_sheet = COLUMNS_PER_SHEET * ROWS_PER_SHEET
    blank = np.full_like(cells[0], 255)
    cells = cells + [blank] * (per_sheet - len(cells))
    rows = [np.hstack(cells[i:i + COLUMNS_PER_SHEET]) for i in range(0, per_sheet, COLUMNS_PER_SHEET)]
    path = REVIEW_DIR / f"sheet_{sheet_number:02d}.jpg"
    ok, encoded = cv2.imencode(".jpg", np.vstack(rows))
    if not ok:
        raise RuntimeError(f"JPG 인코딩 실패: {path}")
    encoded.tofile(str(path))
    return path


def main():
    sources = {source["name"]: source for source in MASK_SOURCES}
    sam_scores = load_sam_scores()
    with open(STATS_CSV, encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if not row["error"]]
    print(f"검토 대상 {len(rows)}개 (silhouette_stats.csv에서 error가 빈 행)")

    REVIEW_DIR.mkdir(exist_ok=True)
    per_sheet = COLUMNS_PER_SHEET * ROWS_PER_SHEET
    index_rows, cells, sheet_number = [], [], 1
    for number, row in enumerate(rows, start=1):
        cell = make_cell(row, sources[row["source"]])
        if cell is None:
            print(f"  #{number} {row['mask_file']}: 사진 또는 마스크를 읽지 못함")
            continue
        flagged = needs_check(row)
        sam_score = sam_scores.get(row["mask_file"], "")
        cells.append(add_label(cell, number, row, sam_score, flagged))
        index_rows.append({
            "number": number, "sheet": sheet_number, "source": row["source"],
            "mask_file": row["mask_file"], "image_id": row["image_id"],
            "largest_piece_ratio": row["largest_piece_ratio"], "cut_sides": row["cut_sides"],
            "sam_score": sam_score, "check_first": 1 if flagged else "", "exclude": "",
        })
        if len(cells) == per_sheet:
            print(f"  {save_sheet(cells, sheet_number).name} 저장")
            cells, sheet_number = [], sheet_number + 1
    if cells:
        print(f"  {save_sheet(cells, sheet_number).name} 저장")

    if not index_rows:
        print("만든 칸이 없어서 review_index.csv를 만들지 않음")
    elif INDEX_CSV.is_file():
        print(f"{INDEX_CSV.name}이 이미 있어서 덮어쓰지 않음 (적어 둔 exclude 표시 보호). "
              f"새로 만들려면 지우고 다시 실행")
    else:
        with open(INDEX_CSV, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(index_rows[0].keys()))
            writer.writeheader()
            writer.writerows(index_rows)
        print(f"{INDEX_CSV} 저장")


if __name__ == "__main__":
    main()
