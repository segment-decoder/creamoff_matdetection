"""강아지 실루엣 가림 증강.

aug2.py의 augment가 원근 변환 다음에 try_occlusion을 부른다.
매트 꼭짓점 라벨은 바꾸지 않는다 (라벨이 amodal이라 가려져도 정답은 그대로).

준비: load_silhouettes()를 학습 시작 때 한 번 불러 메모리에 올린다.
입력: images/silhouette_stats.csv, images/review/review_index.csv, 사진·마스크 파일
"""

import csv
import math

import cv2
import numpy as np

from silhouette_stats import MASK_SOURCES, OUTPUT_CSV as STATS_CSV, read_image
from review_sheet import INDEX_CSV


# ── 설정값 ─────────────────────────────────────────────────────────────
# 근거가 있는 값
OCCLUSION_PROB = 0.5        # 프레임마다 적용 확률. 근거: Sárándi et al. 2018
OCCLUSION_BLUR_PROB = 0.5   # 경계 흐리기 확률. 근거: OC&P(무작위 흐리기 > 고정 흐리기). 50% 자체는 근거 없음

# 근거 없는 값 (동작에 필요한 기본값)
OCCLUSION_FLIP_PROB = 0.5   # 좌우 반전 확률. 방향 쏠림을 없애려는 값 (근거 없는 추론)
OCCLUSION_TRIES = 10        # 조건 불통과 시 다시 뽑는 횟수. aug2.py PERSPECTIVE_TRIES와 같게 둠

# 미정 값: 실제 녹화 영상에서 재고 정한다. None이면 실행이 멈춘다.
OCCLUSION_COUNT = None      # (최소, 최대) 한 프레임에 붙이는 강아지 수. 예: (1, 2)
OCCLUSION_SIZE = None       # (최소, 최대) 실루엣 긴 변 ÷ 프레임 긴 변. 예: (0.3, 0.8)
OCCLUSION_MAX_UPSCALE = None  # 확대 배율 상한. 후보 2.0 (Copy-Paste LSJ 상한, 이미지 전체 배율이라 옮긴 건 추론)
OCCLUSION_BLUR_SIGMA = None   # (최소, 최대) 흐리기 표준편차, 픽셀. 예: (1.0, 3.0)
OCCLUSION_MAX_COVER = None    # 매트 넓이 중 가려도 되는 최대 비율 (0~1)
OCCLUSION_MIN_VISIBLE_CORNERS = None  # 가려지지 않고 남아야 하는 매트 꼭짓점 수 (0~4)

UNDECIDED = (
    "OCCLUSION_COUNT", "OCCLUSION_SIZE", "OCCLUSION_MAX_UPSCALE",
    "OCCLUSION_BLUR_SIGMA", "OCCLUSION_MAX_COVER", "OCCLUSION_MIN_VISIBLE_CORNERS",
)

# cache_frame이 긴 변을 512로 맞추므로 실루엣도 그보다 크게 보관할 필요가 없다.
FRAME_LONG_SIDE = 512


def check_settings():
    """미정 값이 하나라도 None이면 이름을 모두 적어 멈춘다."""
    missing = [name for name in UNDECIDED if globals()[name] is None]
    if missing:
        raise ValueError("occlusion.py 미정 값이 비어 있음: " + ", ".join(missing))


# ── 실루엣 불러오기 ─────────────────────────────────────────────────────
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_silhouettes(stats_csv=STATS_CSV, index_csv=INDEX_CSV, sources=MASK_SOURCES):
    """검토를 통과한 마스크로 실루엣 목록을 만든다.

    쓰는 것: silhouette_stats.csv에서 error가 비고, review_index.csv에서 exclude가 1이 아닌 것.
    실루엣마다 사진 조각(color), 0/1 마스크(mask), 조각 안 강아지 상자(bbox), 잘린 면(cut)을 담는다.
    """
    check_settings()
    reviewed = {(row["source"], row["mask_file"]): row for row in read_csv(index_csv)}
    source_of = {source["name"]: source for source in sources}

    # 흐리기가 바깥으로 번질 자리(3σ)를 사진에서 함께 잘라 둔다.
    # 가장 작게 붙일 때 배율이 가장 작으므로 그때 필요한 여백이 가장 크다.
    smallest_target = OCCLUSION_SIZE[0] * FRAME_LONG_SIDE
    blur_reach = 3 * OCCLUSION_BLUR_SIGMA[1]

    silhouettes, skipped = [], {}
    for row in read_csv(stats_csv):
        if row["error"]:
            continue
        review = reviewed.get((row["source"], row["mask_file"]))
        if review is None:
            skipped["검토 안 됨"] = skipped.get("검토 안 됨", 0) + 1
            continue
        if review.get("exclude", "").strip() == "1":
            continue
        cut = review.get("cut_override", "").strip().upper() or row["cut_sides"]
        if set("TB") <= set(cut) and set("LR") <= set(cut):
            skipped["네 면 잘림"] = skipped.get("네 면 잘림", 0) + 1
            continue

        source = source_of[row["source"]]
        picture = read_image(source["picture_dir"] / (row["image_id"] + source["picture_ext"]),
                             cv2.IMREAD_COLOR)
        mask = read_image(source["mask_dir"] / row["mask_file"], cv2.IMREAD_GRAYSCALE)
        if picture is None or mask is None:
            skipped["파일 없음"] = skipped.get("파일 없음", 0) + 1
            continue
        height, width = picture.shape[:2]
        mask = (cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))

        # 여백을 붙여 자른다. 사진 밖으로는 못 나가므로 잘린 면 쪽 여백은 자연히 0이 된다.
        margin = math.ceil(blur_reach * max(w, h) / smallest_target)
        left, top = max(x - margin, 0), max(y - margin, 0)
        right, bottom = min(x + w + margin, width), min(y + h + margin, height)
        color = picture[top:bottom, left:right]
        mask = mask[top:bottom, left:right].astype(np.float32)
        box = [x - left, y - top, w, h]

        # 강아지 긴 변이 512보다 크면 512로 줄여 메모리를 아낀다 (붙일 때 이보다 크게 쓰지 않음).
        shrink = FRAME_LONG_SIDE / max(w, h)
        if shrink < 1:
            size = (max(1, round(color.shape[1] * shrink)), max(1, round(color.shape[0] * shrink)))
            color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
            box = [value * shrink for value in box]

        silhouettes.append({"name": row["mask_file"], "color": color, "mask": mask,
                            "bbox": tuple(float(v) for v in box), "cut": cut})

    print(f"실루엣 {len(silhouettes)}개 불러옴" + (f" / 건너뜀 {skipped}" if skipped else ""))
    if not silhouettes:
        raise ValueError("쓸 수 있는 실루엣이 없음")
    return silhouettes


# ── 붙이기 ─────────────────────────────────────────────────────────────
def mat_region(corners, content_width, content_height):
    """매트 영역 0/1 배열 (내용 영역 크기)."""
    region = np.zeros((content_height, content_width), dtype=np.uint8)
    points = np.rint((corners - 0.5) * 16).astype(np.int32)   # 1/16 픽셀 정밀도
    cv2.fillPoly(region, [points], 1, shift=4)
    return region


def point_on_mat_edge(corners, random_generator):
    """매트 둘레 위의 무작위 점 하나 (둘레 길이에 비례해 고름)."""
    points = corners - 0.5
    ends = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(ends - points, axis=1)
    edge = random_generator.choice(4, p=lengths / lengths.sum())
    t = random_generator.random()
    return points[edge] + t * (ends[edge] - points[edge])


def place(silhouette, corners, content_width, content_height, random_generator):
    """실루엣 하나의 크기·위치를 정해 (사진 조각, 알파, 왼쪽 위 좌표)를 반환. 배율 초과면 None."""
    color, mask, cut = silhouette["color"], silhouette["mask"], silhouette["cut"]
    box_x, box_y, box_w, box_h = silhouette["bbox"]

    if random_generator.random() < OCCLUSION_FLIP_PROB:   # 좌우 반전: 왼쪽·오른쪽 잘림도 바뀜
        color, mask = color[:, ::-1], mask[:, ::-1]
        box_x = color.shape[1] - box_x - box_w
        cut = cut.translate(str.maketrans("LR", "RL"))

    # 크기: 마주 보는 두 면이 잘렸으면 그 방향으로 프레임을 꽉 채우는 크기로 고정.
    if "T" in cut and "B" in cut:
        scale = content_height / box_h
    elif "L" in cut and "R" in cut:
        scale = content_width / box_w
    else:
        target = random_generator.uniform(*OCCLUSION_SIZE) * max(content_width, content_height)
        scale = target / max(box_w, box_h)
    if scale > OCCLUSION_MAX_UPSCALE:
        return None

    size = (max(1, round(color.shape[1] * scale)), max(1, round(color.shape[0] * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    color = cv2.resize(color, size, interpolation=method)
    alpha = (cv2.resize(mask, size, interpolation=method) >= 0.5).astype(np.float32)
    if random_generator.random() < OCCLUSION_BLUR_PROB:   # 경계 흐리기는 합성 전에 알파에만
        sigma = random_generator.uniform(*OCCLUSION_BLUR_SIGMA)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)

    # 위치: 잘린 면은 프레임 가장자리에 붙이고, 나머지 방향은 강아지 중심을 매트 둘레 위 점에 둔다.
    anchor_x, anchor_y = point_on_mat_edge(corners, random_generator)
    width, height = size
    if "L" in cut:
        left = 0
    elif "R" in cut:
        left = content_width - width
    else:
        left = round(anchor_x - (box_x + box_w / 2) * scale)
    if "T" in cut:
        top = 0
    elif "B" in cut:
        top = content_height - height
    else:
        top = round(anchor_y - (box_y + box_h / 2) * scale)
    return color, alpha, left, top


def clip_to_content(left, top, width, height, content_width, content_height):
    """붙일 조각이 내용 영역과 겹치는 부분 (프레임 좌표, 조각 좌표). 패딩에는 안 붙인다."""
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + width, content_width), min(top + height, content_height)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))


def try_occlusion(image, corners, content_width, content_height, random_generator, silhouettes):
    """강아지 실루엣을 붙인 이미지와 바뀌지 않은 꼭짓점을 반환한다."""
    check_settings()
    if random_generator.random() >= OCCLUSION_PROB:
        return image, corners, "가림 생략"

    mat = mat_region(corners, content_width, content_height)
    mat_area = max(int(mat.sum()), 1)
    corner_pixels = np.clip(np.floor(corners).astype(int), 0,
                            [content_width - 1, content_height - 1])

    result = image.copy()
    region = result[:content_height, :content_width].astype(np.float32)
    covered = np.zeros((content_height, content_width), dtype=np.float32)   # 지금까지 가린 정도
    count = random_generator.integers(OCCLUSION_COUNT[0], OCCLUSION_COUNT[1] + 1)
    pasted = 0

    for _ in range(count):
        for _ in range(OCCLUSION_TRIES):
            silhouette = silhouettes[random_generator.integers(len(silhouettes))]
            placed = place(silhouette, corners, content_width, content_height, random_generator)
            if placed is None:                                   # 확대 배율 초과
                continue
            color, alpha, left, top = placed
            overlap = clip_to_content(left, top, alpha.shape[1], alpha.shape[0],
                                      content_width, content_height)
            if overlap is None:                                  # 화면 밖
                continue
            frame_part, piece_part = overlap

            # 과도한 가림 검사: 붙였다고 가정하고 가림 비율과 남은 꼭짓점 수를 센다.
            trial = covered.copy()
            trial[frame_part] = 1 - (1 - trial[frame_part]) * (1 - alpha[piece_part])
            cover = float((trial * mat).sum()) / mat_area
            visible = int((trial[corner_pixels[:, 1], corner_pixels[:, 0]] < 0.5).sum())
            if cover > OCCLUSION_MAX_COVER or visible < OCCLUSION_MIN_VISIBLE_CORNERS:
                continue

            # 합성: 결과 = 실루엣 × 알파 + 배경 × (1 − 알파)
            a = alpha[piece_part][..., None]
            region[frame_part] = color[piece_part] * a + region[frame_part] * (1 - a)
            covered = trial
            pasted += 1
            break

    if pasted == 0:
        return image, corners, "가림 생략 (조건 불통과)"
    result[:content_height, :content_width] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    return result, corners, f"가림 {pasted}마리"
