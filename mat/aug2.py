"""CPU 증강이 학습 스텝에 들어가는 위치를 보여주는 실행 예제.

실행: python tools/train/augmentation_flow_example.py
필요 패키지: numpy, opencv-python
합성 프레임으로 G5의 회전 단계를 재현한다. 실제 G5는 회전 전에 바닥 교체를 시도한다.
원근 변환은 가상 카메라 회전(H = K·R·K⁻¹)으로 구현했다.
"""

from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np

from occlusion import try_occlusion


PAD = 114

# 원근 변환 방식: "camera_tilt"(가상 카메라 회전) 또는 "corner_shift"(꼭짓점 이동)
PERSPECTIVE_METHOD = "camera_tilt"
PERSPECTIVE_METHODS = ("camera_tilt", "corner_shift")  # 허용하는 방식 이름

# 꼭짓점 이동 방식 범위. 네 모서리를 각각 가로·세로 크기의 최대 이 비율만큼 무작위 이동.
PERSPECTIVE_CORNER_SHIFT = 0.1

# 원근 변환 범위. 실제 촬영 각도를 확인한 뒤 조정한다.
PERSPECTIVE_MAX_PITCH = 20.0   # 앞뒤 기울기 (도)
PERSPECTIVE_MAX_YAW = 15.0     # 좌우 기울기 (도)
PERSPECTIVE_FOV = (50.0, 80.0) # 카메라 가로 시야각 범위 (도). 실제 값을 모르므로 무작위
PERSPECTIVE_TRIES = 10         # 비정상 행렬일 때 다시 뽑는 횟수
# 화면 안 회전(roll)은 앞 단계 try_rotation이 담당하므로 여기서는 넣지 않는다.


def cache_frame(frame, corners):
    """학습 시작 시 한 번 실행. 실제 코드의 train.py Cache / read_frame에 해당."""
    height, width = frame.shape[:2]
    scale = 512 / max(width, height)
    content_width = round(width * scale)
    content_height = round(height * scale)
    padded_width = ((content_width + 31) // 32) * 32
    padded_height = ((content_height + 31) // 32) * 32
    image = np.full((padded_height, padded_width, 3), PAD, dtype=np.uint8)
    image[:content_height, :content_width] = cv2.resize(
        frame, (content_width, content_height), interpolation=cv2.INTER_AREA,
    )
    return image, corners * scale, content_width, content_height


def draw_mask(shape, corners, content_width, content_height):
    """실제 코드의 train.py mask_of처럼 4배 크기로 그린 뒤 축소한다."""
    height, width = shape[:2]
    mask = np.zeros((height * 4, width * 4), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(corners * 4).astype(np.int32)], 255)
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
    mask[content_height:, :] = 0
    mask[:, content_width:] = 0
    return mask.astype(np.float32) / 255


def try_rotation(image, corners, content_width, content_height, random_generator):
    """실제 코드의 aug.py turn → rotate에 해당."""
    if random_generator.random() >= 0.5:
        return image, corners, "회전 생략"

    degrees = random_generator.uniform(-5, 5)
    center = ((content_width - 1) / 2, (content_height - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
    # OpenCV의 픽셀 중심 좌표로 바꿔 변환한 뒤 라벨의 픽셀 모서리 좌표로 되돌린다.
    rotated_corners = (corners - 0.5) @ matrix[:, :2].T + matrix[:, 2] + 0.5
    maximum_corner = [content_width - 2, content_height - 2]
    if np.any(rotated_corners < 2) or np.any(rotated_corners > maximum_corner):
        return image, corners, "회전 생략 (가장자리)"

    rotated_image = image.copy()
    rotated_image[:content_height, :content_width] = cv2.warpAffine(
        image[:content_height, :content_width], matrix, (content_width, content_height),
        flags=cv2.INTER_LINEAR, borderValue=(PAD, PAD, PAD),
    )
    return rotated_image, rotated_corners, f"회전 {degrees:+.2f}°"


def sample_corner_shift_homography(content_width, content_height, random_generator):
    """꼭짓점 이동 방식. 사진 영역 네 모서리를 각각 무작위로 옮기고, 그에 맞는 행렬을 구한다."""
    # 사진 영역 네 모서리 (OpenCV 좌표계: 좌상, 우상, 우하, 좌하)
    source = np.array(
        [[-0.5, -0.5], [content_width - 0.5, -0.5],
         [content_width - 0.5, content_height - 0.5], [-0.5, content_height - 0.5]],
        dtype=np.float32,
    )
    max_shift = np.array([content_width, content_height]) * PERSPECTIVE_CORNER_SHIFT

    for _ in range(PERSPECTIVE_TRIES):
        # 모서리마다 x, y를 각각 -max_shift ~ +max_shift 사이로 이동
        shift = random_generator.uniform(-1, 1, size=(4, 2)) * max_shift
        destination = (source + shift).astype(np.float32)
        # 이동 후 사각형이 꼬이면 다시 뽑는다.
        if not cv2.isContourConvex(destination.reshape(-1, 1, 2)):
            continue
        # 옮기기 전 네 점 → 옮긴 후 네 점으로 가는 3×3 행렬
        return cv2.getPerspectiveTransform(source, destination).astype(np.float64)

    return None


def sample_homography(content_width, content_height, random_generator):
    """원본에서 목적지로 가는 3×3 행렬을 반환한다. 생략할 때는 None.

    행렬은 OpenCV 픽셀 중심 좌표계 기준이다 (try_rotation과 같은 기준).
    """
    if PERSPECTIVE_METHOD not in PERSPECTIVE_METHODS:
        raise ValueError(
            f"알 수 없는 원근 변환 방식: {PERSPECTIVE_METHOD!r} "
            f"(가능한 값: {', '.join(PERSPECTIVE_METHODS)})"
        )
    if PERSPECTIVE_METHOD == "corner_shift":
        return sample_corner_shift_homography(content_width, content_height, random_generator)

    # 이하 가상 카메라 회전 방식
    center_x = (content_width - 1) / 2
    center_y = (content_height - 1) / 2
    # 내용 영역 네 모서리 (OpenCV 좌표계)
    frame_corners = np.array(
        [[-0.5, -0.5], [content_width - 0.5, -0.5],
         [content_width - 0.5, content_height - 0.5], [-0.5, content_height - 0.5]],
        dtype=np.float64,
    )

    for _ in range(PERSPECTIVE_TRIES):
        # 1. 시야각과 기울기 각도를 무작위로 고른다.
        fov = math.radians(random_generator.uniform(*PERSPECTIVE_FOV))
        pitch = math.radians(random_generator.uniform(-PERSPECTIVE_MAX_PITCH, PERSPECTIVE_MAX_PITCH))
        yaw = math.radians(random_generator.uniform(-PERSPECTIVE_MAX_YAW, PERSPECTIVE_MAX_YAW))

        # 2. 카메라 내부 행렬 K: 초점거리 f는 시야각으로 계산, 광학 중심은 영역 중심.
        focal = content_width / (2 * math.tan(fov / 2))
        camera = np.array([[focal, 0, center_x],
                           [0, focal, center_y],
                           [0, 0, 1]], dtype=np.float64)

        # 3. 카메라 회전 행렬 R (pitch: x축, yaw: y축).
        rotate_x = np.array([[1, 0, 0],
                             [0, math.cos(pitch), -math.sin(pitch)],
                             [0, math.sin(pitch), math.cos(pitch)]])
        rotate_y = np.array([[math.cos(yaw), 0, math.sin(yaw)],
                             [0, 1, 0],
                             [-math.sin(yaw), 0, math.cos(yaw)]])
        homography = camera @ rotate_y @ rotate_x @ np.linalg.inv(camera)

        # 4. 영역 중심이 변환 후에도 중심에 오도록 평행이동을 더한다.
        moved = homography @ np.array([center_x, center_y, 1.0])
        shift = np.array([[1, 0, center_x - moved[0] / moved[2]],
                          [0, 1, center_y - moved[1] / moved[2]],
                          [0, 0, 1]])
        homography = shift @ homography

        # 5. 비정상 행렬 제외: 모서리가 카메라 뒤로 가거나 사각형이 뒤집히면 다시 뽑는다.
        mapped = np.hstack([frame_corners, np.ones((4, 1))]) @ homography.T
        if np.any(mapped[:, 2] <= 0):
            continue
        quad = (mapped[:, :2] / mapped[:, 2:]).astype(np.float32)
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        return homography

    return None


def perspective(
    image, corners, content_width, content_height, homography_matrix, padding_value=PAD,
):
    """변환된 이미지와 같은 행렬로 옮긴 매트 꼭짓점을 반환한다."""
    # 이미지: 내용 영역만 변환하고, 바깥 패딩은 원본 그대로 둔다.
    transformed_image = image.copy()
    transformed_image[:content_height, :content_width] = cv2.warpPerspective(
        image[:content_height, :content_width], homography_matrix,
        (content_width, content_height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(padding_value, padding_value, padding_value),
    )

    # 꼭짓점: 라벨 좌표(픽셀 모서리) → OpenCV 좌표(픽셀 중심) → 변환 → 라벨 좌표.
    points = (corners - 0.5).reshape(-1, 1, 2).astype(np.float64)
    points = cv2.perspectiveTransform(points, homography_matrix)
    transformed_corners = points.reshape(-1, 2) + 0.5
    return transformed_image, transformed_corners


def try_perspective(image, corners, content_width, content_height, random_generator):
    """원근 변환을 시도하고, 적용 조건을 통과한 결과를 반환한다."""
    if random_generator.random() >= 0.5:
        return image, corners, "원근 변환 생략"

    homography_matrix = sample_homography(content_width, content_height, random_generator)
    if homography_matrix is None:
        return image, corners, "원근 변환 행렬 없음"

    transformed_image, transformed_corners = perspective(
        image, corners, content_width, content_height, homography_matrix,
    )
    maximum_corner = [content_width - 2, content_height - 2]
    if not (
        np.all(transformed_corners >= 2) and np.all(transformed_corners <= maximum_corner)
    ):
        return image, corners, "원근 변환 생략 (가장자리)"
    return transformed_image, transformed_corners, "원근 변환"


def augment(image, corners, content_width, content_height, random_generator, silhouettes=None):
    """실제 코드의 aug.py maybe에 해당. 회전 → 원근 변환 → 가림 순서로 시도한다.

    silhouettes가 None이면 가림 단계를 건너뛴다 (occlusion.load_silhouettes로 만든 목록).
    """
    image, corners, rotation_edit = try_rotation(
        image, corners, content_width, content_height, random_generator,
    )
    image, corners, perspective_edit = try_perspective(
        image, corners, content_width, content_height, random_generator,
    )
    if silhouettes is None:
        return image, corners, f"{rotation_edit} · {perspective_edit}"
    # 가림은 마지막: 앞 단계에서 옮겨진 매트 위치를 기준으로 붙인다. 꼭짓점은 바꾸지 않는다.
    image, corners, occlusion_edit = try_occlusion(
        image, corners, content_width, content_height, random_generator, silhouettes,
    )
    return image, corners, f"{rotation_edit} · {perspective_edit} · {occlusion_edit}"


def prepare_batch(cached_frames, frame_ids, seed, epoch, step, silhouettes=None):
    """CPU에서 다음 배치 준비. 실제 코드의 train.py batch에 해당."""
    images, masks, edits = [], [], []
    for position, frame_id in enumerate(frame_ids):
        image, corners, content_width, content_height, original_mask = cached_frames[frame_id]
        random_generator = np.random.default_rng([seed, epoch, step, position])
        augmented, final_corners, edit = augment(
            image, corners, content_width, content_height, random_generator, silhouettes,
        )
        mask = original_mask
        if not np.array_equal(final_corners, corners):
            mask = draw_mask(augmented.shape, final_corners, content_width, content_height)
        images.append(augmented)
        masks.append(mask)
        edits.append(edit)
    return np.stack(images), np.stack(masks), edits


def model_step(step, images, masks, edits):
    """예제에서 모델 호출 위치를 출력한다. 실제 학습은 여기서 GPU로 옮겨 실행한다."""
    print(f"step {step} | 모델 입력 {images.shape} | 정답 마스크 {masks.shape} | {', '.join(edits)}")


def main():
    # 실제 코드는 디스크에서 프레임을 읽는다. 여기서는 공유하기 쉽게 합성한다.
    corners = np.array([[80, 55], [220, 55], [255, 125], [45, 125]], dtype=float)
    cached_frames = []
    for floor in (160, 180, 200):
        frame = np.full((175, 320, 3), floor, dtype=np.uint8)
        cv2.fillConvexPoly(frame, corners.astype(np.int32), (35, 35, 35))
        image, scaled_corners, content_width, content_height = cache_frame(frame, corners)
        mask = draw_mask(image.shape, scaled_corners, content_width, content_height)
        cached_frames.append((image, scaled_corners, content_width, content_height, mask))

    batches = [(0, 1), (1, 2), (2, 0)]
    seed, epoch = 0, 1
    # 현재 배치를 모델에 넘기기 전에 다음 배치의 CPU 준비 작업을 예약한다.
    with ThreadPoolExecutor(max_workers=1) as prefetch:
        pending = prefetch.submit(prepare_batch, cached_frames, batches[0], seed, epoch, 0)
        for step, _ in enumerate(batches):
            images, masks, edits = pending.result()
            if step + 1 < len(batches):
                pending = prefetch.submit(prepare_batch, cached_frames, batches[step + 1], seed, epoch, step + 1)
            model_step(step, images, masks, edits)


if __name__ == "__main__":
    main()