"""CPU 증강이 학습 스텝에 들어가는 위치를 보여주는 실행 예제.

실행: python tools/train/augmentation_flow_example.py
필요 패키지: numpy, opencv-python
합성 프레임으로 G5의 회전 단계를 재현한다. 실제 G5는 회전 전에 바닥 교체를 시도한다.
원근 변환은 연결 구조를 보여주는 스켈레톤이다.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


PAD = 114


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


def sample_homography(content_width, content_height, random_generator):
    """원본에서 목적지로 가는 3×3 행렬을 반환한다. 생략할 때는 None."""
    # TODO: 내용 영역의 크기와 난수 생성기로 원근 변환 행렬을 만든다.
    return None


def perspective(
    image, corners, content_width, content_height, homography_matrix, padding_value=PAD,
):
    """변환된 이미지와 같은 행렬로 옮긴 매트 꼭짓점을 반환한다."""
    # TODO: image[:content_height, :content_width]에 행렬을 적용하고 기존 패딩을 보존한다.
    # TODO: 꼭짓점도 같은 행렬로 옮긴다. OpenCV 좌표계와 라벨 좌표계의 0.5px 차이를 반영한다.
    # padding_value는 변환으로 새로 생긴 빈 픽셀을 채우는 값이다.
    raise NotImplementedError("원근 변환 구현 자리")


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


def augment(image, corners, content_width, content_height, random_generator):
    """실제 코드의 aug.py maybe에 해당. 회전 다음에 원근 변환을 시도한다."""
    image, corners, rotation_edit = try_rotation(
        image, corners, content_width, content_height, random_generator,
    )
    image, corners, perspective_edit = try_perspective(
        image, corners, content_width, content_height, random_generator,
    )
    return image, corners, f"{rotation_edit} · {perspective_edit}"


def prepare_batch(cached_frames, frame_ids, seed, epoch, step):
    """CPU에서 다음 배치 준비. 실제 코드의 train.py batch에 해당."""
    images, masks, edits = [], [], []
    for position, frame_id in enumerate(frame_ids):
        image, corners, content_width, content_height, original_mask = cached_frames[frame_id]
        random_generator = np.random.default_rng([seed, epoch, step, position])
        augmented, final_corners, edit = augment(
            image, corners, content_width, content_height, random_generator,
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
