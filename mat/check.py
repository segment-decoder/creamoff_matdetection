"""원근 변환 검사 스크립트.

augmentation_flow_example.py와 같은 폴더에 두고 실행한다.
실행: python check_perspective.py
결과: 일치도·적용 비율 출력, perspective_samples.png 저장
"""

import collections

import cv2
import numpy as np

import augmentation_flow as ex   # 같은 폴더의 예시 파일을 불러옴


def make_test_image():
    """예시 파일 main()과 같은 합성 매트 이미지를 만든다."""
    corners = np.array([[80, 55], [220, 55], [255, 125], [45, 125]], dtype=float)
    frame = np.full((175, 320, 3), 180, dtype=np.uint8)            # 회색 바닥
    cv2.fillConvexPoly(frame, corners.astype(np.int32), (35, 35, 35))  # 어두운 매트
    return ex.cache_frame(frame, corners)


def main():
    image, corners, content_width, content_height = make_test_image()

    ious = []                       # 일치도 기록
    counts = collections.Counter()  # 결과별 개수
    samples = []                    # 저장할 샘플 이미지

    for i in range(2000):
        random_generator = np.random.default_rng([1, i])
        matrix = ex.sample_homography(content_width, content_height, random_generator)
        if matrix is None:
            counts["행렬 없음"] += 1
            continue

        new_image, new_corners = ex.perspective(
            image, corners, content_width, content_height, matrix,
        )

        # 일치도: 이미지 속 어두운 영역(실제 매트) vs 새 꼭짓점으로 그린 마스크
        real_mat = new_image[..., 0] < 60
        label_mat = ex.draw_mask(new_image.shape, new_corners, content_width, content_height) > 0.5
        overlap = np.logical_and(real_mat, label_mat).sum()
        union = np.logical_or(real_mat, label_mat).sum()
        ious.append(overlap / union)

        inside = (np.all(new_corners >= 2)
                  and np.all(new_corners <= [content_width - 2, content_height - 2]))
        counts["통과" if inside else "가장자리로 생략"] += 1

        # 처음 통과한 6장에 꼭짓점을 빨간 선으로 그려 저장
        if inside and len(samples) < 6:
            drawn = new_image.copy()
            outline = np.rint(new_corners - 0.5).astype(np.int32)
            cv2.polylines(drawn, [outline], True, (0, 0, 255), 2)
            samples.append(drawn)

    ious = np.array(ious)
    print(f"일치도(IoU) 평균 {ious.mean():.4f}, 최저 {ious.min():.4f}")
    print(dict(counts))

    # 6장을 3장씩 두 줄로 붙여 저장
    grid = np.vstack([np.hstack(samples[:3]), np.hstack(samples[3:6])])
    cv2.imwrite("perspective_samples.png", grid)
    print("perspective_samples.png 저장")


if __name__ == "__main__":
    main()