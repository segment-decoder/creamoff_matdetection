"""원근 변환 검사 스크립트.

augmentation_flow_example.py와 같은 폴더에 두고 실행한다.
실행: python check_perspective.py               (예시 파일에 설정된 방식)
      python check_perspective.py corner_shift  (꼭짓점 이동 방식)
      python check_perspective.py camera_tilt   (가상 카메라 회전 방식)
결과: 일치도·적용 비율 출력, perspective_samples_<방식>.png 저장
"""

import collections
import sys

import cv2
import numpy as np

import aug2 as ex   # 같은 폴더의 예시 파일을 불러옴


def make_test_image():
    """예시 파일 main()과 같은 합성 매트 이미지를 만든다."""
    corners = np.array([[80, 55], [220, 55], [255, 125], [45, 125]], dtype=float)
    frame = np.full((175, 320, 3), 180, dtype=np.uint8)            # 회색 바닥
    cv2.fillConvexPoly(frame, corners.astype(np.int32), (35, 35, 35))  # 어두운 매트
    return ex.cache_frame(frame, corners)


def main():
    # 실행할 때 방식 이름을 붙였으면 그 방식으로 바꿔서 검사
    if len(sys.argv) > 1:
        if sys.argv[1] not in ex.PERSPECTIVE_METHODS:
            print(f"알 수 없는 방식: {sys.argv[1]}")
            print(f"가능한 값: {', '.join(ex.PERSPECTIVE_METHODS)}")
            sys.exit(1)
        ex.PERSPECTIVE_METHOD = sys.argv[1]
    print(f"방식: {ex.PERSPECTIVE_METHOD}")

    image, corners, content_width, content_height = make_test_image()

    ious = []                       # 일치도 기록
    counts = collections.Counter()  # 결과별 개수
    samples = []                    # 저장할 샘플 이미지

    base_seed = np.random.SeedSequence().entropy # 랜덤 시드 설정
    print(f"base_seed: {base_seed:.0f}")		 # 화면 합성에 쓰인 랜덤 시드 출력
    

    for i in range(2000):
        random_generator = np.random.default_rng([base_seed, i])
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
    file_name = f"perspective_samples_{ex.PERSPECTIVE_METHOD}.png"
    cv2.imwrite(file_name, grid)
    print(f"{file_name} 저장")


if __name__ == "__main__":
    main()