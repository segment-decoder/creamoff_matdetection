"""가림 증강 검사 스크립트. aug2.py, occlusion.py와 같은 폴더(mat)에 두고 실행한다.

실행: python check_occlusion.py
검사: ① 매트 꼭짓점·정답 마스크가 바뀌지 않는지 ② 패딩에 붙지 않는지
      ③ 적용 비율·마리 수·매트 가림 비율·남은 꼭짓점 분포
결과: 화면 출력, occlusion_samples.png 저장
"""

import collections

import cv2
import numpy as np

import aug2 as ex
import occlusion as occ


# 검사용 임시값. 근거 없음. 코드가 도는지 보려는 값이므로 학습에 쓰지 않는다.
# occlusion.py에 값을 이미 적었다면 그 값을 그대로 쓴다.
TEST_VALUES = {
    "OCCLUSION_COUNT": (1, 2),
    "OCCLUSION_SIZE": (0.3, 0.8),
    "OCCLUSION_MAX_UPSCALE": 2.0,
    "OCCLUSION_BLUR_SIGMA": (1.0, 3.0),
    "OCCLUSION_MAX_COVER": 0.5,
    "OCCLUSION_MIN_VISIBLE_CORNERS": 2,
}
TRIALS = 2000


def fill_test_values():
    for name, value in TEST_VALUES.items():
        if getattr(occ, name) is None:
            setattr(occ, name, value)
            print(f"  임시값 사용: {name} = {value}")


def make_test_image():
    """check2.py와 같은 합성 매트 이미지 (회색 바닥, 어두운 매트)."""
    corners = np.array([[80, 55], [220, 55], [255, 125], [45, 125]], dtype=float)
    frame = np.full((175, 320, 3), 180, dtype=np.uint8)
    cv2.fillConvexPoly(frame, corners.astype(np.int32), (35, 35, 35))
    return ex.cache_frame(frame, corners)


def run_checks(silhouettes):
    image, corners, content_width, content_height = make_test_image()
    mat = occ.mat_region(corners, content_width, content_height).astype(bool)
    corner_pixels = np.floor(corners).astype(int)

    counts = collections.Counter()
    covers, visibles, samples, problems = [], [], [], []
    base_seed = np.random.SeedSequence().entropy
    print(f"base_seed: {base_seed}")

    for i in range(TRIALS):
        random_generator = np.random.default_rng([base_seed, i])
        new_image, new_corners, edit = occ.try_occlusion(
            image, corners, content_width, content_height, random_generator, silhouettes,
        )
        counts[edit] += 1

        # ① 꼭짓점이 그대로인지
        if not np.array_equal(new_corners, corners):
            problems.append(f"{i}: 꼭짓점 바뀜")
        # ② 패딩(내용 영역 밖)이 그대로인지
        if (not np.array_equal(new_image[content_height:], image[content_height:])
                or not np.array_equal(new_image[:, content_width:], image[:, content_width:])):
            problems.append(f"{i}: 패딩에 붙음")
        if new_image.shape != image.shape or new_image.dtype != image.dtype:
            problems.append(f"{i}: 이미지 형식 바뀜")

        if new_image is image:
            continue
        # ③ 분포: 바뀐 픽셀로 직접 잰다 (occlusion.py 내부 계산과 별도로 확인)
        changed = np.any(new_image[:content_height, :content_width]
                         != image[:content_height, :content_width], axis=2)
        covers.append(changed[mat].mean())
        visibles.append(int((~changed[corner_pixels[:, 1], corner_pixels[:, 0]]).sum()))
        if len(samples) < 12:
            drawn = new_image.copy()
            outline = np.rint(corners - 0.5).astype(np.int32)
            cv2.polylines(drawn, [outline], True, (0, 0, 255), 1)
            samples.append(drawn)

    print(f"\n결과별 횟수 (총 {TRIALS}회)")
    for edit, number in sorted(counts.items()):
        print(f"  {edit}: {number}")
    print(f"\n문제 {len(problems)}건" + (": " + ", ".join(problems[:10]) if problems else ""))

    if covers:
        covers = np.array(covers)
        print(f"\n매트 가림 비율 (바뀐 픽셀 기준, 흐린 가장자리 포함이라 실제보다 약간 큼)")
        print(f"  최소 {covers.min():.3f} / 중앙 {np.median(covers):.3f} / 최대 {covers.max():.3f}")
        print(f"  설정 상한 OCCLUSION_MAX_COVER = {occ.OCCLUSION_MAX_COVER}")
        print("남은 꼭짓점 수 (바뀌지 않은 꼭짓점 픽셀 기준): "
              f"{dict(sorted(collections.Counter(visibles).items()))}")

    # ① 보충: aug2의 전체 흐름(prepare_batch)에서 정답 마스크가 그대로인지
    original_mask = ex.draw_mask(image.shape, corners, content_width, content_height)
    cached = [(image, corners, content_width, content_height, original_mask)]
    mask_changed = 0
    for step in range(200):
        _, masks, edits = ex.prepare_batch(cached, [0], 0, 0, step, silhouettes)
        only_occlusion = edits[0].startswith("회전 생략") and "원근 변환 생략" in edits[0]
        if only_occlusion and not np.array_equal(masks[0], original_mask):
            mask_changed += 1
    print(f"\n전체 흐름 200회: 회전·원근 없이 가림만 된 경우 정답 마스크가 바뀐 횟수 {mask_changed}")

    if samples:
        while len(samples) < 12:
            samples.append(np.full_like(samples[0], 255))
        grid = np.vstack([np.hstack(samples[r * 4:(r + 1) * 4]) for r in range(3)])
        cv2.imwrite("occlusion_samples.png", grid)
        print("occlusion_samples.png 저장 (빨간 선 = 매트 라벨)")
    return problems


def main():
    print("설정값 확인")
    fill_test_values()
    silhouettes = occ.load_silhouettes()
    run_checks(silhouettes)


if __name__ == "__main__":
    main()
