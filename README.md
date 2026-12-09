# matdetection

매트 꼭짓점 검출 학습에 쓸 **데이터 증강 코드**와, 가림 증강에 쓸 **강아지 실루엣 데이터**를 모은 저장소입니다.

- 증강 순서: 회전 → 원근 변환 → 강아지 실루엣 가림
- 실루엣: Open Images 강아지 사진에서 마스크를 모았습니다. 마스크는 Open Images 제공 마스크에 SAM으로 만든 마스크를 더했습니다.

## 바로 실행해 보기

Python 3.13, Windows PowerShell 기준입니다. 사진과 마스크는 저장소에 들어 있어서 따로 받을 필요가 없습니다.

```powershell
cd mat
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python aug2.py               # 증강 흐름 예제 (합성 매트 이미지로 3스텝 실행)
python check2.py             # 원근 변환 검사 → perspective_samples_<방식>.png
python check_occlusion.py    # 가림 증강 검사 → occlusion_samples.png
```

결과 이미지는 `mat` 폴더에 저장됩니다.

## 폴더 구조

```
mat/                     증강 코드 (numpy, opencv만 필요)
sam/                     SAM으로 실루엣 마스크를 만드는 코드 (torch 필요)
images/
  pictures/              Open Images 강아지 사진 246장 (선별 후 남긴 사진)
  dog_masks/             Open Images 제공 마스크 260개
  sam_masks/             SAM으로 만든 마스크 105개
  attribution.csv        사진별 저작자·라이선스 (CC BY 2.0)
  dog_masks.csv          Open Images 마스크 목록과 박스 좌표
  sam_masks.csv          SAM 마스크 목록, 박스 좌표, SAM 점수
  silhouette_stats.csv   마스크별 검사 결과 (silhouette_stats.py가 만듦)
  review/review_index.csv  검토 번호 ↔ 마스크 파일, exclude 열 = 제외 표시
  image_urls*.txt, download_dogs*.ps1   처음에 사진을 받을 때 쓴 목록과 스크립트
```

## mat: 증강 코드

| 파일 | 하는 일 |
|---|---|
| `augmentation_flow_example.py` | 증강이 학습 스텝의 어디에 들어가는지 보여 주는 뼈대. 원근 변환은 비어 있음 |
| `augmentation_flow.py` | 위 뼈대에 원근 변환(가상 카메라 회전)을 넣은 버전 |
| `aug2.py` | 원근 변환 방식 두 가지(`camera_tilt`, `corner_shift`) 중 선택 + 가림 증강 연결 |
| `occlusion.py` | 강아지 실루엣을 프레임에 붙이는 가림 증강. 매트 라벨은 바꾸지 않음 (amodal) |
| `check.py` | `augmentation_flow.py`의 원근 변환 검사 (라벨 일치도 IoU) |
| `check2.py` | `aug2.py`의 원근 변환 검사. `python check2.py corner_shift`처럼 방식 지정 가능 |
| `check_occlusion.py` | 가림 증강 검사: 라벨 불변, 패딩 침범, 적용 비율, 가림 비율 분포 |
| `silhouette_stats.py` | 모든 마스크를 검사해 `images/silhouette_stats.csv`로 정리 |
| `review_sheet.py` | 사진 위에 마스크를 겹친 검토 이미지를 `images/review/sheet_*.jpg`로 만듦 |

### 아직 정하지 않은 값

`occlusion.py` 위쪽의 `OCCLUSION_COUNT`, `OCCLUSION_SIZE` 등 6개 값은 실제 녹화 영상을 보고 정할 예정이라 지금은 `None`입니다. `None`이 남아 있으면 학습 코드에서 가림 증강을 부를 때 실행이 멈춥니다.

`check_occlusion.py`는 동작 확인용 임시값을 채워서 돌립니다. 이 임시값은 근거가 없어서 학습에는 쓰지 않습니다.

## sam: 실루엣 마스크 만들기 (선택)

마스크는 이미 `images/sam_masks/`에 들어 있습니다. 마스크를 다시 만들 때만 필요한 단계입니다.

1. 아래 두 파일을 받습니다. 용량이 커서 저장소에는 넣지 않았습니다.
   - SAM 모델 [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) (2.4 GB) → `sam/`에 저장
   - Open Images 박스 [validation-annotations-bbox.csv](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) (25 MB) → `images/`에 저장
2. 가상환경을 만들고 실행합니다.

   ```powershell
   cd sam
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python sam_masks.py
   ```

`requirements.txt`의 torch는 CUDA 12.8 빌드입니다. GPU가 없어도 CPU로 돌아가지만 오래 걸립니다.

## 데이터 출처와 라이선스

- 사진: [Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html) validation 세트의 Flickr 사진, CC BY 2.0. 사진별 저작자는 `images/attribution.csv`에 있습니다.
- 마스크: Open Images 제공 마스크(CC BY 4.0)와, [Segment Anything](https://github.com/facebookresearch/segment-anything)으로 만든 마스크입니다.
- 원래 277장을 받았고, 쓰지 않을 31장은 선별 단계에서 뺐습니다. 그래서 `image_urls*.txt`와 `attribution.csv`에는 277장이 모두 남아 있습니다.
