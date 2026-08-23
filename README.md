# 흉부 X-ray 폐렴 분류 AI

> Macro F1-Score 0.958 · 총 53회 실험 · Swin-Transformer & EfficientNet 앙상블 동률

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet%20%7C%20Swin-orange)](https://pytorch.org/)
[![Result](https://img.shields.io/badge/Macro%20F1-0.958-brightgreen)]()

---

## 프로젝트 개요

흉부 X-ray 이미지를 분석해 폐렴(Pneumonia) 여부를 이진 분류하는 모델입니다. 물리치료사로 쌓은 임상 도메인 지식을 바탕으로, 모델이 실제로 어떤 근거로 예측하는지 Grad-CAM으로 검증했습니다.

| 항목 | 내용 |
|---|---|
| 과제 유형 | 이진 분류 (NORMAL / PNEUMONIA) |
| 데이터셋 | HealthCareMagic 흉부 X-ray — 학습 5,216장 / 테스트 624장 |
| 평가 지표 | Macro F1-Score |
| 최종 성과 | **0.958** (Baseline 0.780 대비 +0.178) |
| 실험 횟수 | 총 53회 |
| 담당 역할 | 모델 설계·학습, Grad-CAM 검증, 앙상블 구성 |

---

## 실행 환경 (Requirements)

```
python >= 3.10
```

```bash
pip install -r requirements.txt
```

필요 패키지: `torch`, `torchvision`, `timm`(Swin-Transformer), `grad-cam`, `numpy`, `pandas`, `scikit-learn`, `Pillow`

---

## 재현성 (Reproducibility)

- **데이터 분할**: Validation 세트를 별도로 분리하지 않고 전체 학습 데이터 사용 (아래 "주요 인사이트" 참고) — 최종 평가는 별도 test set(624장) 기준
- **입력 해상도**: EfficientNet-B4는 380px, EfficientNet-B3는 300px로 서로 다르게 학습 — 앙상블 시 각 모델의 원래 입력 크기 그대로 추론

---

## 사용 기술

`Python` `PyTorch` `EfficientNet-B4` `EfficientNet-B3` `Swin-Transformer-Base` `Grad-CAM` `OneCycleLR` `Focal Loss` `AdamW`

---

## 핵심 전략

### 1. 사전학습 모델(Transfer Learning) 단계적 업그레이드
ImageNet 사전학습 가중치를 가져와 마지막 분류층(fc layer)만 교체하는 방식으로 시작해, `SimpleCNN → ResNet18 → EfficientNet-B0 → B3 → B4` 순으로 백본을 바꿔가며 성능을 확인했습니다.

### 2. Focal Loss로 경계선 케이스 대응
폐렴과 정상 X-ray는 시각적 차이가 미묘한 경우가 많아, 맞히기 쉬운 샘플의 loss 비중을 낮추고 어려운 샘플에 집중하는 Focal Loss를 적용했습니다.

```python
FL = -(1 - pt) ** gamma * log(pt)
# gamma=2.0, alpha=[2.0, 1.0] (클래스 불균형 보정)
```

### 3. 이기종 모델 앙상블
서로 다른 손실 함수·입력 해상도로 학습한 두 모델을 가중 평균했습니다. 방식이 다른 모델일수록 서로 다른 샘플에서 실수하기 때문에, 한쪽이 놓친 사례를 다른 쪽이 보완하는 효과가 있습니다.

```
EfficientNet-B4 (Focal Loss, 380px) × 0.6
EfficientNet-B3 (CrossEntropy, 300px) × 0.4
```

---

## 실험 결과

| 실험 | 모델 | F1-Score | 비고 |
|---|---|---|---|
| #1 | SimpleCNN (Baseline) | 0.780 | Augmentation 미적용 버그 발견 |
| #4 | EfficientNet-B0 | 0.919 | 백본 교체 |
| #10 | B4 + Focal Loss + OneCycleLR | 0.936 | — |
| **#11** | **B4×0.6 + B3×0.4 앙상블** | **0.958** | 최고점 |
| **#33** | **Swin-Transformer-Base** | **0.958** | 단일 모델로 앙상블과 동률 |

---

## Grad-CAM 시각화

EfficientNet-B4의 마지막 Conv 블록에 Grad-CAM을 적용해, 모델이 실제로 폐 병변 부위를 보고 판단하는지 확인했습니다. 방사선 전문의가 주목하는 영역과 모델의 활성화 영역을 비교해 임상적으로 검증했습니다.

| 케이스 | Grad-CAM 결과 | 임상적 의미 |
|---|---|---|
| 양측성 폐렴 | 좌우 폐 하부 음영 부위 집중 | 폐포 삼출 위치와 일치 |
| 단측성 폐렴 | 오른쪽 폐 중하부 집중 | 폐엽 실질화 패턴과 일치 |
| 경증 폐렴 | 양측 폐 전반에 분산 | 간질성 폐렴 패턴과 일치 |

---

## 주요 인사이트

- **추가 기법이 항상 도움되지는 않음**: CLAHE, EMA, LLRD, Mixup을 각각 추가해봤지만 모두 원본보다 F1이 낮아져 최종안에서는 제외
- **전체 데이터 활용**: 데이터셋 규모가 크지 않아, validation을 따로 떼어내는 것보다 전체를 학습에 쓰고 별도 test set으로만 평가하는 쪽이 더 안정적인 결과로 이어짐
- **이기종 앙상블의 효과**: CNN(EfficientNet)과 Transformer(Swin)가 서로 다른 이미지에서 실수하는 경향이 있어, 구조가 다른 모델을 섞는 것 자체가 성능 개선에 기여

---

## 프로젝트 구조

```
pneumonia-classification/
├── pneumonia_classification.ipynb    # 전체 실험 코드 (#1~#53)
├── 폐렴분류_보고서.docx                # 상세 분석 보고서
├── requirements.txt
└── README.md
```

### 실행 방법

```bash
jupyter notebook pneumonia_classification.ipynb
```

---

## 작성자

권순현 · 오즈코딩스쿨 의료 AI 헬스케어 · 2026
