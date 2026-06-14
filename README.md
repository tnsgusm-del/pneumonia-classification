# 🫁 흉부 X-ray 폐렴 분류 AI

> **Macro F1-Score 0.958 달성** | 총 53회 실험 | Swin-Transformer & EfficientNet 앙상블 동률

---

## 📌 프로젝트 개요

흉부 X-ray 이미지를 분석하여 폐렴(Pneumonia) 여부를 이진 분류하는 딥러닝 모델을 개발했습니다.  
물리치료사로서 쌓아온 임상 도메인 지식을 바탕으로 모델의 예측 결과를 의학적으로 검증하였습니다.

| 항목 | 내용 |
|------|------|
| 과제 유형 | 이진 분류 (NORMAL / PNEUMONIA) |
| 데이터셋 | HealthCareMagic 흉부 X-ray — 학습 5,216장 / 테스트 624장 |
| 평가 지표 | Macro F1-Score |
| 최종 성과 | **0.958** (Baseline 0.780 대비 +0.178) |
| 실험 횟수 | 총 53회 |

---

## 🛠 사용 기술

```
Python | PyTorch | EfficientNet-B4 | EfficientNet-B3 | Swin-Transformer-Base
Grad-CAM | OneCycleLR | Focal Loss | AdamW
```

---

## 🔍 핵심 전략

### 1. 사전학습 모델 (Transfer Learning)
- ImageNet 사전학습 EfficientNet 계열 활용
- SimpleCNN → ResNet18 → EfficientNet-B0 → B3 → B4 순차 업그레이드
- 마지막 분류층(fc layer)만 교체하는 Fine-tuning 방식

### 2. Focal Loss 도입
- 폐렴 X-ray는 정상과 시각적 차이가 미묘한 경우가 많음
- `FL = -(1-pt)^γ × log(pt)` — 경계선 케이스에 집중하는 학습
- gamma=2.0 / alpha=[2.0, 1.0] (클래스 불균형 보정)

### 3. 이기종 모델 앙상블
- EfficientNet-B4 (Focal Loss, 380px) × 0.6
- EfficientNet-B3 (CrossEntropy, 300px) × 0.4
- 서로 다른 손실 함수 + 입력 크기 → 다양성 확보 → 오류 상쇄

---

## 📊 실험 결과

| 실험 | 모델 | F1-Score | 비고 |
|------|------|----------|------|
| #1 | SimpleCNN (Baseline) | 0.780 | Augmentation 버그 |
| #4 | EfficientNet-B0 | 0.919 | — |
| #10 | B4 + Focal Loss + OneCycleLR | 0.936 | — |
| **#11** | **B4×0.6 + B3×0.4 앙상블** | **0.958** | **최고점 ★** |
| **#33** | **Swin-Transformer-Base** | **0.958** | **동률 ★** |

---

## 🧠 Grad-CAM 시각화

EfficientNet-B4의 마지막 Conv 블록에 Grad-CAM을 적용하여  
모델이 **방사선 전문의가 주목하는 폐 병변 영역**과 동일한 영역에 집중함을 임상적으로 검증했습니다.

| 케이스 | Grad-CAM 결과 | 임상적 의미 |
|--------|--------------|------------|
| 양측성 폐렴 | 좌우 폐 하부 음영 부위 집중 | 폐포 삼출 위치와 일치 |
| 단측성 폐렴 | 오른쪽 폐 중하부 집중 | 폐엽 실질화 패턴과 일치 |
| 경증 폐렴 | 양측 폐 전반에 분산 | 간질성 폐렴 패턴과 일치 |

---

## 💡 주요 인사이트

- **단순함의 역설**: CLAHE, EMA, LLRD, Mixup 등 추가 기법 모두 원본보다 낮아짐
- **전체 데이터 활용**: Validation 분리 없이 전체 학습 데이터 사용이 핵심
- **이기종 앙상블**: CNN과 Transformer가 서로 다른 이미지에서 실수 → 보완 효과

---

## 📁 파일 구성

```
📁 pneumonia-classification
├── README.md
├── pneumonia_classification.ipynb   # 전체 실험 코드
└── 폐렴분류_보고서.docx              # 상세 분석 보고서
```

---

## 👤 작성자

**권순현** | 오즈코딩스쿨 의료 AI 헬스케어 | 2026
