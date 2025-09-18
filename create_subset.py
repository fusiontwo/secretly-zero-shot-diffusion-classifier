# 직접 추가한 스크립트
# 기능: 원본 데이터셋의 서브셋 생성 및 .npy 파일 생성
import numpy as np
from sklearn.model_selection import train_test_split
from diffusion.datasets import get_target_dataset
import os

# 데이터셋 다운로드
print("Food101 데이터셋 다운로드 시작.")
full_dataset = get_target_dataset(name='food', train=False, transform=None)

# 전체 데이터셋의 인덱스와 레이블 목록 생성
indices = list(range(len(full_dataset)))
labels = full_dataset._labels

# 샘플 개수 설정 
# 101개 클래스 * 클래스당 10개 = 1010개
n_samples = 1010

# train_test_split으로 층화 샘플링
# 모델 평가를 위한 훈련/테스트 데이터 분리가 아님.
# 클래스 별 일정 서브셋을 추출하기 위해, 훈련 세트에 서브셋을, 테스트 세트에 나머지는 담아 버리는 것임. 
subset_indices, _ = train_test_split(
    indices,
    train_size=n_samples,
    stratify=labels, # 레이블(클래스) 비율을 유지하며 샘플링
    random_state=42  # 시드 고정 (재현성)
)

# 인덱스를 numpy 파일로 저장
output_path = './datasets/subset/food_test_subset_1010.npy'

output_dir = os.path.dirname(output_path)
os.makedirs(output_dir, exist_ok=True)  # 디렉토리 유무 확인 후 생성

np.save(output_path, np.array(subset_indices))

print(f"{n_samples}개의 서브셋 생성 완료.")
print(f"저장 경로: {output_path}.")