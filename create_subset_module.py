# 실행 커맨드 예시:
# python create_subset_module.py --dataset cifar10 --n_samples 100 --split test

# -------------------
# PyTorch datasets: https://docs.pytorch.org/vision/stable/datasets.html

# 'cifar10': 10 class (Train: 50,000 / Test: 10,000)
# 'stl10': 10 class (Train: 5,000 / Test: 8,000)
# 'pets': 37 class (Train: 3,680 / Test: 3,669) d
# 'flowers': 102 class (Train: 2,040 / Test: 6,149) d
# 'aircraft': 100 class (Train: 6,667 / Test: 3,333) d
# 'food': 101 class (Train: 75,750 / Test: 25,250)
# 'eurosat': 10 class (Train: 없음 / Test: 27,000) d
# 'caltech101': 101 class (Train: 없음 / Test: 3,030) d
# 'mnist': 10 class (Train: 60,000 / Test: 10,000)
# -------------------

import numpy as np
from sklearn.model_selection import train_test_split
from diffusion.datasets import get_target_dataset
import os
import argparse

def create_subset(dataset_name: str, n_samples: int, train_split: bool):
    """
    지정된 데이터셋의 서브셋을 생성하고 .npy 파일로 저장합니다.
    """
    full_dataset = get_target_dataset(name=dataset_name, train=train_split, transform=None)
    print("데이터셋 로딩 완료.")

    # 전체 데이터셋의 인덱스와 레이블 목록 생성
    indices = list(range(len(full_dataset)))
    
    # 레이블 속성 가져오기 (층화 샘플링을 위해 레이블은 필수)
    if hasattr(full_dataset, '_labels'):
        labels = full_dataset._labels
    elif hasattr(full_dataset, 'labels'):
        labels = full_dataset.labels
    elif hasattr(full_dataset, 'targets'):
        labels = full_dataset.targets
    else:
        raise AttributeError(f"'{dataset_name}' 데이터셋에서 레이블 속성(_labels, labels, targets)을 찾을 수 없습니다.")

    # train_test_split으로 층화 샘플링
    subset_indices, _ = train_test_split(
        indices,
        train_size=n_samples,
        stratify=labels,  # 레이블(클래스) 비율을 유지하며 샘플링
        random_state=42   # 시드 고정 (재현성)
    )
    print("샘플링 완료.")

    # 인덱스를 numpy 파일로 저장
    split_str = "train" if train_split else "test"
    output_path = f'./datasets/subset/{dataset_name}_{split_str}_subset_{n_samples}.npy'
    
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    np.save(output_path, np.array(subset_indices))

    print(f"[서브셋 생성 완료]")
    print(f" - 데이터셋: {dataset_name}")
    print(f" - 샘플 개수: {n_samples}")
    print(f" - 저장 경로: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="데이터셋 서브셋 생성 스크립트")
    
    # 사용할 수 있는 데이터셋 목록
    available_datasets = [
        'cifar10', 'stl10', 'pets', 'flowers', 'aircraft', 'food',
        'eurosat', 'caltech101', 'mnist'
    ]
    
    parser.add_argument('--dataset', type=str, required=True, choices=available_datasets,
                        help=f"서브셋을 생성할 데이터셋 목록: {', '.join(available_datasets)}")
    parser.add_argument('--n_samples', type=int, required=True,
                        help="추출할 총 샘플 개수")
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                        help="데이터셋의 어떤 부분(split)을 사용할지 선택 (기본값: test)")

    args = parser.parse_args()
    
    is_train_split = True if args.split == 'train' else False
    
    create_subset(args.dataset, args.n_samples, is_train_split)

if __name__ == '__main__':
    main()