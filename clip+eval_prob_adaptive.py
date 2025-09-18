import argparse
import numpy as np
import os
import os.path as osp
import pandas as pd
import torch
import torch.nn.functional as F
import tqdm
from diffusion.datasets import get_target_dataset
from diffusion.models import get_sd_model, get_scheduler_config
from diffusion.utils import LOG_DIR, get_formatstr
import torchvision.transforms as torch_transforms
from torchvision.transforms.functional import InterpolationMode
# 타임 라이브러리 => 추론 시간 측정에 사용
import time
# 로깅 라이브러리 => 실험 주요 정보를 콘솔에 출력하기 위해 사용
import logging
# Wandb 라이브러리 추가
import wandb
# CLIP 라이브러리 추가
import clip
# 이미지 라이브러리 추가
from PIL import Image

# GPU 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

INTERPOLATIONS = {
    'bilinear': InterpolationMode.BILINEAR, # 선형 보간
    'bicubic': InterpolationMode.BICUBIC, # 3차 보간
    'lanczos': InterpolationMode.LANCZOS, # Lanczos 보간
}


def _convert_image_to_rgb(image):
    '''
    이미지를 RGB 색상 모드로 바꿈
    '''
    return image.convert("RGB")


def get_transform(interpolation=InterpolationMode.BICUBIC, size=512):
    '''
    전처리 (입력 이미지 → 텐서)
    '''
    transform = torch_transforms.Compose([
        torch_transforms.Resize(size, interpolation=interpolation),
        torch_transforms.CenterCrop(size), # 중심을 기준으로 정사각형으로 자름
        _convert_image_to_rgb, # RGB 색상 모드로 변경
        torch_transforms.ToTensor(), # 텐서로 변환
        torch_transforms.Normalize([0.5], [0.5]) # 정규화
    ])
    return transform


def center_crop_resize(img, interpolation=InterpolationMode.BILINEAR):
    '''
    인자로 이미지를 받고, BILINEAR를 사용함
    '''
    transform = get_transform(interpolation=interpolation) # 전처리
    return transform(img) # 변환


def eval_prob_adaptive(unet, latent, text_embeds, scheduler, args, latent_size=64, all_noise=None):
    '''
    최적의 프롬프트 탐색

    Args:
        unet: 디퓨젼 모델의 U-Net.
        latent: 잠재 벡터.
        text_embeds: 텍스트 임베딩.
        scheduler: 스케줄러.
        args: 하이퍼파라미터.
        latent_size: 잠재 벡터의 크기.
        all_noise: 모든 노이즈.
    '''
    scheduler_config = get_scheduler_config(args) # 스케줄러 설정
    T = scheduler_config['num_train_timesteps'] # 타임스텝
    max_n_samples = max(args.n_samples) # 샘플링 개수 중 최대값

    if all_noise is None:
        # 모든 노이즈 텐서를 한 번에 생성
        all_noise = torch.randn((max_n_samples * args.n_trials, 4, latent_size, latent_size), device=latent.device)
    if args.dtype == 'float16':
        all_noise = all_noise.half()
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.half()

    data = dict() # 각 프롬프트별 평가 결과를 저장할 dict
    t_evaluated = set() # 이미 평가한 타임스텝 집합
    # 아직 남아있는 프롬프트 인덱스들
    remaining_prmpt_idxs = list(range(len(text_embeds)))
    start = T // max_n_samples // 2 # 전체 타임스텝을 샘플 개수로 나눈 것의 절반
    # 전체 타임스텝 중 일부 체크포인트만 골라 평가
    t_to_eval = list(range(start, T, T // max_n_samples))[:max_n_samples]

    # 샘플링할 타임스텝 개수, 남겨둘 클래스 개수
    for n_samples, n_to_keep in zip(args.n_samples, args.to_keep):
        ts = []
        noise_idxs = []
        text_embed_idxs = []
        curr_t_to_eval = t_to_eval[len(t_to_eval) // n_samples // 2::len(t_to_eval) // n_samples][:n_samples]
        curr_t_to_eval = [t for t in curr_t_to_eval if t not in t_evaluated]
        # 남겨둔 클래스와 평가할 타임스텝들을 조합하여 배치 작업 준비
        for prompt_i in remaining_prmpt_idxs:
            for t_idx, t in enumerate(curr_t_to_eval, start=len(t_evaluated)):
                ts.extend([t] * args.n_trials)
                noise_idxs.extend(list(range(args.n_trials * t_idx, args.n_trials * (t_idx + 1))))
                text_embed_idxs.extend([prompt_i] * args.n_trials)
        t_evaluated.update(curr_t_to_eval)

        # U-Net을 이용한 예측 오류 계산
        pred_errors = eval_error(unet, scheduler, latent, all_noise, ts, noise_idxs,
                                 text_embeds, text_embed_idxs, args.batch_size, args.dtype, args.loss)
        # 계산된 오류를 프롬프트별로 정리 → data 딕셔너리에 저장
        # match up computed errors to the data
        for prompt_i in remaining_prmpt_idxs:
            mask = torch.tensor(text_embed_idxs) == prompt_i
            prompt_ts = torch.tensor(ts)[mask]
            prompt_pred_errors = pred_errors[mask]
            if prompt_i not in data:
                data[prompt_i] = dict(t=prompt_ts, pred_errors=prompt_pred_errors)
            else:
                data[prompt_i]['t'] = torch.cat([data[prompt_i]['t'], prompt_ts])
                data[prompt_i]['pred_errors'] = torch.cat([data[prompt_i]['pred_errors'], prompt_pred_errors])

        # compute the next remaining idxs
        # 각 프롬프트의 평균 예측 오류 계산
        errors = [-data[prompt_i]['pred_errors'].mean() for prompt_i in remaining_prmpt_idxs]
        # 오류가 가장 적은 n_to_keep개의 프롬프트 인덱스를 찾음
        best_idxs = torch.topk(torch.tensor(errors), k=n_to_keep, dim=0).indices.tolist()
        # 프롬프트 인덱스 목록 업데이트
        remaining_prmpt_idxs = [remaining_prmpt_idxs[i] for i in best_idxs]

    # organize the output
    # 루프가 모두 끝나면 하나의 프롬프트만 남게 됨
    assert len(remaining_prmpt_idxs) == 1
    pred_idx = remaining_prmpt_idxs[0]

    return pred_idx, data


def eval_error(unet, scheduler, latent, all_noise, ts, noise_idxs,
               text_embeds, text_embed_idxs, batch_size=32, dtype='float32', loss='l2'):
    '''
    U-Net의 노이즈 예측 오류를 계산하는 함수

    Args:
        unet: 노이즈를 예측하는 디퓨전 모델의 U-Net.
        scheduler: 디퓨전 과정의 타임스텝과 노이즈 스케줄을 관리하는 객체.
        latent: 노이즈를 추가할 원본 잠재 벡터.
        all_noise: 미리 생성된 전체 노이즈 텐서.
        ts: 평가할 타임스텝들의 리스트.
        noise_idxs: all_noise 텐서에서 사용할 노이즈의 인덱스 리스트.
        text_embeds: 전체 텍스트 프롬프트 후보들의 임베딩 텐서.
        text_embed_idxs: text_embeds 텐서에서 사용할 텍스트 임베딩의 인덱스 리스트.
        batch_size: 한 번에 처리할 데이터의 크기.
        dtype: 연산에 사용할 데이터 타입 ('float32' 또는 'float16').
        loss: 오차 계산에 사용할 손실 함수 ('l1', 'l2', 'huber').
    '''
    assert len(ts) == len(noise_idxs) == len(text_embed_idxs)
    pred_errors = torch.zeros(len(ts), device='cpu')
    idx = 0
    with torch.inference_mode(): # 추론 모드
        # 배치 단위로 나누어 처리
        for _ in tqdm.trange(len(ts) // batch_size + int(len(ts) % batch_size != 0), leave=False):
            # 배치 데이터 준비
            batch_ts = torch.tensor(ts[idx: idx + batch_size])
            noise = all_noise[noise_idxs[idx: idx + batch_size]]
            noised_latent = latent * (scheduler.alphas_cumprod[batch_ts] ** 0.5).view(-1, 1, 1, 1).to(device) + \
                            noise * ((1 - scheduler.alphas_cumprod[batch_ts]) ** 0.5).view(-1, 1, 1, 1).to(device)
            t_input = batch_ts.to(device).half() if dtype == 'float16' else batch_ts.to(device)
            text_input = text_embeds[text_embed_idxs[idx: idx + batch_size]]
            noise_pred = unet(noised_latent, t_input, encoder_hidden_states=text_input).sample
            # 실제 노이즈와 예측된 노이즈 간의 차이를 계산
            if loss == 'l2':
                error = F.mse_loss(noise, noise_pred, reduction='none').mean(dim=(1, 2, 3))
            elif loss == 'l1':
                error = F.l1_loss(noise, noise_pred, reduction='none').mean(dim=(1, 2, 3))
            elif loss == 'huber':
                error = F.huber_loss(noise, noise_pred, reduction='none').mean(dim=(1, 2, 3))
            else:
                raise NotImplementedError
            # 계산된 오류를 CPU 메모리로 옮기고, pred_errors 텐서에 저장
            pred_errors[idx: idx + len(batch_ts)] = error.detach().cpu()
            idx += len(batch_ts)
    return pred_errors


def main():
    '''
    제로샷 이미지 분류를 수행하고 정확도 측정
    '''
    parser = argparse.ArgumentParser()

    # dataset args (데이터셋 관련 인자)
    parser.add_argument('--dataset', type=str, default='pets',
                        choices=['pets', 'flowers', 'stl10', 'mnist', 'cifar10', 'food', 'caltech101', 'imagenet',
                                 'objectnet', 'aircraft'], help='Dataset to use')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'], help='Name of split')

    # run args (실행 관련 인자)
    parser.add_argument('--version', type=str, default='2-0', help='Stable Diffusion model version')
    parser.add_argument('--img_size', type=int, default=512, choices=(256, 512), help='Number of trials per timestep')
    parser.add_argument('--batch_size', '-b', type=int, default=32)
    parser.add_argument('--n_trials', type=int, default=1, help='Number of trials per timestep')
    parser.add_argument('--prompt_path', type=str, required=True, help='Path to csv file with prompts to use')
    parser.add_argument('--noise_path', type=str, default=None, help='Path to shared noise to use')
    parser.add_argument('--subset_path', type=str, default=None, help='Path to subset of images to evaluate')
    parser.add_argument('--dtype', type=str, default='float16', choices=('float16', 'float32'),
                        help='Model data type to use')
    parser.add_argument('--interpolation', type=str, default='bicubic', help='Resize interpolation type')
    parser.add_argument('--extra', type=str, default=None, help='To append to the run folder name')
    parser.add_argument('--n_workers', type=int, default=1, help='Number of workers to split the dataset across')
    parser.add_argument('--worker_idx', type=int, default=0, help='Index of worker to use')
    parser.add_argument('--load_stats', action='store_true', help='Load saved stats to compute acc')
    parser.add_argument('--loss', type=str, default='l2', choices=('l1', 'l2', 'huber'), help='Type of loss to use')

    # CLIP 후보 선정을 위한 인자 추가
    parser.add_argument('--clip_model', type=str, default='ViT-B/32', help='CLIP model version to use for pre-filtering')
    parser.add_argument('--clip_k', type=int, default=5, help='Number of top candidates to select with CLIP')

    # args for adaptively choosing which classes to continue trying
    parser.add_argument('--to_keep', nargs='+', type=int, required=True)
    parser.add_argument('--n_samples', nargs='+', type=int, required=True)

    args = parser.parse_args()
    assert len(args.to_keep) == len(args.n_samples)

    # Wandb 초기화, 실험명 설정
    to_keep_str = '_'.join(map(str, args.to_keep))
    n_samples_str = '_'.join(map(str, args.n_samples))
    run_name = (
        f"sd_{args.version}_"
        f"keep_{to_keep_str}_samples_{n_samples_str}_"
        f"bs_{args.batch_size}_size_{args.img_size}"
    )

    # Wandb 초기화
    wandb.init(
        project="table1-reproduction",
        name=run_name,
        config=args  # 실행 인자 전체를 저장
    )

    # --- 로그 파일 설정 ---
    log_file_path = "experiment/experiment_log_clip+dc.log"
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 핸들러 중복 추가 방지
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        # 파일 핸들러: 파일에 로그 저장
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # 콘솔(스트림) 핸들러: 콘솔에 로그 출력
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    # --- 로그 파일 설정 ---
    
    # make run output folder (출력 폴더 지정)
    name = f"v{args.version}_{args.n_trials}trials_"
    name += f"bs{args.batch_size}_"
    name += '_'.join(map(str, args.to_keep)) + 'keep_'
    name += '_'.join(map(str, args.n_samples)) + 'samples'
    if args.interpolation != 'bicubic':
        name += f'_{interpolation}'
    if args.loss == 'l1':
        name += '_l1'
    elif args.loss == 'huber':
        name += '_huber'
    if args.img_size != 512:
        name += f'_{args.img_size}'
    if args.extra is not None:
        run_folder = osp.join(LOG_DIR, args.dataset + '_' + args.extra, name)
    else:
        run_folder = osp.join(LOG_DIR, args.dataset, name)
    os.makedirs(run_folder, exist_ok=True)
    print(f'Run folder: {run_folder}')

    # set up dataset and prompts
    interpolation = INTERPOLATIONS[args.interpolation] # 보간 방식 지정
    transform = get_transform(interpolation, args.img_size) # 이미지 전처리
    latent_size = args.img_size // 8 # 잠재 공간 사이즈
    # 타겟 데이터셋 지정
    target_dataset = get_target_dataset(args.dataset, train=args.split == 'train', transform=None) 
    # 프롬프트 데이터프레임
    prompts_df = pd.read_csv(args.prompt_path)

    # load pretrained models
    # 디퓨젼 모델 구성 요소(VAE, Tokenizer, Text Encoder, UNet, Scheduler) 로드
    vae, tokenizer, text_encoder, unet, scheduler = get_sd_model(args)
    # VAE, Tokenizer, Text Encoder는 GPU로 보내는 명령어
    vae = vae.to(device)
    text_encoder = text_encoder.to(device)
    unet = unet.to(device)
    torch.backends.cudnn.benchmark = True

    # CLIP 모델 로드
    print(f"Loading CLIP model: {args.clip_model}")
    clip_model, clip_preprocess = clip.load(args.clip_model, device=device)

    # load noise (노이즈 로드)
    if args.noise_path is not None:
        assert not args.zero_noise
        all_noise = torch.load(args.noise_path).to(device)
        print('Loaded noise from', args.noise_path)
    else:
        all_noise = None

    # refer to https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py#L276
    text_input = tokenizer(prompts_df.prompt.tolist(), padding="max_length",
                           max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")

    # 텍스트 프롬프트를 숫자 벡터로 변환 (임베딩)
    embeddings = []
    with torch.inference_mode():
        for i in range(0, len(text_input.input_ids), 100):
            text_embeddings = text_encoder(
                text_input.input_ids[i: i + 100].to(device),
            )[0]
            embeddings.append(text_embeddings)
    text_embeddings = torch.cat(embeddings, dim=0)
    # assert (목적: 버그 조기 발견)
    # 텍스트 임베딩의 개수와 원본 프롬프트 개수 일치 여부를 확인
    assert len(text_embeddings) == len(prompts_df)

    # subset of dataset to evaluate
    # 평가를 수행할 이미지 목록 결정
    if args.subset_path is not None:
        # np.load(): numpy 바이너리 파일을 읽어들임.
        idxs = np.load(args.subset_path).tolist()
    else:
        idxs = list(range(len(target_dataset)))
    # 병렬 처리를 위한 worker 설정
    idxs_to_eval = idxs[args.worker_idx::args.n_workers]

    formatstr = get_formatstr(len(target_dataset) - 1)
    correct = 0
    total = 0
    total_inference_time = 0.0

    print("Start warm-up...")
    with torch.no_grad():
        # 더미 데이터 생성
        dummy_image_tensor = torch.randn(1, 3, args.img_size, args.img_size, device=device)
        if args.dtype == 'float16':
            dummy_image_tensor = dummy_image_tensor.half()
        
        # 더미 데이터로 추론 함수를 한 번 호출하여 GPU 커널을 미리 컴파일
        dummy_latent = vae.encode(dummy_image_tensor).latent_dist.mean * 0.18215
        eval_prob_adaptive(unet, dummy_latent, text_embeddings[:args.clip_k], scheduler, args, latent_size)
    print("Warm-up finished.")

    # 진행 상황 표시
    pbar = tqdm.tqdm(idxs_to_eval)
    for i in pbar:
        if total > 0:
            pbar.set_description(f'Acc: {100 * correct / total:.2f}%')
        fname = osp.join(run_folder, formatstr.format(i) + '.pt')
        if os.path.exists(fname):
            print('Skipping', i)
            if args.load_stats:
                data = torch.load(fname)
                correct += int(data['pred'] == data['label'])
                total += 1
            continue
        # image, label = target_dataset[i]  # 데이터 로드

        # 원본 PIL 이미지를 CLIP 전처리를 위해 따로 저장
        pil_image, label = target_dataset[i]
        image = transform(pil_image)  

        start_time = time.time()

        # 1단계: CLIP으로 K개 후보 선정
        with torch.no_grad():
            # 이미지 전처리 및 텍스트 토큰화
            clip_image_input = clip_preprocess(pil_image).unsqueeze(0).to(device)
            clip_text_inputs = clip.tokenize(prompts_df.prompt.tolist(), truncate=True).to(device)
            
            # 이미지와 텍스트 피처 계산
            image_features = clip_model.encode_image(clip_image_input)
            text_features = clip_model.encode_text(clip_text_inputs)
            
            # 정규화 및 유사도 계산
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            
            # 유사도가 가장 높은 K개의 인덱스 추출
            _, top_k_indices = torch.topk(similarity, args.clip_k, dim=1)
            top_k_indices = top_k_indices.squeeze(0) 
            
            top_k_indices = top_k_indices.cpu().tolist()
            print(f"\nCLIP's Top-{args.clip_k} candidates: {[prompts_df.prompt[j] for j in top_k_indices]}")

            # K개 후보에 해당하는 텍스트 임베딩만 선택
            clip_candidate_embeddings = text_embeddings[top_k_indices]

        # 2단계: Generative Classifier로 최종 판별
        with torch.no_grad():
            img_input = image.to(device).unsqueeze(0)
            if args.dtype == 'float16':
                img_input = img_input.half()
            # VAE가 이미지를 잠재 벡터로 압축
            x0 = vae.encode(img_input).latent_dist.mean
            x0 *= 0.18215
        # 최적의 프롬프트 예측

        pred_idx_local, pred_errors = eval_prob_adaptive(
            unet, x0, clip_candidate_embeddings, scheduler, args, latent_size, all_noise
        )
        final_pred_idx = top_k_indices[pred_idx_local]

        end_time = time.time()

        inference_time = end_time - start_time
        print(f"\n이미지 X의 Inference time: {inference_time}초")

        # 총 추론 시간에 개별 이미지 추론 시간 누적
        total_inference_time += inference_time

        pred = prompts_df.classidx[final_pred_idx] # 최종 예측 클래스 인덱스 사용
        # 예측 결과와 정답 레이블을 파일로 저장
        torch.save(dict(errors=pred_errors, pred=pred, label=label), fname)
        # 예측 결과와 정답 레이블이 일치하면 정답 카운터 증가 (+1)
        if pred == label:
            correct += 1
        total += 1

    if total > 0:
        final_accuracy = 100 * correct / total
        avg_inference_time = total_inference_time / total
    else:
        final_accuracy = 0
        avg_inference_time = 0

    args_str = "\n".join([f"- {key}: {value}" for key, value in vars(args).items()])

    # 주요 결과 요약
    results_summary = (
        f"\n========== {args.dataset}에 대한 결과 ==========\n"
        f"---------- 전체 실행 인자 ----------\n"
        f"{args_str}\n"
        f"---------------------------------\n"
        f"총 이미지 수: {total}개\n"
        f"최종 정확도: {final_accuracy:.2f}%\n"
        f"총 추론 시간: {total_inference_time:.2f}초\n"
        f"이미지 당 평균 추론 시간: {avg_inference_time:.4f}초"
    )

    # 로거를 통해 최종 결과 기록
    logger.info(results_summary)
    print(f"\n{log_file_path}에 결과 추가 완료.")

    if total > 0:
        summary_log = {
            "final_accuracy": final_accuracy,
            "avg_inference_time_sec": avg_inference_time,
            "total_inference_time_sec": total_inference_time,
            "total_images": total
        }
        
        summary_table = wandb.Table(columns=list(summary_log.keys()))
        summary_table.add_data(*list(summary_log.values()))

        final_log_data = summary_log
        final_log_data['summary_table'] = summary_table
        
        wandb.log(final_log_data)
        
    wandb.finish()


if __name__ == '__main__':
    main()