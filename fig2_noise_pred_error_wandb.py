import torch
import pandas as pd
from diffusers import StableDiffusionPipeline, DDIMScheduler # Denoising Diffusion Implicit Models
from PIL import Image
import torchvision.transforms as T
from tqdm.auto import tqdm
import wandb
from typing import List, Dict, Any, Tuple

# 주요 설정
CONFIG = {
    "wandb_project": "figure2-reproduction",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_id": "stabilityai/stable-diffusion-2-1-base",
    "image_path": "./assets/fig2_pyrenees/great_pyrenees_3.jpg",
    "prompts": ["a photo of a Samoyed dog", "a photo of a Great Pyrenees dog"],
    "seeds": [42, 123, 555, 1000],
    "timesteps_range": (1, 1000),
    "image_size": (512, 512),
}

def setup_pipeline(model_id: str, device: str) -> Tuple[Any, ...]:
	"""
	DDIM 파이프라인 생성
	"""
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, scheduler=scheduler, torch_dtype=torch.float16
    ).to(device)
    return pipe.vae, pipe.tokenizer, pipe.text_encoder, pipe.unet, pipe.scheduler

def prepare_data(config: Dict[str, Any], vae, tokenizer, text_encoder, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
	"""
	이미지 데이터 전처리 및 텍스트 임베딩
	"""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    image = Image.open(config["image_path"]).convert("RGB").resize(config["image_size"])
    image_tensor = transform(image).unsqueeze(0).to(device, dtype=torch.float16)
    with torch.no_grad():
        latents = vae.encode(image_tensor).latent_dist.sample() * vae.config.scaling_factor
    with torch.no_grad():
        text_inputs = tokenizer(
            config["prompts"],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = text_encoder(text_inputs.input_ids.to(device))[0]
    return latents, text_embeddings

def calculate_raw_errors_for_seed(latents: torch.Tensor, text_embeddings: torch.Tensor, unet,
    scheduler, config: Dict[str, Any], seed: int, device: str
) -> pd.DataFrame:
    """
    단일 시드에 대한 raw_error만 계산하여 데이터프레임으로 반환
    """
    single_seed_errors_data = []
    timesteps = torch.arange(*config["timesteps_range"])
    prompts = config["prompts"]

    torch.manual_seed(seed)
    noise = torch.randn_like(latents)

    for t_val in tqdm(timesteps, desc=f"Calculating raw error (Seed {seed})", leave=False):
        t = torch.tensor([t_val.item()], device=device)
        noisy_latents = scheduler.add_noise(latents, noise, t)
        for i, prompt in enumerate(prompts):
            with torch.no_grad():
                noise_pred = unet(noisy_latents, t, encoder_hidden_states=text_embeddings[i].unsqueeze(0)).sample
                error = torch.nn.functional.mse_loss(noise_pred, noise, reduction='sum').item()
            single_seed_errors_data.append([seed, t_val.item(), prompt, error])
            
    return pd.DataFrame(single_seed_errors_data, columns=["seed", "timestep", "prompt", "raw_error"])

def log_results_to_wandb(df: pd.DataFrame):
    """
    계산된 오차를 시계열 메트릭과 테이블 형태로 Wandb에 로깅
    """
    for t_step, group in tqdm(df.groupby('timestep'), desc="Logging metrics to wandb"):
        log_data = {}
        for _, row in group.iterrows():
            prompt_key = "Samoyed" if "Samoyed" in row.prompt else "Great_Pyrenees"
            metric_name = f"normalized_error/{prompt_key}"
            log_data[metric_name] = row.normalized_error
        wandb.log(log_data, step=int(t_step))

    error_table = wandb.Table(dataframe=df)
    wandb.log({"normalized_noise_errors_table": error_table})

def main():
    components = setup_pipeline(CONFIG["model_id"], CONFIG["device"])
    vae, tokenizer, text_encoder, unet, scheduler = components
    latents, text_embeddings = prepare_data(CONFIG, vae, tokenizer, text_encoder, CONFIG["device"])
    
    all_errors_dfs = []
    for seed in CONFIG["seeds"]:
        df_raw_error = calculate_raw_errors_for_seed(
            latents, text_embeddings, unet, scheduler, CONFIG, seed, CONFIG["device"]
        )
        all_errors_dfs.append(df_raw_error)
    
    combined_df = pd.concat(all_errors_dfs, ignore_index=True)

    mean_errors = combined_df.groupby('timestep')['raw_error'].transform('mean')
    # 정규화: (로우 에러) - (평균 에러)
    combined_df["normalized_error"] = combined_df["raw_error"] - mean_errors
    print("Normalization complete using data from all seeds.")

    for seed in CONFIG["seeds"]:
        run_config = CONFIG.copy()
        run_config["current_seed"] = seed
        
        wandb.init(
            project=CONFIG["wandb_project"],  # 프로젝트 설정 
            config=run_config,  # 실험 설정
            name=f"run_seed_{seed}_pyrenees_3",  # 실험명
            reinit=True
        )
        print(f"--- Starting W&B run for seed: {seed} ---")
        
        # 현재 시드의 데이터
        df_to_log = combined_df[combined_df["seed"] == seed]
        # wandb에 로깅
        log_results_to_wandb(df_to_log)
        
        wandb.finish()
        print(f"--- Finished W&B run for seed: {seed} ---")

    print("All Wandb logging is complete for all seeds.")

if __name__ == "__main__":
    main()