### Not Done

# import torch
# import wandb
# from torchvision import transforms
# from torchvision.datasets import OxfordIIITPet
# from diffusers import StableDiffusionPipeline, DDIMScheduler
# from tqdm.auto import tqdm
# from typing import Dict, Any, Tuple, List

# CONFIG = {
#     "max_timesteps": 50,
#     "max_images": 10,
#     "wandb_project_name": "figure3-reproduction",
#     "stable_diffusion_model": "stabilityai/stable-diffusion-2-1-base",
#     "device": "cuda" if torch.cuda.is_available() else "cpu",
# }

# def setup_models(model_name: str, device: str) -> Dict[str, Any]:
#     pipe = StableDiffusionPipeline.from_pretrained(model_name, torch_dtype=torch.float16)
#     pipe = pipe.to(device)
#     return {
#         "tokenizer": pipe.tokenizer,
#         "text_encoder": pipe.text_encoder,
#         "vae": pipe.vae,
#         "unet": pipe.unet,
#         "scheduler": DDIMScheduler.from_config(pipe.scheduler.config),
#     }

# def prepare_data(models: Dict[str, Any], max_images: int, device: str) -> Tuple[Any, int, torch.Tensor, int]:
#     preprocess = transforms.Compose([
#         transforms.Resize((512, 512)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5]),
#     ])
#     dataset = OxfordIIITPet(root="./datasets", split="test", transform=preprocess, download=True)
#     images_to_process = len(dataset) if max_images is None else min(max_images, len(dataset))
    
#     with torch.no_grad():
#         prompts = [f"a photo of a {name}" for name in dataset.classes]
#         text_inputs = models["tokenizer"](
#             prompts, padding="max_length", max_length=models["tokenizer"].model_max_length, 
#             truncation=True, return_tensors="pt"
#         )
#         embeddings = models["text_encoder"](text_inputs.input_ids.to(device))[0].half()
        
#     return dataset, images_to_process, embeddings, len(dataset.classes)

# def evaluate_timestep(t: int, dataset: Any, num_images: int, num_classes: int,
#     models: Dict[str, Any], text_embeddings: torch.Tensor, device: str
# ) -> float:
#     correct_predictions = 0
    
#     inner_pbar = tqdm(range(num_images), desc=f"Images for t={t}", leave=False)
#     for i in inner_pbar:
#         image, true_label_idx = dataset[i]
#         image = image.unsqueeze(0).to(device).half()

#         with torch.no_grad():
#             latents = models["vae"].encode(image).latent_dist.sample() * models["vae"].config.scaling_factor
#             noise = torch.randn_like(latents)
#             timestep = torch.tensor([t], device=device)
#             noisy_latents = models["scheduler"].add_noise(latents, noise, timestep)
            
#             # 1. noisy_latents를 클래스 개수만큼 복제하여 배치 생성
#             latent_batch = noisy_latents.repeat(num_classes, 1, 1, 1)
            
#             # 2. 모든 클래스 임베딩을 사용하여 U-Net을 단 한 번만 호출
#             predicted_noise_batch = models["unet"](
#                 latent_batch, 
#                 timestep, 
#                 encoder_hidden_states=text_embeddings
#             ).sample
            
#             # 3. 모든 클래스에 대한 오차를 한 번에 계산
#             #    (num_classes, C, H, W) -> (num_classes, C*H*W) -> (num_classes)
#             errors = (predicted_noise_batch - noise).pow(2).mean(dim=(1,2,3))
            
#             # 4. 가장 작은 오차를 가진 클래스의 인덱스를 찾음
#             predicted_label_idx = torch.argmin(errors).item()
            
#             if predicted_label_idx == true_label_idx:
#                 correct_predictions += 1
                
#     return (correct_predictions / num_images) * 100

# def main():
#     models = setup_models(CONFIG["stable_diffusion_model"], CONFIG["device"])
#     dataset, num_images, embeddings, num_classes = prepare_data(models, CONFIG["max_images"], CONFIG["device"])

#     wandb.init(project=CONFIG["wandb_project_name"], config=CONFIG)
#     accuracy_table = wandb.Table(columns=["Timestep", "Accuracy"])

#     timesteps_to_eval = range(1, CONFIG["max_timesteps"] + 1)
#     outer_pbar = tqdm(timesteps_to_eval, desc="Evaluating Timesteps")

#     for t_fixed in outer_pbar:
#         accuracy = evaluate_timestep(
#             t_fixed, dataset, num_images, num_classes, models, embeddings, CONFIG["device"]
#         )
        
#         wandb.log({"timestep": t_fixed, "accuracy": accuracy})
#         accuracy_table.add_data(t_fixed, accuracy)
#         outer_pbar.set_postfix({"accuracy": f"{accuracy:.2f}%"})

#     wandb.log({"Accuracy_vs_Timestep_Table": accuracy_table})
#     wandb.finish()

# if __name__ == "__main__":
#     main()