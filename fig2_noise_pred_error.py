# 직접 추가한 스크립트
# 기능: 두 프롬프트(Samoyed dog, Great Pyrenees dog)에 대한 노이즈 예측 에러 비교
# 노이즈 종류에 따라 예측 오류에 큰 차이가 있지만, 두 프롬프트에 대한 노이즈 예측 에러의 상대적 차이는 일관성이 있음
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# 1. 환경 설정 및 모델 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "stabilityai/stable-diffusion-2-1-base"

# 스케줄러를 DDIMScheduler로 설정하여 모든 타임스텝에 접근 용이하게 함
scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = StableDiffusionPipeline.from_pretrained(model_id, scheduler=scheduler, torch_dtype=torch.float16)
pipe = pipe.to(device)

vae = pipe.vae
tokenizer = pipe.tokenizer
text_encoder = pipe.text_encoder
unet = pipe.unet

# 2. 이미지 및 프롬프트 준비
# 이미지 다운로드: !wget https://static.scientificamerican.com/sciam/cache/file/D0232E5E-4521-4429-8395CB1774A21759_source.jpg -O great_pyrenees.jpg
image_path = "great_pyrenees.jpg" 
input_image = Image.open(image_path).convert("RGB").resize((512, 512))

# 이미지 전처리
transform = T.Compose([
    T.ToTensor(),
    T.Normalize([0.5], [0.5]),
])
image_tensor = transform(input_image).unsqueeze(0).to(device, dtype=torch.float16)

# VAE를 사용하여 이미지를 잠재 공간으로 인코딩
with torch.no_grad():
    latents = vae.encode(image_tensor).latent_dist.sample() * vae.config.scaling_factor

# 텍스트 프롬프트 준비
prompts = ["a photo of a Samoyed dog", "a photo of a Great Pyrenees dog"]
with torch.no_grad():
    text_inputs = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    text_embeddings = text_encoder(text_inputs.input_ids.to(device))[0]

# 3. 고정 노이즈 생성
# Figure 2의 subplot 하나를 재현하기 위해 노이즈를 고정
torch.manual_seed(42) # 재현성을 위해 시드 고정
noise = torch.randn_like(latents)

# 4. 오차 계산 루프
errors = {prompt: [] for prompt in prompts}
timesteps = torch.arange(1, 1000) # 1부터 999까지의 타임스텝

for t_val in tqdm(timesteps):
    t = torch.tensor([t_val], device=device)
    
    # scheduler.add_noise()를 사용하여 x_t 생성
    noisy_latents = scheduler.add_noise(latents, noise, t)

    for i, prompt in enumerate(prompts):
        with torch.no_grad():
            # U-Net을 통해 노이즈 예측
            noise_pred = unet(noisy_latents, t, encoder_hidden_states=text_embeddings[i].unsqueeze(0)).sample

        # 실제 노이즈와 예측된 노이즈 간의 오차 계산 (Squared L2 norm)
        # MSELoss는 평균을 구하므로, 요소 개수를 곱해 sum of squared errors를 구함
        error = torch.nn.functional.mse_loss(noise_pred, noise, reduction='sum')
        errors[prompt].append(error.item())

# 5. 시각화
plt.figure(figsize=(10, 6))
plt.plot(timesteps.numpy(), errors[prompts[0]], label="Samoyed")
plt.plot(timesteps.numpy(), errors[prompts[1]], label="Great Pyrenees")
plt.xlabel("Timestep t")
plt.ylabel("Error: ||ε - ε_θ(x_t, c)||^2")
plt.title("Reproduction of Figure 2 (one subplot)")
plt.legend()
plt.grid(True)
plt.show()