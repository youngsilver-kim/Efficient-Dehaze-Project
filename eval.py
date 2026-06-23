import argparse
import torch
from torch.utils.data import DataLoader
from dataset import UnsupervisedDehazeDataset
from models.dynapool_restormer import EfficientDehazeTransformer
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import numpy as np

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset = UnsupervisedDehazeDataset(root_dir=args.data_dir, image_size=args.image_size, phase='test')
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False) # 평가는 batch 1 권장
    
    model = EfficientDehazeTransformer(dim=64, keep_ratio=args.keep_ratio).to(device)
# strict=False를 넣어주면 불필요한 연산량 측정용 데이터(total_ops 등)는 쿨하게 무시하고 
# 진짜 안개 제거에 필요한 가중치만 쏙쏙 골라서 로드합니다!
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    total_psnr = 0.0
    total_ssim = 0.0
    
    print("평가를 시작합니다...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            hazy = batch["A"].to(device)
            clean = batch["B"]
            
            pred = model(hazy).cpu()
            
            # Tensor를 Numpy 이미지로 변환 후 0~255 스케일링
            pred_np = pred.squeeze(0).permute(1, 2, 0).numpy()
            pred_np = np.clip(pred_np, 0, 1)
            
            clean_np = clean.squeeze(0).permute(1, 2, 0).numpy()
            clean_np = np.clip(clean_np, 0, 1)
            
            # 지표 계산
            val_psnr = psnr(clean_np, pred_np, data_range=1.0)
            val_ssim = ssim(clean_np, pred_np, data_range=1.0, channel_axis=-1)
            
            total_psnr += val_psnr
            total_ssim += val_ssim
            
    avg_psnr = total_psnr / len(dataloader)
    avg_ssim = total_ssim / len(dataloader)
    
    print(f"\n=== 평가 결과 (Keep Ratio: {args.keep_ratio}) ===")
    print(f"Average PSNR: {avg_psnr:.4f} dB")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print("=========================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--weights", type=str, required=True, help="학습된 모델 파일 경로 (예: ./checkpoints/efficient_dehaze_latest.pth)")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--keep_ratio", type=float, default=0.5)
    args = parser.parse_args()
    evaluate(args)