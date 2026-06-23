import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import UnsupervisedDehazeDataset
from models.dynapool_restormer import EfficientDehazeTransformer
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import csv
import torchvision.utils as vutils
from thop import profile

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 폴더 자동 생성
    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)
    
    # 데이터셋 바인딩
    dataset = UnsupervisedDehazeDataset(root_dir=args.data_dir, image_size=args.image_size, phase='train')
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    
    # 모델 생성
    model = EfficientDehazeTransformer(dim=64, keep_ratio=args.keep_ratio).to(device)
    
    # [논문용] FLOPs 및 Parameters 측정
    dummy_input = torch.randn(1, 3, args.image_size, args.image_size).to(device)
    macs, params = profile(model, inputs=(dummy_input, ), verbose=False)
    print(f"\n=============================================")
    print(f"Token Keep Ratio: {args.keep_ratio * 100}%")
    print(f"Model Params: {params / 1e6:.2f} M")
    print(f"Model FLOPs:  {macs / 1e9:.2f} G")
    print(f"=============================================\n")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.L1Loss()
    
    loss_history = []
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in progress_bar:
            hazy = batch["A"].to(device)
            clean = batch["B"].to(device)
            
            optimizer.zero_grad()
            pred_clean = model(hazy)
            
            loss = criterion(pred_clean, clean)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
            
        avg_epoch_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_epoch_loss)
        
        # 10에폭마다 결과 저장
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            torch.save(model.state_dict(), f"./checkpoints/efficient_dehaze_epoch_{epoch+1}.pth")
            with torch.no_grad():
                sample_imgs = torch.cat([hazy[:4], clean[:4], pred_clean[:4]], dim=0)
                vutils.save_image(sample_imgs, f"./results/epoch_{epoch+1}_samples.png", nrow=4, normalize=True)

    # 학습 종료 후 처리
    print("\n학습 완료. 논문용 결과 그래프 및 CSV를 생성합니다.")
    torch.save(model.state_dict(), "./checkpoints/efficient_dehaze_latest.pth")
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), loss_history, marker='o', markersize=3, label='Training Loss', color='r')
    plt.xlabel('Epochs')
    plt.ylabel('L1 Loss')
    plt.title('Training Loss Curve')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("./logs/loss_curve.png", dpi=300)
    plt.close()
    
    with open("./logs/training_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Average Loss", "FLOPs(G)", "Params(M)"])
        for i, loss in enumerate(loss_history):
            if i == 0:
                writer.writerow([i + 1, loss, f"{macs / 1e9:.2f}", f"{params / 1e6:.2f}"])
            else:
                writer.writerow([i + 1, loss, "", ""])
                
    print("모든 파일 저장 완료! ./logs 와 ./results 폴더를 확인하세요.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data") # 데이터셋 경로
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--keep_ratio", type=float, default=0.5) # 토큰 유지 비율 (이걸 조절하며 Ablation Study 진행)
    args = parser.parse_args()
    train(args)