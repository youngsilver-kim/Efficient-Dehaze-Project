import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class UnsupervisedDehazeDataset(Dataset):
    def __init__(self, root_dir, image_size=256, phase='train'):
        self.root_dir = root_dir
        self.phase = phase
        self.image_size = image_size
        
        self.hazy_dir = os.path.join(root_dir, phase, 'hazy')
        self.clear_dir = os.path.join(root_dir, phase, 'clear')
        
        # Hazy 이미지 목록을 기준으로 잡습니다.
        self.hazy_files = sorted(os.listdir(self.hazy_dir))
        
        if phase == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor()
            ])

    def __len__(self):
        return len(self.hazy_files)

    def __getitem__(self, idx):
        hazy_name = self.hazy_files[idx]
        
        # 🌟 RESIDE 데이터셋의 N:1 매칭 해결 기믹
        # 예: hazy_name이 "1423_3.png" 이면, clear_name은 "1423.png" 이어야 함.
        if "_" in hazy_name:
            clear_name = hazy_name.split("_")[0] + ".png"
        else:
            clear_name = hazy_name # 이름이 똑같은 테스트셋(SOTS)을 위한 예외처리
            
        hazy_path = os.path.join(self.hazy_dir, hazy_name)
        clear_path = os.path.join(self.clear_dir, clear_name)
        
        # 만약 .png가 아니라 .jpg인 경우를 위한 방어 코드
        if not os.path.exists(clear_path):
            clear_path = clear_path.replace(".png", ".jpg")
            
        hazy_img = Image.open(hazy_path).convert('RGB')
        clear_img = Image.open(clear_path).convert('RGB')
        
        hazy_tensor = self.transform(hazy_img)
        clear_tensor = self.transform(clear_img)
        
        return {"A": hazy_tensor, "B": clear_tensor}