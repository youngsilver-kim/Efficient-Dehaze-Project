import os
import shutil
import glob

def main():
    # 현재 위치: Efficient-Dehaze-Project/scripts/
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 목적지: Efficient-Dehaze-Project/data/
    target_base = os.path.abspath(os.path.join(current_dir, "..", "data"))
    
    # 출발지: 옆 동네 폴더인 UPD-Dehaze/data/ 경로 자동 계산
    src_base = os.path.abspath(os.path.join(current_dir, "..", "..", "UPD-Dehaze", "data"))
    
    # 만약 경로가 다를 경우를 대비한 홈 디렉토리 기준 예외 처리
    if not os.path.exists(src_base):
        src_base = os.path.expanduser("~/UPD-Dehaze/data")
        
    print("=" * 60)
    print(f"📦 기존 [UPD-Dehaze/data] 폴더에서 데이터를 연동합니다.")
    print(f"▶ 소스 경로: {src_base}")
    print("=" * 60)
    
    if not os.path.exists(src_base):
        print("❌ UPD-Dehaze/data 폴더를 자동으로 찾지 못했습니다.")
        print("주피터 화면을 보시고 실제 UPD-Dehaze/data의 절대 경로를")
        print("스크립트 내부 'src_base' 변수에 직접 적어주세요!")
        return

    # 새 프로젝트 구조에 맞는 폴더 생성
    paths = ["train/hazy", "train/clear", "test/hazy", "test/clear"]
    for p in paths:
        os.makedirs(os.path.join(target_base, p), exist_ok=True)

    # 1. Train 데이터 연동 (trainA -> train/hazy, trainB -> train/clear)
    src_train_a = os.path.join(src_base, "trainA")
    src_train_b = os.path.join(src_base, "trainB")
    
    if os.path.exists(src_train_a):
        files = glob.glob(os.path.join(src_train_a, "*"))
        print(f"-> trainA (Hazy) 이미지 {len(files)}개 복사 중...")
        for f in files:
            shutil.copy(f, os.path.join(target_base, "train", "hazy", os.path.basename(f)))
            
    if os.path.exists(src_train_b):
        files = glob.glob(os.path.join(src_train_b, "*"))
        print(f"-> trainB (Clear) 이미지 {len(files)}개 복사 중...")
        for f in files:
            shutil.copy(f, os.path.join(target_base, "train", "clear", os.path.basename(f)))

    # 2. Test 데이터 연동 (test_hazy -> test/hazy)
    src_test_hazy = os.path.join(src_base, "test_hazy")
    if os.path.exists(src_test_hazy):
        files = glob.glob(os.path.join(src_test_hazy, "*"))
        print(f"-> test_hazy 이미지 {len(files)}개 복사 중...")
        for f in files:
            shutil.copy(f, os.path.join(target_base, "test", "hazy", os.path.basename(f)))

    # 3. Test Clear 데이터 연동 (SOTS 폴더 내부 자동 검색)
    src_sots = os.path.join(src_base, "SOTS")
    found_clear = False
    if os.path.exists(src_sots):
        for root, dirs, _ in os.walk(src_sots):
            for d in dirs:
                if d.lower() in ["clear", "gt", "ground_truth"]:
                    clear_dir = os.path.join(root, d)
                    files = glob.glob(os.path.join(clear_dir, "*"))
                    if len(files) > 0:
                        print(f"-> SOTS/{d} 폴더에서 Test Clear 이미지 {len(files)}개 발견! 복사 중...")
                        for f in files:
                            shutil.copy(f, os.path.join(target_base, "test", "clear", os.path.basename(f)))
                        found_clear = True
                        break
            if found_clear: break

    print("\n✅ 기존 데이터셋 매핑 및 복사 대성공!")
    print("이제 진짜 가지고 계신 데이터로 학습을 돌릴 수 있습니다.")

if __name__ == "__main__":
    main()