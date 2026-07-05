import random, shutil
from pathlib import Path

def split_folders(src, dst, train_ratio=0.8, seed=42):
    src, dst = Path(src), Path(dst)
    random.seed(seed)
    for cls in src.iterdir():
        if not cls.is_dir(): continue
        images = list(cls.glob('*.*'))
        random.shuffle(images)
        split = int(len(images) * train_ratio)
        for img in images[:split]:
            (dst / 'train' / cls.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst / 'train' / cls.name / img.name)
        for img in images[split:]:
            (dst / 'val' / cls.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst / 'val' / cls.name / img.name)
        print(f'{cls.name}: train {len(images[:split])}, val {len(images[split:])}')

split_folders( r"D:\Rao\data\work\database\opencv\fruits\fruits", 
              r"D:\Rao\data\work\database\opencv\fruits\fruit_split", train_ratio=0.8)