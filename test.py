import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


data_path = r"D:\Rao\data\work\database\opencv\fruits\fruits"

#切分比例
train_rate = 0.8
val_rate = 0.1
test_rate = 0.1

class ImgDataset(Dataset):
    def __init__(self, path, split, transform= None):
        self.path= path


#增强函数
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),              #随机裁剪+缩放
    transforms.RandomHorizontalFlip(0.5),           #随机裁剪+缩放
    transforms.RandomRotation(degrees=30),          #随机选择±30度
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),     #随机调整亮度、对比度、饱和度、色调
    transforms.GaussianBlur(5),                     #随机模拟模糊失焦
    transforms.ToTensor(),                          #张量化
    transforms.Normalize(mean=[0.485, 0.456, 0.406], #归一化，使用ImageNet统计参数
                          std=[0.229, 0.224, 0.225])

])

transform_val = transforms.Compose([
    transforms.Resize(224),                          #等比缩放,短边为224
    transforms.CenterCrop(224),                      #中心裁剪224x224
    transforms.ToTensor(),                           #张量化
    transforms.Normalize(mean=[0.485, 0.456, 0.406], #归一化，使用ImageNet统计参数
                          std=[0.229, 0.224, 0.225])

])

#载入数据
train_dataset = datasets.ImageFolder(r"D:\Rao\data\work\database\opencv\fruits\fruit_split\train",
                                      transform= transform_train)
val_dataset = datasets.ImageFolder(r"D:\Rao\data\work\database\opencv\fruits\fruit_split\val",
                                    transform= transform_val)

if __name__ == '__main__':
    #数据加载
    train_loader = DataLoader(train_dataset, batch_size= 64, shuffle= True, num_workers= 0)
    val_loader = DataLoader(val_dataset, batch_size= 64, shuffle= False, num_workers= 0)

    print(len(train_dataset))

    # for idx, (img, label) in enumerate(train_loader):
    #     if idx == 0:
    #         print(label)
    #         break