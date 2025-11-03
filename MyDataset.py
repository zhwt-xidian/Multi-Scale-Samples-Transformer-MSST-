import torch
from torch.utils.data import Dataset

import numpy as np

# 测试用
from utils import read_split_data, load_data
from torchvision import transforms

class MyDataset(Dataset):
    
    def __init__(self, data: list, index: list, images_class: list, transform=None):
        
        super(MyDataset, self).__init__()
        self.data = data
        self.image_class = images_class
        self.index = index
        self.transform = transform
        
    def __len__(self):
        # return len(self.image_path)
        return len(self.image_class)
    
    def __getitem__(self, item):
        
        label = self.image_class[item]
        img = self.data[label][self.index[item]]
        
        if self.transform is not None:
            img = self.transform(img.astype(np.float32))
            
        return img, label
    
    # 自定义batch
    @staticmethod
    def collate_fn(batch):

        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim=0)
        labels = torch.as_tensor(labels)
        
        return images, labels

if __name__ == "__main__":
    
    root = './Dataset/Data/'
    
    data = load_data(root)
    
    # train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(root, plot=True)
    train_images_index, train_images_label, val_images_index, val_images_label = read_split_data(root, plot=True)
    
    # demo = np.load(train_images_path[0])[0]
    
    # transform字典
    data_transform = {
        "train": transforms.Compose([transforms.ToTensor()]),
        "val": transforms.Compose([transforms.ToTensor(),])
        }
    
    train_data_set = MyDataset(data=data,
                                index=train_images_index,
                                images_class=train_images_label,
                                transform=data_transform["train"])

    val_data_set = MyDataset(data=data,
                             index=val_images_index,
                             images_class=val_images_label,
                             transform=data_transform["val"])
    
    train_num = len(train_data_set)
    val_num = len(val_data_set)
    
    dataloader = torch.utils.data.DataLoader(
        train_data_set,
        batch_size = 16,
        shuffle=True,
        num_workers=2
    )
    
    for i, data in enumerate(dataloader):
        print(i)
        print(data[0].shape)