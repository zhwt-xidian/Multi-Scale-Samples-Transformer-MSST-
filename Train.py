
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

# 进度条类
from tqdm import tqdm
# from alive_progress import alive_bar
import matplotlib.pyplot as plt

# 自定义类与函数
from MyDataset import MyDataset
from utils import read_split_data, load_data

# 加载模型
from ViT_Lib import MSST, MSSTnorm

# 加载配置
from config import parse, label_path_dict, data_path_dict
import pickle

global_config = parse.parse_args()
torch.cuda.set_device(0)
root = global_config.data_save_path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("正在使用 {}".format(device))

current_data = load_data(root)

number_classes = len(current_data)

train_images_index, train_images_label, val_images_index, val_images_label = read_split_data(root)

# transfor字典(方便切换训练集与测试集)
data_trainform = {
    "train": transforms.Compose([transforms.ToTensor()]),
    "val":   transforms.Compose([transforms.ToTensor()]),
}

# 训练集
train_set = MyDataset(data=current_data,
                      index=train_images_index,
                      images_class=train_images_label,
                      transform=data_trainform["train"])

# 验证集
val_set = MyDataset(data=current_data,
                    index=val_images_index,
                    images_class=val_images_label,
                    transform=data_trainform["val"])

with open('val_set.pkl', 'wb') as f:
    pickle.dump(val_set, f)

train_num = len(train_set)
val_num = len(val_set)

batch_size = global_config.batch_size

train_loader = torch.utils.data.DataLoader(
    train_set,
    batch_size = batch_size,
    shuffle = True,
    num_workers = 0,
    collate_fn = train_set.collate_fn,
)

val_loader = torch.utils.data.DataLoader(
    val_set,
    batch_size = batch_size,
    shuffle = True,
    num_workers = 0,
    collate_fn = train_set.collate_fn,  
)

print("训练集数量 {} ，验证集数量 {} ".format(train_num,val_num))

net = MSSTnorm(in_channels=50, num_classes=20, num_heads=1, seq_num=5, embed_dim=50)

net.to(device)

loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.0001)

epochs = global_config.epochs
save_path = global_config.model_save_path
best_acc = 0.0

train_steps = len(train_loader)

loss_info = []
train_acc_info = []
val_acc_info = []

if __name__ == "__main__":

    for epoch in range(epochs):
        # 训练
        net.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, colour='red')
        
        train_acc = 0.0
        
        start = time.time()
        
        for step, data in enumerate(train_bar):
            
            images, labels = data

            optimizer.zero_grad()
            outputs = net(images.to(device))

            end = time.time()

            train_predict = torch.max(outputs, dim=1)[1]
            train_acc += torch.eq(train_predict, labels.to(device)).sum().item()

            loss = loss_function(outputs, labels.to(device))
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            train_bar.desc = "train epoch[{}/{}] loss:{:.6f} time:{:.4f}".format(epoch + 1, epochs, loss, end - start)

        train_acc = train_acc / train_num

        # 验证
        net.eval()
        val_acc = 0.0
        with torch.no_grad():

            val_bar = tqdm(val_loader, colour='blue')

            for val_data in val_bar:
                val_images, val_labels = val_data
                outputs = net(val_images.to(device))

                val_predict = torch.max(outputs, dim=1)[1]
                val_acc += torch.eq(val_predict, val_labels.to(device)).sum().item()

        val_acc = val_acc / val_num

        loss_info.append(float(running_loss / train_steps))
        val_acc_info.append(float(val_acc))
        train_acc_info.append(float(train_acc))

        print('[epoch %d] train_loss: %.3f train_accuracy: %.3f val_accuracy: %.3f' % (epoch + 1, running_loss / train_steps, train_acc, val_acc))

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(net.state_dict(), save_path)

        # 打开训练监控界面
        if global_config.train_monitor:
            plt.cla()
            plt.subplot(121)
            plt.plot(loss_info)
            plt.ylim(0, 3)
            plt.xlabel("epoch")
            plt.ylabel("loss")
            plt.title("Train Loss, epoch : {}, loss={:4f}".format(epoch + 1, loss_info[-1]))
            plt.subplot(122)
            plt.plot(train_acc_info, label='Train acc')
            plt.plot(val_acc_info, label='Val acc')
            plt.ylim(0, 1)
            plt.xlabel("epoch")
            plt.ylabel("acc")
            plt.title("Acc, epoch : {}, train acc={:4f}, val acc={:4f}".format(epoch + 1, train_acc_info[-1], val_acc_info[-1]))
            plt.legend(loc='upper left')
            plt.pause(0.1)

    print('训练结束')
