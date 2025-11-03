import os
import math
import random
import json
from xml.dom import minidom
import collections

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import signal
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from xml.dom import minidom

def normalize(in_tensor):
    
    tensor_mean = in_tensor.mean()
    tensor_std = in_tensor.std()
    
    out_tensor = (in_tensor - tensor_mean) / tensor_std
    
    return out_tensor


def transformer_normalize(in_tensor):
    tensor_mean = in_tensor.mean(dim=(1, 2, 3), keepdim=True)
    tensor_std = in_tensor.std(dim=(1, 2, 3), keepdim=True)

    out_tensor = (in_tensor - tensor_mean) / tensor_std

    return out_tensor

def read_split_data(root: str, seed: int = 0, plot: bool = False):
    
    random.seed(seed)
    assert os.path.exists(root), "数据集路径 {} 不存在".format(root)
    
    class_num, each_class_num, each_class_train_num, each_class_val_num = parse_json(root, True)
    
    file_list = []  # 建立文件名列表
    for i in range(1, class_num+1):
        file_list.append(root + '/' + 'class_' + str(i) + '.npy')
    
    train_images_index = []
    train_images_label = []
    val_images_index = []
    val_images_label = []
    
    for i in range(class_num):
        
        current_class_num = each_class_num[i]
        
        temp_list = [i for i in range(current_class_num)]
        
        val_index = random.sample(temp_list, k=each_class_val_num[i])
    
        for index in range(current_class_num):
            if index in val_index:
                # val_images_path.append(file_list[i])
                val_images_index.append(index)
                val_images_label.append(i)
            else:
                # train_images_path.append(file_list[i])
                train_images_index.append(index)
                train_images_label.append(i)
                
    if plot:
        
        data_class = []
        for i in range(class_num):
            info = 'class_' + str(i+1)
            data_class.append(info)
        
        plt.bar(range(len(data_class)), each_class_num, align='center')
        plt.xticks(range(len(data_class)), data_class)
        for i, v in enumerate(each_class_num):
            plt.text(x=i, y= v + 5, s=str(v), ha='center')
        plt.xlabel('image class')
        plt.ylabel('number of images')
        plt.title('class distribution')
        plt.show()
        
    return train_images_index, train_images_label, val_images_index, val_images_label


def parse_json(root: str, show = True):
    
    assert os.path.exists(root), "json文件路径 {} 不存在".format(root)
    
    root = root + 'class_info.json'
    
    with open(root,'r') as load_f:
        class_info = json.load(load_f)
    
    if(show):
        print("当前使用数据集共有{}类数据".format(len(class_info)))
    
    index = 0
    each_class_num = []
    each_class_train_num = []
    each_class_val_num = []
    
    for every_class_info in class_info.values():
        
        # 剔除0
        index = index + 1
        
        if(show):
            print("第{}类共有".format(index) + str(every_class_info["All"]) + '个数据块' + '\t' 
                + '参与训练的数据块共有' + str(every_class_info["Train"]) + '个 ' + '\t' + '参与测试的数据块共有' + str(every_class_info["Val"]) + '个')
        
        each_class_num.append(every_class_info["All"])
        each_class_train_num.append(every_class_info["Train"])
        each_class_val_num.append(every_class_info["Val"])

        # 不剔除0
        # index = index + 1
    
    return len(class_info), each_class_num, each_class_train_num, each_class_val_num

def load_data(root):
    
    class_num, each_class_num, each_class_train_num, each_class_val_num = parse_json(root)
    
    file_list = []  # 建立文件名列表
    for i in range(1, class_num+1):
        file_list.append(root + '/' + 'class_' + str(i) + '.npy')
        
    data = []
    
    for i in range(class_num):
        temp = np.load(file_list[i])
        data.append(temp)
        
    return data


def image_Gaussian_conv(input_img):
    
    "预卷积运算，使用3*3高斯卷积"

    kernal = np.array([[0.05,0.1,0.05],[0.1,0.4,0.1],[0.05,0.1,0.05]])  #3*3 Gaussian filter

    res = np.zeros_like(input_img)
    a,b,c = input_img.shape

    print("开始高斯滤波")
    
    bar = tqdm([i for i in range(c)])
    
    for step, index in enumerate(bar):
        
        temp = input_img[:, :, index]
        temp_conv = signal.convolve2d(temp, kernal, mode='same')
        res[:, :, index] = temp_conv

        bar.desc = "正在对第{}/{}层进行滤波".format(index + 1, c)
        
    print("滤波结束")

    return res
    
def ClassficationResultFilterd(predict_result, win_size = 3):
    
    result = predict_result.copy()

    a = predict_result.shape[0]
    b = predict_result.shape[1]

    side_size = int((win_size - 1) / 2)
    
    bar = tqdm([i for i in range(a - side_size * 2)])

    # for i in range(a - side_size * 2):
    for step, i in enumerate(bar):
        for j in range(b - side_size * 2):

            if(predict_result[i + side_size, j + side_size] == 0):
                
                pass

            else:
                
                judge_area = predict_result[i : i + win_size, j : j + win_size]
                judge_area = np.reshape(judge_area, (1, -1))[0]
                counter_dict = dict(collections.Counter(judge_area))
                mode = max(counter_dict, key = counter_dict.get)

                if(mode == 0):
                    mode = predict_result[i + side_size, j + side_size]

                result[i + side_size, j + side_size] = mode
                
        bar.desc = "滤波进度{}/{}".format(i + 1, a - side_size * 2)

    return result

def count_params(network):
    return np.sum(np.prod(p.size()) for p in network.parameters())

def gabor_fn(kernel_size, channel_in, channel_out, sigma, theta, Lambda, psi, gamma):
    sigma_x = sigma
    sigma_y = sigma.float() / gamma

    nstds = 3
    xmax = kernel_size // 2
    ymax = kernel_size // 2
    xmin = -xmax
    ymin = -ymax
    ksize = xmax - xmin + 1
    y_0 = torch.arange(ymin, ymax+1).to('cuda:0')
    y = y_0.view(1, -1).repeat(channel_out, channel_in, ksize, 1).float().to('cuda:0')
    x_0 = torch.arange(xmin, xmax+1).to('cuda:0')
    x = x_0.view(-1, 1).repeat(channel_out, channel_in, 1, ksize).float().to('cuda:0')

    x_theta = x * torch.cos(theta.view(-1, 1, 1, 1)) + y * torch.sin(theta.view(-1, 1, 1, 1)).to('cuda:0')
    y_theta = -x * torch.sin(theta.view(-1, 1, 1, 1)) + y * torch.cos(theta.view(-1, 1, 1, 1)).to('cuda:0')

    gb = torch.exp(-.5 * (x_theta ** 2 / sigma_x.view(-1, 1, 1, 1) ** 2 + y_theta ** 2 / sigma_y.view(-1, 1, 1, 1) ** 2)) \
         * torch.cos(2 * math.pi / Lambda.view(-1, 1, 1, 1) * x_theta + psi.view(-1, 1, 1, 1)).to('cuda:0')

    return gb

class GaborConv2d(nn.Module):
    
    def __init__(self, channel_in, channel_out, kernel_size, stride=1, padding=0):
        
        super(GaborConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.stride = stride
        self.padding = padding

        self.Lambda = nn.Parameter(torch.rand(channel_out), requires_grad=True)
        self.theta = nn.Parameter(torch.randn(channel_out) * 1.0, requires_grad=True)
        self.psi = nn.Parameter(torch.randn(channel_out) * 0.02, requires_grad=True)
        self.sigma = nn.Parameter(torch.randn(channel_out) * 1.0, requires_grad=True)
        self.gamma = nn.Parameter(torch.randn(channel_out) * 0.0, requires_grad=True)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        theta = self.sigmoid(self.theta) * math.pi * 2.0
        gamma = 1.0 + (self.gamma * 0.5)
        sigma = 0.1 + (self.sigmoid(self.sigma) * 0.4)
        Lambda = 0.001 + (self.sigmoid(self.Lambda) * 0.999)
        psi = self.psi

        kernel = gabor_fn(self.kernel_size, self.channel_in, self.channel_out, sigma, theta, Lambda, psi, gamma)
        kernel = kernel.float()

        out = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)

        return out
    
def setup_seed(seed):
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def plot_confusion_matrix(confusion_matrix):
    
    sns.set()
    f,ax=plt.subplots()
    # sns.heatmap(confusion_matrix,annot=True,ax=ax)
    sns.heatmap(confusion_matrix, square=True, cmap='coolwarm')
    ax.set_title('confusion matrix')
    ax.set_xlabel('predict')
    ax.set_ylabel('true')
    plt.show()
    
def average_accuracy_score(label, predict):
    
    cur_confusion_matrix = confusion_matrix(label, predict)
    num_each_class = np.sum(cur_confusion_matrix, 1)
    num_each_class_correct = np.diag(cur_confusion_matrix)
    sum_correct_each_class = np.sum(np.diag(num_each_class_correct / num_each_class))
    
    return sum_correct_each_class / cur_confusion_matrix.shape[0]
    
if __name__ == "__main__":
    
    # read_split_data('Dataset/Data/', plot=True)
    # parse_xml('Dataset/Data/')
    read_split_data('./Dataset/Data/', plot=True)
    # parse_json('./Dataset/Data/class_info.json')