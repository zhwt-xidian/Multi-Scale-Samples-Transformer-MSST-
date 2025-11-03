import numpy as np
import os
import random
import scipy.io as scio
import json
import h5py

from utils import image_Gaussian_conv, normalize

from config import label_path_dict, data_path_dict, parse

# 随机种子
# np.random.seed(47)

global_config = parse.parse_args()

label_path = label_path_dict[global_config.datasetName]
data_path = data_path_dict[global_config.datasetName]

# 文件保存管理
if(os.path.exists('./Dataset/Data/')):
    
    ls = os.listdir('./Dataset/Data/')
    for i in ls:
        
        os.remove('./Dataset/Data/' + i)
    
    base_path = str('./Dataset/Data/')
    
else:
    os.makedirs('./Dataset/Data/')
    base_path = str('./Dataset/Data/')
    
# label读取
data_label = scio.loadmat(label_path)
data_label = data_label[list(data_label.keys())[3]]
print('空间大小为：', data_label.shape)

# data读取
try:
    data_set = scio.loadmat(data_path)
    data_set = data_set[list(data_set.keys())[3]]
except:
    data_set = h5py.File(data_path, 'r')
    data_set = np.transpose(data_set[list(data_set.keys())[0]])
    
# 数据预处理
if(global_config.gaussian_filtering_enable):
    
    print('数据预处理开始，使用高斯滤波')
    data_set = image_Gaussian_conv(data_set)
    data_set = normalize(data_set)

else:
    
    print('数据预处理开始，不使用高斯滤波')  
    data_set = normalize(data_set)

print('数据预处理结束')
print("原始数据大小：", np.shape(data_set))
    
# 剔除零类
label_unique = np.unique(data_label)
class_num = len(label_unique) - 1
print('数据集一共包含{}类数据（不包含零类）'.format(class_num))

# 准备数据采样区域
if(global_config.dataprepare_mode == 1):
    padding_size = int((global_config.sample_win_size - 1) / 2)
    data_choose_area = data_label
    data_set = np.pad(data_set, ((padding_size, padding_size), (padding_size, padding_size), (0, 0)), 'constant', constant_values=global_config.padding_mode)
    print('全图取样，取样区域大小为{}'.format(data_label.shape))
    
else:
    apart_size = global_config.sample_win_size
    data_choose_area = np.zeros([data_label.shape[0]-apart_size+1, data_label.shape[1]-apart_size+1])
    data_choose_area = data_label[int((apart_size - 1) / 2) : (data_choose_area.shape[0]) + int((apart_size - 1) / 2), int((apart_size - 1) / 2) : (data_choose_area.shape[1]) + int((apart_size - 1) / 2)]
    print('非全图取样，取样区域大小为{}'.format(data_choose_area.shape))
    
# json初始化
data_info = {}

hou18_train_count = [100, 500, 100, 500, 100, 100, 50, 500, 500, 500, 500, 100, 500, 100, 100, 500, 50, 100, 100, 100]
hou18_test_count = [int(x / 2) for x in hou18_train_count]

# 不含0类
for class_flag in range(1, class_num + 1):
    apart_size = global_config.sample_win_size
    data_package = []
    temp_index = np.where(data_choose_area == class_flag)
    class_num = int(len(temp_index[0]))
    
    # 等比取样
    if global_config.sampling_mode == 0:
        class_train_num = int(global_config.train_data_rate * class_num)
        class_val_num = int(global_config.val_data_rate * class_num)
        
        apart_num = class_train_num + class_val_num
    
    # 等值取样
    elif global_config.sampling_mode == 1:    
        class_train_num = global_config.sampling_num[0]
        class_val_num = global_config.sampling_num[1]
        
        apart_num = class_train_num + class_val_num
        
        while apart_num > class_num:
            
            class_train_num = int(class_train_num / 2)
            class_val_num = int(class_val_num / 2)
            
            apart_num = class_train_num + class_val_num

    # 自定义
    else:
        if global_config.datasetName == 'Hous18':
            class_train_num = hou18_train_count[class_flag-1]
            class_val_num = hou18_test_count[class_flag-1]
            apart_num = class_train_num + class_val_num
        else:
            print(f'Dataset {global_config.datasetName} does not support custom sampling')
            exit(-1)
        
    print('第{}类取了{}个点'.format(class_flag, apart_num))
    
    data_info['class_{}'.format(class_flag)] = { 'All' : apart_num, 'Train' : class_train_num, 'Val' : class_val_num }
    
    temp_list = [i for i in range(len(temp_index[0]))]
    apart_index = random.sample(temp_list, apart_num)
    
    for i in apart_index:
        
        temp_pic = temp_pic = data_set[temp_index[0][i]:temp_index[0][i]+apart_size,temp_index[1][i]:temp_index[1][i]+apart_size,0:data_set.shape[2]]
        
        # 再次标准化
        temp_pic = normalize(temp_pic)
        
        data_package.append(temp_pic)
        
    file_name = global_config.data_save_path + 'class_{}.npy'.format(str(class_flag))
    data_package = np.array(data_package)
    np.save(file_name, data_package)
    
with open(global_config.data_save_path + 'class_info.json', 'w') as f:
    json.dump(data_info, f)
    
print('数据集准备结束')
