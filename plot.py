import numpy as np
import scipy.io as scio
import matplotlib.pyplot as plt

color_map_1 = {
    0 : [0, 0, 0],
    1 : [192, 192, 192],
    2 : [0, 255, 0],
    3 : [0, 255, 255],
    4 : [0, 128, 0],
    5 : [255, 0, 255],
    6 : [165, 82, 41],
    7 : [128, 0, 128],
    8 : [255, 0, 0],
    9 : [255, 255, 0]
}


color_map_2 = {
    0 : [0, 0, 0],
    1 : [219, 165, 0],
    2 : [0, 0, 255],
    3 : [255, 109, 0],
    4 : [0, 255, 255],
    5 : [255, 127, 255],
    6 : [209, 209, 209],
    7 : [31, 127, 213],
    8 : [255, 0, 0],
    9 : [171, 219, 85],
    10: [61, 7, 75],
    11: [127, 0, 0],
    12: [75, 127, 176],
    13: [86, 255, 85],
    14: [128, 73, 85],
    15: [127, 255, 181],
    16: [255, 255, 0]
}

color_map_3 = {
    0 : [0 , 0, 0],
    1 : [255, 0, 0],
    2 : [255, 255, 255],
    3 : [176, 48, 96],
    4 : [255, 255, 0],
    5 : [255, 127, 80],
    6 : [0, 255, 0],
    7 : [0, 205, 0],
    8 : [0, 139, 0],
    9 : [127, 255, 212],
    10 : [160, 32, 240],
    11 : [126, 191, 216],
    12 : [0, 0, 255],
    13 : [0, 0, 139],
    14 : [218, 112, 214],
    15 : [160, 82, 45],
    16 : [0, 255, 255],
    17 : [255, 165, 0],
    18 : [127, 255, 0],
    19 : [139, 139, 0],
    20 : [0, 139, 139],
    21 : [205, 181, 205],
    22 : [238, 154, 0],
}

def HSI_Draw(image, colormap):
    
    out = np.zeros((image.shape[0], image.shape[1], 3)).astype(np.uint8)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            
            out[i][j] = colormap[image[i][j]]
            
    return out

if __name__ == '__main__':
    image = scio.loadmat('./predict_result.mat')
    image = image[list(image.keys())[3]]
    print(type(image))
    
    out = HSI_Draw(image, color_map_3)

    fig = plt.figure()
    plt.imshow(out)
    plt.axis('off')
    fig.savefig('./MSST.png', dpi=300, bbox_inches='tight')
    plt.show()
