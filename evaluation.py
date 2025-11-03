
import scipy.io as scio
import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix
from utils import average_accuracy_score
import copy

data_predict = scio.loadmat('./predict_result.mat')
data_predict = data_predict[list(data_predict.keys())[3]]
data_predict = np.reshape(data_predict, (-1, ))

data_raw = copy.deepcopy(data_predict)

predict_label = scio.loadmat('./predict_label_area.mat')
predict_label = predict_label[list(predict_label.keys())[3]]
predict_label = np.reshape(predict_label, (-1, ))

index = np.where(predict_label == 0)
predict_label = np.delete(predict_label, index)
data_predict = np.delete(data_predict, index)

overroll_acc = accuracy_score(predict_label, data_predict)
average_accuracy = average_accuracy_score(predict_label, data_predict)
kappa = cohen_kappa_score(predict_label, data_predict)

print("OA: {:.4f}".format(overroll_acc))
print("AA: {:.4f}".format(average_accuracy))
print("Kappa: {:.4f}".format(kappa))

# 每类正确率
cm = confusion_matrix(predict_label, data_predict)
class_accuracy = cm.diagonal() / cm.sum(axis=1)
for i in range(20):
    print(f"Class {i+1} accuracy: {class_accuracy[i]:.4f}")
