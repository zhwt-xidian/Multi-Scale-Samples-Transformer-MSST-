# Multi-Scale Samples Transformer (MSST) for Hyperspectral Image Classification

## Implementation Details

The proposed **Multi-Scale Samples Transformer (MSST)** is implemented using the deep learning library **PyTorch**.  
The experimental environment is configured as follows:

- **Python version:** 3.8.20  
- **PyTorch version:** 2.1.0  
- **Operating system:** Windows Server  
- **GPU:** NVIDIA GeForce RTX 4080  

All experiments are conducted under the above configuration to ensure stable and efficient model training and evaluation.

---

## Usage Instructions

Follow the steps below to run the files in this repository:

1. **Get Datasets**  
   ​Save the acquired dataset to the `Dataset` folder. See `config.py` for the naming convention.​

2. **Configure Global Parameters**  
   Edit the global parameters in the `config.py` file according to your experimental setup.

3. **Prepare Training Data**  
   Run `dataprepare.py` to process and prepare the training data.  
   The processed data will be saved in the `Dataset/Data` directory.

4. **Train the Model**  
   Execute `Train.py` to train the MSST model.  
   After training, the model weights will be saved as `MSST.pth`.

5. **Predict Images**  
   Use the trained model to perform image prediction by running `img_predict.py`.  
   The predicted results will be stored as `predict_label_area.mat`.

6. **Evaluate Performance**  
   Run `evaluation.py` to compute classification accuracy and other evaluation metrics.

7. **Visualize Results**  
   Execute `plot.py` to generate visual plots of the classification results.

---

**Repository Purpose:**  
This repository provides a complete implementation of the **MSST** framework, from data preparation to visualization, facilitating reproducibility and further research in hyperspectral image classification.
