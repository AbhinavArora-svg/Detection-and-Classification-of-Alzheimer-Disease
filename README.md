# Detection-and-Classification-of-Alzheimers-Disease
This project focuses on the early detection of Alzheimer's Disease (AD) using Artificial Intelligence (AI). Early diagnosis is important because Alzheimer's is a progressive disease, and identifying it at an early stage can help improve treatment and patient care.
The system uses MRI brain scans along with Deep Learning and Machine Learning techniques. A bio-inspired optimization method called the Crow Search Algorithm (CSA) is used to improve the performance and accuracy of the machine learning models.

# Proposed Methodology:
1.	Data Collection
MRI brain scan data is obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) dataset.
The scans are provided in NIfTI (.nii) format, a standard format for medical imaging.
2.  Data Preprocessing
The most informative middle slices of each MRI scan are selected.
Images are converted to grayscale to reduce complexity while preserving important brain features.

# Methods:
1)	CNN for MRI classification
The CNN used consisted of two 2D convolutional layers having 6 filters of dimension 5x5x5 kernel size of each filter in the first conv layer, 16 filters of dimension 5×5×5 in the second conv layer, four fully-connected (linear) layers (tensor-width * tensor-height *16 hidden nodes in first hidden layer, second hidden layer having 1000 nodes, third layer with 120 nodes and finally 84 nodes), and one output layer with two output nodes to classify each of the two classes (Alzheimer Atrophied and Normal Condition). For example, the input was of shape 1x260x260, the dimension of the output pattern at the first convolutional layer was 6x256x256 followed by another convolution giving output pattern as 16x252x252 which was used as an input to the series of the fully-connected layer.

2) Machine Learning Techniques along with Optimization using crow search (bio-inspired) algorithm:
Various machine learning algorithms, were used to predict AD / CN subjects, for example Support Vector Machines (SVM), Decision Classification Tree, Random Forest Classification, K- Nearest Neighbors. 
Grid Search CV was essentially used for hyper-parameter tuning and parameter selection. The grid search provided by GridSearchCV exhaustively generates candidates from a grid of parameter values specified with the param_grid parameter.

# Research Paper for reference:
https://www.inderscience.com/offers.php?id=117272
