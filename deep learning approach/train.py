from torchvision import transforms, datasets
import torch
import torchvision
import torch.nn as nn
from torch.utils.data import dataset, dataloader
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F
import os
from Recog_modelv1 import Net 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Net().to(device)
print(model)

# Create Saved_Model directory if it doesn't exist
os.makedirs(r'.\deep learning approach\Saved_Model', exist_ok=True)

torch.save(model.state_dict(), r'.\deep learning approach\Saved_Model\RecogModelv3.pt')

criterion = nn.CrossEntropyLoss().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

data_transform = transforms.Compose([
        transforms.ToTensor()
])

# UPDATE THIS PATH to your actual dataset location
train_data = torchvision.datasets.ImageFolder(r".\path\to\your\training\data", transform=data_transform)
# ...existing code...

# UPDATE THIS PATH to your actual dataset location
train_data = torchvision.datasets.ImageFolder(r"C:\Users\hp\Desktop\Computer_Vision\your_dataset_folder", transform=data_transform)

# ...existing code...

total_step = len(train_loader)
epochs=10
model.train()
for epoch in range(epochs):
    total=0
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(train_loader):

        inputs=inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs[0][0].reshape(1,1,inputs.shape[2],inputs.shape[3]))
        
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        total=total+1
        print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}, Total loss : {:.4f}'
            .format(epoch+1,epochs,i+1,total_step, loss.item(), running_loss))
        
    torch.save(model.state_dict(), r'.\deep learning approach\Saved_Model\RecogModelv3.pt')

    print("Total Loss : " + str(running_loss/total))
print('Finished Training')