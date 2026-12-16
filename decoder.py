import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    def __init__(self,latent_dim=1624):
        super(Decoder,self).__init__()

        self.fc=nn.Linear(latent_dim,384*4*4)
        self.deconv1=nn.ConvTranspose2d(384,192,kernel_size=4,stride=2,padding=1)
        self.deconv2=nn.ConvTranspose2d(192,96,kernel_size=4,stride=2,padding=1)
        self.deconv3=nn.ConvTranspose2d(96,48,kernel_size=4,stride=2,padding=1)
        self.deconv4=nn.ConvTranspose2d(48,3,kernel_size=4,stride=2,padding=1)

    def forward(self,z):
        z=self.fc(z)
        z=z.view(-1,384,4,4)
        h=F.relu(self.deconv1(z))
        h=F.relu(self.deconv2(h))
        h=F.relu(self.deconv3(h))
        x_hat=F.sigmoid(self.deconv4(h))
        return x_hat


