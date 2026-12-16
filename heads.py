import torch.nn as nn
import torch.nn.functional as F



class RewardHead(nn.Module):
    def __init__(self,latent_dim=1624,hidden_dim=400):
        super(RewardHead,self).__init__()

        self.fc1=nn.Linear(latent_dim,hidden_dim)
        self.fc2=nn.Linear(hidden_dim,hidden_dim)
        self.fc3=nn.Linear(hidden_dim,hidden_dim)
        self.fc4=nn.Linear(hidden_dim,255)

    def forward(self,x):
        h=F.elu(self.fc1(x))
        h=F.elu(self.fc2(h))
        h=F.elu(self.fc3(h))
        h=self.fc4(h)
        return h

class ContinueHead(nn.Module):
    def __init__(self,latent_dim=1624,hidden_dim=400):
        super(ContinueHead,self).__init__()

        self.fc1=nn.Linear(latent_dim,hidden_dim)
        self.fc2=nn.Linear(hidden_dim,hidden_dim)
        self.fc3=nn.Linear(hidden_dim,hidden_dim)
        self.fc4=nn.Linear(hidden_dim,1)

    def forward(self,x):
        h=F.elu(self.fc1(x))
        h=F.elu(self.fc2(h))
        h=F.elu(self.fc3(h))
        h=self.fc4(h)
        return h


if __name__ == "__main__":
    import torch
    B, latent = 8, 1624
    x = torch.randn(B, latent)

    rh = RewardHead()
    ch = ContinueHead()

    r = rh(x)
    c = ch(x)
    print("reward logits:", tuple(r.shape), "(expect (8, 255))", "finite:", torch.isfinite(r).all().item())
    print("continue logit:", tuple(c.shape), "(expect (8, 1))", "finite:", torch.isfinite(c).all().item())

    (r.sum() + c.sum()).backward()
    print("reward grad:", all(p.grad is not None for p in rh.parameters()))
    print("continue grad:", all(p.grad is not None for p in ch.parameters()))
    print(f"reward params: {sum(p.numel() for p in rh.parameters()):,}")
    print(f"continue params: {sum(p.numel() for p in ch.parameters()):,}")