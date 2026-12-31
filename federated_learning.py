"""FedAvg helpers and local training."""
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .model import ECG1DCNN

def make_loader(x,y,batch_size=128,shuffle=True):
    ds=TensorDataset(torch.tensor(x,dtype=torch.float32).unsqueeze(1),torch.tensor(y,dtype=torch.long))
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle)

def train_local(model,x,y,device,class_weights=None,epochs=1,lr=1e-3):
    loader=make_loader(x,y); opt=torch.optim.Adam(model.parameters(),lr=lr)
    loss_fn=nn.CrossEntropyLoss(weight=class_weights)
    model.train()
    for _ in range(epochs):
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step()
    return model

def state_to_cpu(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def fedavg(states,counts):
    total=float(sum(counts)); out=copy.deepcopy(states[0])
    for key in out:
        if torch.is_floating_point(out[key]):
            out[key]=sum(states[i][key]*(counts[i]/total) for i in range(len(states)))
        else: out[key]=states[0][key]
    return out

def run_fedavg(parts,x,y,device,class_weights,rounds=10,local_epochs=1,client_fraction=1.0,seed=42):
    rng=np.random.default_rng(seed); global_model=ECG1DCNN().to(device); history=[]
    for rnd in range(1,rounds+1):
        n=max(1,int(np.ceil(client_fraction*len(parts)))); selected=rng.choice(len(parts),n,replace=False)
        states=[]; counts=[]
        for cid in selected:
            idx=parts[cid]; local=ECG1DCNN().to(device); local.load_state_dict(state_to_cpu(global_model))
            train_local(local,x[idx],y[idx],device,class_weights,local_epochs)
            states.append(state_to_cpu(local)); counts.append(len(idx))
        global_model.load_state_dict(fedavg(states,counts))
        history.append({"Round":rnd,"SelectedClients":len(selected)})
        print(f"Completed FedAvg round {rnd}/{rounds}")
    return global_model,history
