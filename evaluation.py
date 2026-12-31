"""Classification metrics and prediction helpers."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
from .federated_learning import make_loader

@torch.no_grad()
def predict(model,x,device):
    loader=make_loader(x,np.zeros(len(x),dtype=np.int64),batch_size=256,shuffle=False)
    model.eval(); probs=[]
    for xb,_ in loader: probs.append(torch.softmax(model(xb.to(device)),dim=1).cpu().numpy())
    p=np.vstack(probs); return p.argmax(axis=1),p

def metrics(y_true,y_pred,probs=None):
    out={"Accuracy":accuracy_score(y_true,y_pred),"Precision_macro":precision_score(y_true,y_pred,average="macro",zero_division=0),"Recall_macro":recall_score(y_true,y_pred,average="macro",zero_division=0),"F1_macro":f1_score(y_true,y_pred,average="macro",zero_division=0),"F1_weighted":f1_score(y_true,y_pred,average="weighted",zero_division=0)}
    if probs is not None:
        try: out["ROC_AUC_ovr_macro"]=roc_auc_score(y_true,probs,labels=np.arange(probs.shape[1]),multi_class="ovr",average="macro")
        except ValueError: out["ROC_AUC_ovr_macro"]=float("nan")
    return out
