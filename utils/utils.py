import numpy as np
import os
import random
import torch

def seed_everything(seed=42):
    random.seed(seed)             
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)          
    if torch is not None:       
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)         
        torch.cuda.manual_seed_all(seed)     
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def my_compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=-1)
    
    predictions = predictions[:, 2:]

    mask = labels != -100
    correct = (labels == predictions) & mask
    accuracy =  round(np.mean(correct) *100, 2)

    return {
        'accuracy': accuracy,
    }