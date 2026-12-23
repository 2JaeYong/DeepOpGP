import os
import sys
sys.path.append(os.path.abspath('..'))
from model import *
from utils import *
import argparse
import numpy as np
from tqdm import tqdm
from math import isqrt, pi
from torch.utils.data import TensorDataset, DataLoader
import random
import torch.optim as optim
import gpytorch
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

#torch.set_default_dtype(torch.float64)


## ARGS
parser = argparse.ArgumentParser(description = 'Put your hyperparameters')

### Setting
parser.add_argument('name', type=str, help='experiments name')
parser.add_argument('--folder', default='None', type=str)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--use_squeue", action='store_true')
parser.add_argument("--gpu", type=int, default=0)

### Data
parser.add_argument("--is_dataGP", action='store_true')
parser.add_argument('--load_data_path', default='None', type=str)
parser.add_argument("--resol_in", type=int, default=100)
parser.add_argument("--resol_out", type=int, default=100)
parser.add_argument("--resol_out_pred", type=int, default=100)
parser.add_argument("--num_train", type=int, default=100)
parser.add_argument("--num_test", type=int, default=100)
parser.add_argument('--noise_level', default=2e-2, type=float, help='data noise')

### Train parameters
parser.add_argument('--batch_size', default=0, type=int, help = 'batch size for train data (0 is full batch)')
parser.add_argument('--epochs', default=100000, type=int, help = 'Number of Epochs')
parser.add_argument('--lr', default=1e-1, type=float, help='learning rate')
parser.add_argument("--use_sche", action='store_true')
parser.add_argument('--step_size_sche', default=100, type=float, help='learning rate')
parser.add_argument('--lr_sche', default=0.9, type=float, help = 'Number of Epochs')
parser.add_argument('--weight_decay', default=1e-6, type=float, help = 'weight decay for optimizer')
parser.add_argument('--device', default='auto', type=str, choices=['auto', 'cpu', 'cuda'], help='training device')

### Set GP model
parser.add_argument('--datagp_feature_model', default='None', type=str,choices=['fcnn','wno'])
parser.add_argument('--datagp_feature_hidden', nargs='+', type=int, help='feature extractor for data gp')
parser.add_argument('--act_datagp_feature', default='gelu', type=str, help='activation function for data gp feature extractor')

args = parser.parse_args()
gparams = args.__dict__


## File name and path
NAME=gparams['name']
PATH = 'results/{}/'.format(gparams['folder'])
PATH = os.path.join(PATH, NAME)
os.makedirs(PATH, exist_ok=True)
torch.save(args, os.path.join(PATH, 'args.bin'))


## Random seed
random_seed=gparams['seed']
torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)

## Choose gpu
if not gparams['use_squeue']:
    gpu_id=str(gparams['gpu'])
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id

    use_cuda = torch.cuda.is_available()
    print("Is available to use cuda? : ",use_cuda)
    if use_cuda:
        print("-> GPU number ",gpu_id)
    

requested_device = gparams['device']
if requested_device == 'cuda':
    device = torch.device('cuda')
elif requested_device == 'cpu':
    device = torch.device('cpu')
else:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)


## Set data parameters
load_data_path=gparams['load_data_path']
num_train=gparams['num_train']
num_test=gparams['num_test']
noise_level=gparams['noise_level']


    
## Prepare data
is_dataGP=gparams['is_dataGP']
torch.manual_seed(random_seed)
data = torch.load(load_data_path)
grid_y_full = data['grid_y_full']
dimension = grid_y_full.shape[-1]
idx_resol_out = data['idx_resol_out']
### train data
f_tr=data['train_x']
u_tr_full = data['train_y']
u_tr=u_tr_full[:,idx_resol_out]

u_tr = u_tr + torch.randn_like(u_tr) * noise_level
normalize_f_tr = UnitGaussianNormalizer(f_tr)
f_tr=normalize_f_tr.encode(f_tr)
if is_dataGP:
    normalize_u_tr = UnitGaussianNormalizer(u_tr)
    u_tr=normalize_u_tr.encode(u_tr)
### test data
f_te=data['test_x']
u_te_full=data['test_y']
u_te=u_te_full[:,idx_resol_out]
u_te = u_te + torch.randn_like(u_te) * noise_level
f_te=normalize_f_tr.encode(f_te)

resol_in=f_tr.shape[-1]
resol_out=u_tr.shape[-1]
resol_out_pred=grid_y_full.shape[0]

print(f_tr.shape, u_tr.shape, f_te.shape, u_te.shape)


## Train, validate and Test data
if gparams['batch_size']==0:
    batch_size_train=f_tr.shape[0]
    batch_size_test=f_te.shape[0]
else:
    batch_size_train = gparams['batch_size']
    batch_size_test = gparams['batch_size']

dataset=TensorDataset(f_tr, u_tr)
train_dataloader = DataLoader(dataset, batch_size=batch_size_train, shuffle=False)
validate_dataloader = DataLoader(dataset, batch_size=batch_size_train, shuffle=False)

dataset=TensorDataset(f_te, u_te)
test_dataloader = DataLoader(dataset, batch_size=batch_size_test, shuffle=False)


## Train model
num_epochs=gparams['epochs']
lr=gparams['lr']
use_sche=gparams['use_sche']
step_size_sche=gparams['step_size_sche']
lr_sche=gparams['lr_sche']
weight_decay=gparams['weight_decay']



## Set GP model
### feature extractor
datagp_feature_model=gparams['datagp_feature_model']
act_datagp_feature=gparams['act_datagp_feature']

if datagp_feature_model=='fcnn':
    datagp_feature_hidden=gparams['datagp_feature_hidden']
    nn_datagp_feature=fcnn(datagp_feature_hidden, act_datagp_feature).to(device)
elif datagp_feature_model=='wno':
    if dimension==1:
        # WNO processes the input function, whose grid can differ from output observations.
        resol_axis = int(f_tr.shape[-1])
        nn_datagp_feature = WNO1d(16, 4, torch.zeros(1,1,resol_axis)).to(device)
    elif dimension==2:
        # WNO operates on the input field; output sensors define GP tasks separately.
        resol_axis = isqrt(int(f_tr.shape[-1]))
        if resol_axis ** 2 != f_tr.shape[-1]:
            raise ValueError('WNO2d requires a square input grid.')
        nn_datagp_feature = WNO2d(64, 4, torch.zeros(1,1,resol_axis,resol_axis)).to(device)
### gp model
likelihood = MultitaskGaussianLikelihood(num_tasks=resol_out).to(device)
model = MultitaskGP(f_tr.to(device), u_tr.to(device), likelihood, nn_datagp_feature).to(device)
optimizer = torch.optim.Adam([
    {'params': model.feature_extractor.parameters(),'lr':lr},
    {'params': model.mean_module.parameters(),'lr':lr},
    {'params': model.covar_module.parameters(),'lr':lr},
    {'params': model.likelihood.parameters(),'lr':0.1},
], weight_decay=weight_decay)
# optimizer = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=weight_decay)
if use_sche:
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size_sche, gamma=lr_sche)
mll = ExactMarginalLogLikelihood(likelihood, model)





plot_inverval=10
list_train_losses=[]
rel_trainss=[]
rel_testss=[]

pbar = tqdm(total=num_epochs, file=sys.stdout)
for epoch in tqdm(range(1,num_epochs+1)):
    list_train_loss=[]
    rel_trains=[]
    rel_tests=[]
    model.train()
    # likelihood.train()
    # Train
    for x, y in train_dataloader:
        x, y = x.to(device), y.to(device)
        B = y.shape[0]
        optimizer.zero_grad()
        output = model(x)
        loss_nll = -mll(output, y)
        loss = loss_nll
        loss.backward()
        optimizer.step()
        train_loss = loss.item()
        with torch.no_grad():
            model.eval()
            likelihood.eval()
            output = model(x)
            mean = output.mean.detach().cpu()
            mean_decode=normalize_u_tr.decode(mean)
            y = normalize_u_tr.decode(y.detach().cpu())
            rel_train = rel_L2_error(mean_decode, y)
        list_train_loss.append(train_loss*B)
        rel_trains.append(rel_train)
    list_train_losses.append(torch.sum(torch.tensor(list_train_loss))/num_train)
    rel_trainss.append(torch.mean(torch.stack(rel_trains)))
    if epoch%plot_inverval==0:       
        torch.save({
        'model':model.state_dict(),
        'loss_total' : list_train_loss[-1],
        'epoch': epoch,
        }, os.path.join(PATH, 'checkpoint.bin'))  
        for x, y in test_dataloader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                model.eval()
                likelihood.eval()
                output = model(x)
                mean = output.mean.detach().cpu()
                mean_decode=normalize_u_tr.decode(mean)
                y = y.detach().cpu()
                rel_test = rel_L2_error(mean_decode, y)
            rel_tests.append(rel_test)
        rel_testss.append(torch.mean(torch.stack(rel_tests)))
        pbar.set_description(f"### Epoch : {epoch:d}, Loss_nll : {loss_nll.item():.2E}, rel_train : {rel_trainss[-1]:.2E}, rel_test : {rel_testss[-1]:.2E} ###")
    if use_sche:    
        scheduler.step()
print("### [Final] Epoch : %d, Loss : %.2E ###"%(epoch, list_train_loss[-1]))
torch.save({
    'model':model.state_dict(),
    'loss' : torch.tensor(list_train_losses),
    'rel_train': torch.tensor(rel_trainss),
    'rel_test': torch.tensor(rel_testss),
    'epoch': epoch,
    'optimizer':optimizer.state_dict()
    }, os.path.join(PATH, 'final.bin'))
