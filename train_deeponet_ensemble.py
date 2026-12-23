import os
import sys
sys.path.append(os.path.abspath('.'))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import argparse
import random
from tqdm import tqdm

from model import fcnn, _get_act
from utils import UnitGaussianNormalizer, rel_L2_error

class GlobalGaussianNormalizer(object):
    def __init__(self, x, eps=0.00001):
        super(GlobalGaussianNormalizer, self).__init__()
        self.mean = torch.mean(x)
        self.std = torch.std(x)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return (x * (self.std + self.eps)) + self.mean

# Define DeepONet Architecture
class DeepONet(nn.Module):
    def __init__(self, branch_hidden, trunk_hidden, act="gelu"):
        super(DeepONet, self).__init__()
        self.branch_net = fcnn(branch_hidden, act)
        self.trunk_net = fcnn(trunk_hidden, act)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_input, trunk_input):
        # branch_input: [B_batch, resol_in]
        # trunk_input: [B_grid, dimension]
        # returns: [B_batch, B_grid]
        branch_out = self.branch_net(branch_input)  # [B_batch, p]
        trunk_out = self.trunk_net(trunk_input)      # [B_grid, p]
        out = torch.matmul(branch_out, trunk_out.t()) + self.bias
        return out

def main():
    parser = argparse.ArgumentParser(description='Train an ensemble of DeepONets')
    
    ### Setting
    parser.add_argument('name', type=str, help='experiments name')
    parser.add_argument('--folder', default='None', type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_squeue", action='store_true')
    parser.add_argument("--gpu", type=int, default=0)
    
    ### Data
    parser.add_argument('--load_data_path', default='None', type=str)
    parser.add_argument("--num_train", type=int, default=100)
    parser.add_argument("--num_test", type=int, default=100)
    parser.add_argument('--noise_level', default=2e-2, type=float, help='data noise')
    
    ### Train parameters
    parser.add_argument('--batch_size', default=0, type=int, help='batch size for train data (0 is full batch)')
    parser.add_argument('--epochs', default=1200, type=int, help='Number of Epochs')
    parser.add_argument('--lr', default=1e-3, type=float, help='learning rate')
    parser.add_argument("--use_sche", action='store_true')
    parser.add_argument('--step_size_sche', default=100, type=float, help='scheduler step size')
    parser.add_argument('--lr_sche', default=0.75, type=float, help='scheduler decay rate')
    parser.add_argument('--weight_decay', default=1e-6, type=float, help='weight decay for optimizer')
    
    ### Ensemble parameters
    parser.add_argument('--num_models', default=5, type=int, help='number of models in the ensemble')
    parser.add_argument('--branch_hidden', nargs='+', type=int, default=[128, 128, 128, 100], help='branch net hidden dimensions')
    parser.add_argument('--trunk_hidden', nargs='+', type=int, default=[128, 128, 128, 100], help='trunk net hidden dimensions')
    parser.add_argument('--act', default='gelu', type=str, help='activation function')

    args = parser.parse_args()
    gparams = args.__dict__

    # GPU setup
    if not gparams['use_squeue']:
        gpu_id = str(gparams['gpu'])
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
    use_cuda = torch.cuda.is_available()
    print("Is available to use cuda? : ", use_cuda)
    if use_cuda:
        print("-> GPU number ", gparams['gpu'])

    # Path Setup
    NAME = gparams['name']
    PATH = 'results/{}/'.format(gparams['folder'])
    os.makedirs(PATH, exist_ok=True)
    PATH = os.path.join(PATH, NAME)
    os.makedirs(PATH, exist_ok=True)
    torch.save(args, os.path.join(PATH, 'args.bin'))

    # Load Data
    load_data_path = gparams['load_data_path']
    num_train = gparams['num_train']
    num_test = gparams['num_test']
    noise_level = gparams['noise_level']
    
    data = torch.load(load_data_path)
    grid_y_full = data['grid_y_full']
    dimension = grid_y_full.shape[-1]
    idx_resol_out = data['idx_resol_out']
    
    f_tr = data['train_x']
    u_tr_full = data['train_y']
    u_tr = u_tr_full[:, idx_resol_out]
    
    # Add noise to training target
    u_tr = u_tr + torch.randn_like(u_tr) * noise_level
    
    # Normalizers
    normalize_f_tr = UnitGaussianNormalizer(f_tr)
    f_tr_norm = normalize_f_tr.encode(f_tr)
    
    normalize_u_tr = GlobalGaussianNormalizer(u_tr)
    u_tr_norm = normalize_u_tr.encode(u_tr)
    
    # Test Data
    f_te = data['test_x']
    u_te_full = data['test_y']
    u_te = u_te_full[:, idx_resol_out]
    u_te = u_te + torch.randn_like(u_te) * noise_level
    
    f_te_norm = normalize_f_tr.encode(f_te)
    
    resol_in = f_tr.shape[-1]
    resol_out = u_tr.shape[-1]
    resol_out_pred = grid_y_full.shape[0]
    
    grid_y = grid_y_full[idx_resol_out].reshape(-1, dimension)
    
    print(f"Resol_in: {resol_in}, Resol_out: {resol_out}, Dimension: {dimension}")
    print(f"f_tr: {f_tr.shape}, u_tr: {u_tr.shape}, f_te: {f_te.shape}, u_te: {u_te.shape}")

    # Build branch/trunk architectures
    branch_hidden = [resol_in] + gparams['branch_hidden']
    trunk_hidden = [dimension] + gparams['trunk_hidden']
    
    # Check that final dimensions of branch and trunk match (n_basis)
    assert branch_hidden[-1] == trunk_hidden[-1], "Final layers of branch and trunk net must match"

    # Batch sizes
    if gparams['batch_size'] == 0:
        batch_size_train = f_tr.shape[0]
        batch_size_test = f_te.shape[0]
    else:
        batch_size_train = gparams['batch_size']
        batch_size_test = gparams['batch_size']
        
    dataset = TensorDataset(f_tr_norm, u_tr_norm)
    train_dataloader = DataLoader(dataset, batch_size=batch_size_train, shuffle=True)
    
    models = []
    
    # Train each model in the ensemble
    for m_idx in range(gparams['num_models']):
        print(f"\n--- Training Ensemble Model {m_idx + 1}/{gparams['num_models']} ---")
        
        # Set individual seed for initialization and shuffling
        model_seed = gparams['seed'] + m_idx
        torch.manual_seed(model_seed)
        np.random.seed(model_seed)
        random.seed(model_seed)
        
        # Initialize model
        model = DeepONet(branch_hidden, trunk_hidden, gparams['act'])
        if use_cuda:
            model = model.cuda()
            
        optimizer = optim.Adam(model.parameters(), lr=gparams['lr'], weight_decay=gparams['weight_decay'])
        if gparams['use_sche']:
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=int(gparams['step_size_sche']), gamma=gparams['lr_sche'])
            
        epochs = gparams['epochs']
        pbar = tqdm(range(1, epochs + 1), file=sys.stdout)
        
        for epoch in pbar:
            model.train()
            total_loss = 0.0
            for x_batch, y_batch in train_dataloader:
                if use_cuda:
                    x_batch, y_batch = x_batch.cuda(), y_batch.cuda()
                    
                optimizer.zero_grad()
                pred = model(x_batch, grid_y.cuda() if use_cuda else grid_y)
                loss = F.mse_loss(pred, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * x_batch.size(0)
                
            mean_loss = total_loss / f_tr.shape[0]
            if gparams['use_sche']:
                scheduler.step()
                
            if epoch % 50 == 0 or epoch == epochs:
                pbar.set_description(f"Epoch {epoch}/{epochs} - Loss: {mean_loss:.2E}")
                
        # Save individual model
        torch.save(model.state_dict(), os.path.join(PATH, f'model_{m_idx}.bin'))
        model.eval()
        models.append(model)

    print("\n--- Running Ensemble Inference & Evaluation ---")
    
    # Run evaluation under no_grad
    with torch.no_grad():
        # Containers for predictions from each model
        train_preds_low = []
        test_preds_low = []
        train_preds_high = []
        test_preds_high = []
        
        device = torch.device('cuda' if use_cuda else 'cpu')
        grid_y_dev = grid_y.to(device)
        grid_y_full_dev = grid_y_full.to(device)
        f_tr_norm_dev = f_tr_norm.to(device)
        f_te_norm_dev = f_te_norm.to(device)
        
        for model in models:
            model.eval()
            
            # Predict train low
            pred_tr_low = model(f_tr_norm_dev, grid_y_dev).cpu()
            # Predict test low
            pred_te_low = model(f_te_norm_dev, grid_y_dev).cpu()
            # Predict train high (direct zero-shot evaluation on high resolution coordinates)
            pred_tr_high = model(f_tr_norm_dev, grid_y_full_dev).cpu()
            # Predict test high
            pred_te_high = model(f_te_norm_dev, grid_y_full_dev).cpu()
            
            # Decode predictions to physical scale
            train_preds_low.append(normalize_u_tr.decode(pred_tr_low))
            test_preds_low.append(normalize_u_tr.decode(pred_te_low))
            train_preds_high.append(normalize_u_tr.decode(pred_tr_high))
            test_preds_high.append(normalize_u_tr.decode(pred_te_high))
            
        # Stack predictions [num_models, N, L]
        train_preds_low = torch.stack(train_preds_low)
        test_preds_low = torch.stack(test_preds_low)
        train_preds_high = torch.stack(train_preds_high)
        test_preds_high = torch.stack(test_preds_high)
        
        # Calculate ensemble mean and variance
        mean_train_low = train_preds_low.mean(dim=0)
        var_train_low = train_preds_low.var(dim=0)
        
        mean_test_low = test_preds_low.mean(dim=0)
        var_test_low = test_preds_low.var(dim=0)
        
        mean_train_high = train_preds_high.mean(dim=0)
        var_train_high = train_preds_high.var(dim=0)
        
        mean_test_high = test_preds_high.mean(dim=0)
        var_test_high = test_preds_high.var(dim=0)
        
        # Relative L2 errors
        # Unnormalized targets for comparison
        u_tr_decoded = u_tr.cpu()
        u_te_decoded = u_te.cpu()
        u_tr_full_decoded = u_tr_full.cpu()
        u_te_full_decoded = u_te_full.cpu()
        
        rel_err_train_low = rel_L2_error(mean_train_low, u_tr_decoded).mean().item()
        rel_err_test_low = rel_L2_error(mean_test_low, u_te_decoded).mean().item()
        
        rel_err_train_high = rel_L2_error(mean_train_high, u_tr_full_decoded).mean().item()
        rel_err_test_high = rel_L2_error(mean_test_high, u_te_full_decoded).mean().item()
        
        print("\n=== DeepONet Ensemble Evaluation Results ===")
        print(f"Train relative L2 error (low resolution) : {rel_err_train_low:.2E}")
        print(f"Test relative L2 error (low resolution)  : {rel_err_test_low:.2E}")
        print(f"Train relative L2 error (high resolution): {rel_err_train_high:.2E}")
        print(f"Test relative L2 error (high resolution) : {rel_err_test_high:.2E}")
        
        # Save results dict
        results = {
            'train_pred_low': mean_train_low,
            'train_var_low': var_train_low,
            'test_pred_low': mean_test_low,
            'test_var_low': var_test_low,
            'train_pred_high': mean_train_high,
            'train_var_high': var_train_high,
            'test_pred_high': mean_test_high,
            'test_var_high': var_test_high,
            'rel_err_train_low': rel_err_train_low,
            'rel_err_test_low': rel_err_test_low,
            'rel_err_train_high': rel_err_train_high,
            'rel_err_test_high': rel_err_test_high,
        }
        torch.save(results, os.path.join(PATH, 'ensemble_results.bin'))
        print(f"\nSaved ensemble results to: {os.path.join(PATH, 'ensemble_results.bin')}")

if __name__ == '__main__':
    main()
