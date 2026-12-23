import os
import torch
import numpy as np
import gpytorch
from gpytorch.models import ExactGP
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, MaternKernel
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

from model import MultitaskGP, fcnn
from utils import UnitGaussianNormalizer

def u_true_torch(x, omega):
    y = torch.zeros_like(x)
    mask1 = (x < 0)
    mask2 = (x >= 0)
    y[mask1] = 0.5 * (torch.sin(omega * 2 * np.pi * x[mask1])**3 - 1)
    y[mask2] = 0.5 * (torch.sin(omega * 3 * np.pi * x[mask2])**3 + 1)
    return y

# Baseline Matern 5/2 GP model class
class Matern52GPModel(ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(Matern52GPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(MaternKernel(nu=2.5))

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)

# Helper function to fit Matern 5/2 kernel on data GP predicted mean
def fit_Matern52_params(pred_u, grid_x, num_epochs=100):
    train_x = grid_x.to(DEVICE).float()
    train_y = pred_u.to(DEVICE).float()
    
    likelihood = GaussianLikelihood().to(DEVICE)
    likelihood.noise = 0.0004
    likelihood.noise_covar.raw_noise.requires_grad = False
    model = Matern52GPModel(train_x, train_y, likelihood).to(DEVICE)
    
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    mll = ExactMarginalLogLikelihood(likelihood, model)
    
    for i in range(num_epochs):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y)
        loss.backward()
        optimizer.step()
        
    mean = model.mean_module.constant.item()
    variance = model.covar_module.outputscale.item()
    lengthscale = model.covar_module.base_kernel.lengthscale.item()
    noise = likelihood.noise.item()
    
    return mean, variance, lengthscale, noise

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_points_each', type=int, default=8, help='Number of points on each side')
    parser.add_argument('--num_train', type=int, default=200, help='Number of training samples')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'], help='Inference device')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index to use when device is cuda/auto')
    parser.add_argument('--checkpoint_path', type=str, default='', help='Optional explicit Data GP checkpoint path')
    parser.add_argument(
        '--result_path',
        type=str,
        default='results/motivation_example/motivation_example.bin',
        help='Path for the serialized data used by notebooks/plot_motivation_example.ipynb',
    )
    parser.add_argument('--obs_noise_sigma', type=float, default=0.02, help='Observation noise sigma used for red x points')
    parser.add_argument(
        '--share_stage2_hypers_with_standard_gp',
        action='store_true',
        help='For a sanity-check plot, reuse the Standard GP stage-2 mean/kernel hyperparameters in DeepOpGP.',
    )
    args = parser.parse_args()

    if args.device != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    global DEVICE
    if args.device == 'cuda':
        DEVICE = torch.device('cuda')
    elif args.device == 'cpu':
        DEVICE = torch.device('cpu')
    else:
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")
    
    N = args.num_points_each
    total_obs = 2 * N
    num_train = args.num_train
    
    print(f"=== Loading motivation-example data (points={N}, train={num_train}) and Data GP checkpoint ===")
    data_path = f'data/data_motivation_points_{N}_train_{num_train}.pt'
    if not os.path.exists(data_path):
        data_path = f'data/data_motivation_points_{N}.pt'
        if not os.path.exists(data_path) and N == 16:
            data_path = 'data/data_motivation.pt'
        
    data = torch.load(data_path)
    grid_y_full = data['grid_y_full'] # (500, 1)
    idx_resol_out = data['idx_resol_out']
    
    # Grid of observations
    grid_y_obs = grid_y_full[idx_resol_out]
    
    # Load training data normalizer
    f_tr = data['train_x']
    u_tr_full = data['train_y']
    u_tr = u_tr_full[:, idx_resol_out]
    
    normalize_f_tr = UnitGaussianNormalizer(f_tr)
    normalize_u_tr = UnitGaussianNormalizer(u_tr)
    
    # Load Trained Model
    datagp_feature_hidden = [total_obs, 32, total_obs]
    nn_datagp_feature = fcnn(datagp_feature_hidden, 'gelu').to(DEVICE)
    likelihood_datagp = MultitaskGaussianLikelihood(num_tasks=total_obs).to(DEVICE)
    model_datagp = MultitaskGP(
        normalize_f_tr.encode(f_tr).to(DEVICE),
        normalize_u_tr.encode(u_tr).to(DEVICE),
        likelihood_datagp,
        nn_datagp_feature,
    ).to(DEVICE)
    
    checkpoint_path = args.checkpoint_path
    if checkpoint_path == '':
        checkpoint_path = f'results/motivation_example/motivation_example_gp_points_{N}_train_{num_train}/final.bin'
        if not os.path.exists(checkpoint_path):
            checkpoint_path = f'results/motivation_example/motivation_example_gp_points_{N}/final.bin'
            if not os.path.exists(checkpoint_path) and N == 16:
                checkpoint_path = 'results/motivation_example/motivation_example_gp/final.bin'
        
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model_datagp.load_state_dict(checkpoint['model'])
    model_datagp.eval()
    likelihood_datagp.eval()
    
    cases = [
        (1.0, r"Train ($\omega=1.0$) [In-Distribution]"),
        (1.4, r"Test ($\omega=1.4$) [Out-of-Distribution]"),
    ]
    plot_cases = []
    
    for omega, split_label in cases:
        # Generate target u and sparse observations
        obs_x = grid_y_obs.squeeze(-1).cpu() # use the same observation grid as the Data GP
        
        # Add configurable Gaussian observation noise for the reference red x points.
        torch.manual_seed(42 + len(plot_cases))
        noise = torch.randn_like(obs_x) * args.obs_noise_sigma
        obs_y = u_true_torch(obs_x, omega) + noise
        
        # ------------------ Fit Baseline Standard GP (ftn GP only) ------------------
        likelihood_base = GaussianLikelihood().to(DEVICE)
        likelihood_base.noise = 0.0004
        likelihood_base.noise_covar.raw_noise.requires_grad = False
        model_base = Matern52GPModel(obs_x.to(DEVICE), obs_y.to(DEVICE), likelihood_base).to(DEVICE)
        
        model_base.train()
        likelihood_base.train()
        opt_base = torch.optim.Adam(model_base.parameters(), lr=0.1)
        mll_base = ExactMarginalLogLikelihood(likelihood_base, model_base)
        for i in range(200):
            opt_base.zero_grad()
            output_base = model_base(obs_x.to(DEVICE))
            loss = -mll_base(output_base, obs_y.to(DEVICE))
            loss.backward()
            opt_base.step()
            
        model_base.eval()
        likelihood_base.eval()
        test_x = torch.linspace(-1.0, 1.0, 500)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred_base = model_base(test_x.to(DEVICE))
            mean_base = pred_base.mean.cpu()
            lower_base, upper_base = pred_base.confidence_region()
            lower_base, upper_base = lower_base.cpu(), upper_base.cpu()
            
        # ------------------ Fit DeepOpGP (Ours) ------------------
        # Predict observed values with Data GP
        f_val = torch.full((1, total_obs), omega, device=DEVICE)
        f_val_norm = normalize_f_tr.encode(f_val.cpu()).to(DEVICE)
        
        with torch.no_grad():
            output_datagp_raw = model_datagp(f_val_norm)
            output_datagp = likelihood_datagp(output_datagp_raw)
            mean_datagp = output_datagp.mean
            mean_datagp_decoded = normalize_u_tr.decode(mean_datagp.cpu()).squeeze(0)
            
            # Predict covariance of Data GP and decode it
            cov_datagp_encoded = output_datagp_raw.covariance_matrix.squeeze(0).cpu()
            std_val = normalize_u_tr.std.cpu()
            cov_datagp_decoded = (std_val.unsqueeze(-1) * std_val.unsqueeze(0)) * cov_datagp_encoded
            std_datagp_decoded = torch.sqrt(torch.diagonal(cov_datagp_decoded).clamp_min(0))
            
        # Create ftn GP utilizing Data GP's prior
        likelihood_ours = GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(1e-5)).to(DEVICE)
        likelihood_ours.noise = 0.0004
        likelihood_ours.noise_covar.raw_noise.requires_grad = False
        
        grid_y_obs_cuda = grid_y_obs.squeeze(-1).to(DEVICE)
        model_ours = Matern52GPModel(grid_y_obs_cuda, mean_datagp_decoded.to(DEVICE), likelihood_ours).to(DEVICE)
        if args.share_stage2_hypers_with_standard_gp:
            # Diagnostic mode: isolate the effect of Data GP mean/covariance by reusing
            # the exact stage-2 hyperparameters learned by the Standard GP.
            model_ours.mean_module.constant.data.copy_(model_base.mean_module.constant.data)
            model_ours.covar_module.outputscale = model_base.covar_module.outputscale.detach().clone()
            model_ours.covar_module.base_kernel.lengthscale = model_base.covar_module.base_kernel.lengthscale.detach().clone()
        else:
            # Default mode: fit stage-2 hyperparameters from the Data GP predicted mean.
            mean_p, var_p, len_p, noise_p = fit_Matern52_params(mean_datagp_decoded, grid_y_obs, num_epochs=150)
            model_ours.mean_module.constant.data.fill_(mean_p)
            model_ours.covar_module.outputscale = var_p
            model_ours.covar_module.base_kernel.lengthscale = len_p
        
        # Predict on dense grid using ftn GP with Data GP prior
        model_ours.eval()
        likelihood_ours.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred_ours = model_ours(test_x.to(DEVICE))
            mean_ours = pred_ours.mean.cpu()
            var_ftnGP = pred_ours.variance.cpu()
            
            # Analytical propagation of Data GP uncertainty
            grid_y_obs_cuda = grid_y_obs.squeeze(-1).to(DEVICE)
            covar_x_x = model_ours.covar_module(grid_y_obs_cuda).evaluate().detach().cpu()
            noise_u = model_ours.likelihood.noise.cpu()
            covar_x_xstar = model_ours.covar_module(grid_y_obs_cuda, test_x.to(DEVICE)).evaluate().detach().cpu()
            M = torch.linalg.solve(covar_x_x + noise_u * torch.eye(covar_x_x.shape[0]), covar_x_xstar)
            var_dataGP_high = torch.diagonal(M.transpose(0, 1) @ cov_datagp_decoded @ M).detach().cpu()
            
            # Total variance = latent ftn GP variance + propagated Data GP variance
            total_var = var_ftnGP + var_dataGP_high
            total_std = torch.sqrt(total_var)
            lower_ours = mean_ours - 2 * total_std
            upper_ours = mean_ours + 2 * total_std
            
        plot_cases.append({
            'omega': omega,
            'title': split_label,
            'x': test_x.cpu(),
            'exact': u_true_torch(test_x, omega).cpu(),
            'observation_x': obs_x,
            'observation_y': obs_y,
            'datagp_x': obs_x,
            'datagp_mean': mean_datagp_decoded,
            'datagp_std': std_datagp_decoded,
            'standard_gp_mean': mean_base,
            'standard_gp_lower': lower_base,
            'standard_gp_upper': upper_base,
            'deepopgp_mean': mean_ours,
            'deepopgp_lower': lower_ours,
            'deepopgp_upper': upper_ours,
        })

    result_path = os.path.abspath(args.result_path)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    torch.save({
        'cases': plot_cases,
        'num_points_each': N,
        'num_train': num_train,
        'observation_noise_sigma': args.obs_noise_sigma,
    }, result_path)
    print(f"Motivation-example plot data saved to {result_path}")

if __name__ == '__main__':
    main()
