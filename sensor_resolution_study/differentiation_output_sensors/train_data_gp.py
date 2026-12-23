"""Train a Data GP for one differentiation output-sensor resolution."""

import argparse
import json
import random
import sys
from pathlib import Path

import gpytorch
import numpy as np
import torch
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model import MultitaskGP, WNO1d
from utils import UnitGaussianNormalizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--noise-level', type=float, default=5e-2)
    parser.add_argument('--epochs', type=int, default=1200)
    parser.add_argument('--lr', type=float, default=1e-1)
    parser.add_argument('--scheduler-step', type=int, default=50)
    parser.add_argument('--scheduler-gamma', type=float, default=0.75)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(args.data, map_location='cpu', weights_only=False)
    sensor_indices = data['idx_resol_out']
    train_input = data['train_x'].float()
    test_input = data['test_x'].float()
    train_target_low = data['train_y'][:, sensor_indices].float()
    test_target_low = data['test_y'][:, sensor_indices].float()
    train_target_low_noisy = train_target_low + torch.randn_like(train_target_low) * args.noise_level
    test_target_low_noisy = test_target_low + torch.randn_like(test_target_low) * args.noise_level

    input_normalizer = UnitGaussianNormalizer(train_input)
    output_normalizer = UnitGaussianNormalizer(train_target_low_noisy)
    train_input_normalized = input_normalizer.encode(train_input)
    train_target_normalized = output_normalizer.encode(train_target_low_noisy)

    likelihood = MultitaskGaussianLikelihood(num_tasks=train_target_low.shape[-1]).to(device)
    feature_model = WNO1d(16, 4, torch.zeros(1, 1, train_input.shape[-1])).to(device)
    model = MultitaskGP(
        train_input_normalized.to(device),
        train_target_normalized.to(device),
        likelihood,
        feature_model,
    ).to(device)
    optimizer = torch.optim.Adam(
        [
            {'params': model.feature_extractor.parameters(), 'lr': args.lr},
            {'params': model.mean_module.parameters(), 'lr': args.lr},
            {'params': model.covar_module.parameters(), 'lr': args.lr},
            {'params': model.likelihood.parameters(), 'lr': 0.1},
        ]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step, gamma=args.scheduler_gamma
    )
    mll = ExactMarginalLogLikelihood(likelihood, model)
    losses = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        likelihood.train()
        optimizer.zero_grad()
        loss = -mll(model(train_input_normalized.to(device)), train_target_normalized.to(device))
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 100 == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:4d}/{args.epochs}: NLL={losses[-1]:.6e}', flush=True)

    checkpoint = {
        'model': model.state_dict(),
        'epoch': args.epochs,
        'losses': losses,
        'config': vars(args),
    }
    torch.save(checkpoint, args.output_dir / 'checkpoint.pt')
    torch.save(
        {
            'train_target_low_noisy': train_target_low_noisy,
            'test_target_low_noisy': test_target_low_noisy,
            'input_mean': input_normalizer.mean,
            'input_std': input_normalizer.std,
            'output_mean': output_normalizer.mean,
            'output_std': output_normalizer.std,
            'normalizer_eps': output_normalizer.eps,
        },
        args.output_dir / 'preprocessing.pt',
    )
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'Saved checkpoint to {args.output_dir / "checkpoint.pt"}')


if __name__ == '__main__':
    main()
