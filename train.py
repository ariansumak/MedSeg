import argparse
import json
from pathlib import Path
from time import time
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from lib.dataset.PhCDataset import PhC
from lib.losses import BCELoss, BCELoss_TotalVariation, DiceLoss, FocalLoss
from lib.model.DilatedNetModel import DilatedNet
from lib.model.EncDecModel import EncDec
from lib.model.UNetModel import UNet, UNet2

MODEL_REGISTRY: Dict[str, Callable[[], nn.Module]] = {
    "encdec": EncDec,
    "unet": UNet,
    "unet2": UNet2,
    "dilated": DilatedNet,
}

LOSS_REGISTRY: Dict[str, Callable[[], nn.Module]] = {
    "bce": BCELoss,
    "dice": DiceLoss,
    "focal": FocalLoss,
    "bce_tv": BCELoss_TotalVariation,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train segmentation models on the PhC dataset.")
    parser.add_argument("--data-root", type=str, default=None, help="Root folder of the PhC dataset.")
    parser.add_argument("--batch-size", type=int, default=6, help="Mini-batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--image-size", type=int, default=128, help="Square size to resize images to.")
    parser.add_argument(
        "--model",
        type=str,
        default="encdec",
        choices=tuple(MODEL_REGISTRY.keys()),
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="bce",
        choices=tuple(LOSS_REGISTRY.keys()),
        help="Loss function to optimize.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device to train on, e.g. cpu or cuda.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of dataloader workers.")
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/model.pt",
        help="Where to store the trained weights.",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default="checkpoints/training_log.json",
        help="Optional path to save loss metrics.",
    )
    return parser.parse_args()


def create_dataloaders(
    data_root: Optional[str],
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    trainset = PhC(split="train", transform=train_transform, root=data_root)
    testset = PhC(split="test", transform=test_transform, root=data_root)

    train_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, test_loader


def dice_score_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    epoch_loss = 0.0
    total = 0
    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        epoch_loss += loss.item() * batch_size
        total += batch_size
    return epoch_loss / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_samples = 0

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = loss_fn(logits, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_dice += dice_score_from_logits(logits, masks).item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / total_samples, total_dice / total_samples


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = MODEL_REGISTRY[args.model]().to(device)
    loss_fn = LOSS_REGISTRY[args.loss]()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_loader, test_loader = create_dataloaders(
        data_root=args.data_root or "",
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"Training on {device} with {args.model} model and {args.loss} loss.")
    print(f"Train samples: {len(train_loader.dataset)} | Test samples: {len(test_loader.dataset)}")

    history = []
    for epoch in range(1, args.epochs + 1):
        start = time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_dice = evaluate(model, test_loader, loss_fn, device)
        elapsed = time() - start
        print(
            f"[{epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.4f} ({elapsed:.1f}s)"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_dice": val_dice,
                "elapsed_sec": elapsed,
            }
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model": args.model, "config": vars(args)}, save_path)
    print(f"Training finished. Model saved to {save_path}")

    if args.log_path:
        log_path = Path(args.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(history, indent=2))
        print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
