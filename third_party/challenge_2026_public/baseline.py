"""Pretrained ViT baseline: train, select by validation accuracy, export predictions."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

WEIGHTS = models.ViT_B_16_Weights.IMAGENET1K_V1


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    names = [r['filename'] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate filenames in {path}')
    if any(Path(n).name != n or not n for n in names):
        raise ValueError('Manifest filenames must be plain basenames')
    return rows


class Images(Dataset):
    def __init__(self, root, split, classes, augment=False):
        self.folder = Path(root) / split
        self.rows = read_rows(Path(root) / f'{split}.csv')
        self.class_to_idx = {name: i for i, name in enumerate(classes)}
        self.labeled = split != 'test'
        for row in self.rows:
            if not (self.folder / row['filename']).is_file():
                raise FileNotFoundError(self.folder / row['filename'])
            if self.labeled and row.get('label') not in self.class_to_idx:
                raise ValueError(f'Unknown label: {row}')
        self.transform = WEIGHTS.transforms()
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.folder / row['filename']) as im:
            tensor = self.transform(im.convert('RGB'))
        target = self.class_to_idx[row['label']] if self.labeled else -1
        return tensor, target, row['filename']


def build_model(num_classes, pretrained=True, freeze_backbone=False):
    model = models.vit_b_16(weights=WEIGHTS if pretrained else None)
    if freeze_backbone:
        model.requires_grad_(False)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def get_device(name):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(dataset, args, shuffle=False):
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=get_device(args.device).type == 'cuda',
                      worker_init_fn=seed_worker, generator=generator)


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    correct = total = 0
    for images, labels, _ in batches:
        logits = model(images.to(device))
        correct += (logits.argmax(1).cpu() == labels).sum().item()
        total += labels.size(0)
    return correct / total


@torch.no_grad()
def export_predictions(model, batches, device, classes, output):
    model.eval()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    count = 0
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'label'])
        for images, _, filenames in batches:
            predictions = model(images.to(device)).argmax(1).cpu().tolist()
            writer.writerows((name, classes[pred]) for name, pred in zip(filenames, predictions))
            count += len(filenames)
    if count != len(batches.dataset):
        raise RuntimeError('Incomplete predictions')
    temporary.replace(output)
    print(f'Wrote {count:,} predictions to {output}', flush=True)


def train(args):
    if args.epochs < 1:
        raise ValueError('--epochs must be at least 1')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    classes = json.loads((args.data / 'classes.json').read_text())
    if not classes or len(classes) != len(set(classes)):
        raise ValueError('classes.json must contain unique labels')
    train_data = Images(args.data, 'train', classes, augment=True)
    val_data = Images(args.data, 'validation', classes)
    if set(r['filename'] for r in train_data.rows) & set(r['filename'] for r in val_data.rows):
        raise ValueError('Training and validation filenames overlap')
    train_loader, val_loader = loader(train_data, args, True), loader(val_data, args)
    device = get_device(args.device)
    model = build_model(len(classes), not args.from_scratch, args.freeze_backbone).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    args.output.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    print(f'Device: {device}; train={len(train_data)}, validation={len(val_data)}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_backbone:
            model.eval()
            model.heads.train()
        loss_sum = seen = 0
        for step, (images, labels, _) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            seen += len(labels)
            if step % 50 == 0:
                print(f'Epoch {epoch}, batch {step}/{len(train_loader)}, loss={loss_sum / seen:.4f}', flush=True)
        accuracy = evaluate(model, val_loader, device)
        history.append({'epoch': epoch, 'train_loss': loss_sum / seen, 'validation_accuracy': accuracy})
        print(json.dumps(history[-1]), flush=True)
        if accuracy > best:
            best = accuracy
            torch.save({'model_state': model.state_dict(), 'classes': classes, 'architecture': 'vit_b_16',
                        'preprocessing': 'IMAGENET1K_V1', 'epoch': epoch, 'validation_accuracy': accuracy,
                        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.output / 'best.pt')
        scheduler.step()
        (args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    checkpoint = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    export_predictions(model, loader(Images(args.data, 'test', classes), args), device,
                       classes, args.output / 'submission.csv')


def predict(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != 'vit_b_16' or checkpoint.get('preprocessing') != 'IMAGENET1K_V1':
        raise ValueError('Unsupported checkpoint architecture or preprocessing')
    classes = checkpoint['classes']
    if classes != json.loads((args.data / 'classes.json').read_text()):
        raise ValueError('Dataset class order does not match checkpoint')
    device = get_device(args.device)
    model = build_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state'])
    export_predictions(model, loader(Images(args.data, 'test', classes), args), device, classes, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'predict'):
        p = sub.add_parser(command)
        p.add_argument('--data', type=Path, default=Path('contest_data/public'))
        p.add_argument('--batch-size', type=int, default=32)
        p.add_argument('--workers', type=int, default=2)
        p.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:0')
        p.add_argument('--seed', type=int, default=42)
        if command == 'train':
            p.add_argument('--output', type=Path, default=Path('runs/vit'))
            p.add_argument('--epochs', type=int, default=5)
            p.add_argument('--lr', type=float, default=3e-5)
            p.add_argument('--weight-decay', type=float, default=0.05)
            p.add_argument('--freeze-backbone', action='store_true', help='Train only the classifier')
            p.add_argument('--from-scratch', action='store_true', help='Offline smoke tests only; disables pretrained weights')
        else:
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--output', type=Path, default=Path('submission.csv'))
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers nonnegative')
    (train if args.command == 'train' else predict)(args)


if __name__ == '__main__':
    main()
