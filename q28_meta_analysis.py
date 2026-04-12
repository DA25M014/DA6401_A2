"""Q2.8 Meta-Analysis — logs final metrics table, per-class F1, and threshold curves."""

import sys, os
sys.path.insert(0, ".")

import numpy as np
import torch
import wandb
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from data.pets_dataset import OxfordIIITPetDataset, get_val_transforms, IMG_SIZE
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet


def compute_iou(pred_box, gt_box, eps=1e-6):
    px1 = pred_box[0] - pred_box[2] / 2
    py1 = pred_box[1] - pred_box[3] / 2
    px2 = pred_box[0] + pred_box[2] / 2
    py2 = pred_box[1] + pred_box[3] / 2
    gx1 = gt_box[0] - gt_box[2] / 2
    gy1 = gt_box[1] - gt_box[3] / 2
    gx2 = gt_box[0] + gt_box[2] / 2
    gy2 = gt_box[1] + gt_box[3] / 2
    ix1 = max(px1, gx1); iy1 = max(py1, gy1)
    ix2 = min(px2, gx2); iy2 = min(py2, gy2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_p = max(0, px2 - px1) * max(0, py2 - py1)
    area_g = max(0, gx2 - gx1) * max(0, gy2 - gy1)
    return inter / (area_p + area_g - inter + eps)


def dice_score(pred, target, num_classes=3, eps=1e-6):
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    dice = 0.0
    for c in range(num_classes):
        p = (pred_flat == c).float()
        t = (target_flat == c).float()
        inter = (p * t).sum()
        dice += (2 * inter + eps) / (p.sum() + t.sum() + eps)
    return (dice / num_classes).item()


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data_root = "data/oxford-iiit-pet"

    wandb.init(project="da6401-assignment2", name="Q2.8-meta-analysis")

    # Load val dataset
    val_ds = OxfordIIITPetDataset(data_root, split="trainval", transform=get_val_transforms())
    # Use same split as training
    n = len(val_ds)
    n_val = int(n * 0.15)
    n_train = n - n_val
    generator = torch.Generator().manual_seed(42)
    perm = torch.randperm(n, generator=generator).tolist()
    val_indices = perm[n_train:]
    val_ds.samples = [val_ds.samples[i] for i in val_indices]
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    # --- Classification metrics ---
    print("Evaluating classifier...")
    clf = VGG11Classifier(num_classes=37).to(device)
    ckpt = torch.load("checkpoints/classifier.pth", map_location=device, weights_only=False)
    clf.load_state_dict(ckpt.get("state_dict", ckpt))
    clf.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"]
            logits = clf(images)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    accuracy = (all_preds == all_labels).mean()

    # Per-class F1
    breed_names = sorted(set([s["breed"] for s in val_ds.samples])) if hasattr(val_ds.samples[0], "__getitem__") and "breed" in val_ds.samples[0] else [f"class_{i}" for i in range(37)]

    # Try to get breed names from dataset
    try:
        breed_names = val_ds.class_names
    except:
        breed_names = [
            "Abyssinian", "American_Bulldog", "American_Pit_Bull_Terrier", "Basset_Hound",
            "Beagle", "Bengal", "Birman", "Bombay", "Boxer", "British_Shorthair",
            "Chihuahua", "Egyptian_Mau", "English_Cocker_Spaniel", "English_Setter",
            "German_Shorthaired", "Great_Pyrenees", "Havanese", "Japanese_Chin",
            "Keeshond", "Leonberger", "Maine_Coon", "Miniature_Pinscher", "Newfoundland",
            "Persian", "Pomeranian", "Pug", "Ragdoll", "Russian_Blue",
            "Saint_Bernard", "Samoyed", "Scottish_Terrier", "Shiba_Inu",
            "Siamese", "Sphynx", "Staffordshire_Bull_Terrier", "Wheaten_Terrier",
            "Yorkshire_Terrier",
        ]

    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    f1_table = wandb.Table(columns=["breed", "f1_score"])
    for i, name in enumerate(breed_names):
        if i < len(per_class_f1):
            f1_table.add_data(name, round(float(per_class_f1[i]), 4))
    wandb.log({"per_class_f1_table": f1_table})
    print(f"  Classification Accuracy: {accuracy:.4f}, Macro F1: {macro_f1:.4f}")

    # --- Localization metrics ---
    print("Evaluating localizer...")
    loc = VGG11Localizer().to(device)
    ckpt = torch.load("checkpoints/localizer.pth", map_location=device, weights_only=False)
    loc.load_state_dict(ckpt.get("state_dict", ckpt))
    loc.eval()

    ious = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            bboxes = batch["bbox"]
            has_bbox = batch["has_bbox"]
            pred = loc(images)
            for i in range(pred.size(0)):
                if has_bbox[i]:
                    ious.append(compute_iou(pred[i].cpu().numpy(), bboxes[i].numpy()))

    ious = np.array(ious)
    mean_iou = ious.mean()
    acc_50 = (ious >= 0.5).mean()
    acc_75 = (ious >= 0.75).mean()
    print(f"  Localization mIoU: {mean_iou:.4f}, Acc@0.5: {acc_50:.4f}, Acc@0.75: {acc_75:.4f}")

    # IoU threshold curve
    thresholds = np.arange(0.05, 0.96, 0.05)
    for t in thresholds:
        acc_t = (ious >= t).mean()
        wandb.log({"loc/iou_threshold": t, "loc/accuracy_at_threshold": acc_t})

    # --- Segmentation metrics ---
    print("Evaluating segmenter...")
    seg = VGG11UNet(num_classes=3).to(device)
    ckpt = torch.load("checkpoints/unet.pth", map_location=device, weights_only=False)
    seg.load_state_dict(ckpt.get("state_dict", ckpt))
    seg.eval()

    dice_scores = []
    pixel_accs = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            masks = batch["trimap"].to(device)
            logits = seg(images)
            preds = logits.argmax(dim=1)
            for i in range(preds.size(0)):
                dice_scores.append(dice_score(preds[i], masks[i]))
                pixel_accs.append((preds[i] == masks[i]).float().mean().item())

    dice_scores = np.array(dice_scores)
    pixel_accs = np.array(pixel_accs)
    mean_dice = dice_scores.mean()
    dice_above_08 = (dice_scores >= 0.8).mean()
    mean_pixacc = pixel_accs.mean()
    print(f"  Segmentation Dice: {mean_dice:.4f}, Dice>0.8: {dice_above_08:.4f}, PixAcc: {mean_pixacc:.4f}")

    # Dice threshold curve
    thresholds_d = np.arange(0.05, 0.96, 0.05)
    for t in thresholds_d:
        frac = (dice_scores >= t).mean()
        wandb.log({"seg/dice_threshold": t, "seg/fraction_above_threshold": frac})

    # --- Final metrics table ---
    metrics_table = wandb.Table(columns=["Task", "Metric", "Score"])
    metrics_table.add_data("Classification", "Accuracy", round(float(accuracy), 4))
    metrics_table.add_data("Classification", "Macro F1", round(float(macro_f1), 4))
    metrics_table.add_data("Localization", "Mean IoU", round(float(mean_iou), 4))
    metrics_table.add_data("Localization", "Acc @ IoU >= 0.50", round(float(acc_50), 4))
    metrics_table.add_data("Localization", "Acc @ IoU >= 0.75", round(float(acc_75), 4))
    metrics_table.add_data("Segmentation", "Mean Dice", round(float(mean_dice), 4))
    metrics_table.add_data("Segmentation", "Dice > 0.8 (frac)", round(float(dice_above_08), 4))
    metrics_table.add_data("Segmentation", "Pixel Accuracy", round(float(mean_pixacc), 4))
    wandb.log({"final_metrics_table": metrics_table})

    print("\nAll Q2.8 data logged to W&B.")
    wandb.finish()


if __name__ == "__main__":
    main()
