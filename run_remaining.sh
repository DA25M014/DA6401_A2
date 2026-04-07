#!/bin/bash
set -e
cd ~/da6401_a2
source venv/bin/activate
ulimit -n 4096

echo "=== STEP 1: Localization ==="
python train.py --task localization --epochs 80 --lr 5e-4 --batch-size 32 --workers 0 --project da6401-assignment2 --run-name loc-main --pretrained-encoder checkpoints/classifier.pth

echo "=== STEP 2: Segmentation ==="
python train.py --task segmentation --epochs 60 --lr 1e-4 --batch-size 16 --workers 0 --project da6401-assignment2 --run-name Q2.3-seg-finetune --pretrained-encoder checkpoints/classifier.pth

echo "=== STEP 3: Multi-task ==="
python train.py --task multitask --epochs 15 --lr 1e-5 --batch-size 16 --workers 0 --project da6401-assignment2 --run-name mt-finetune

echo "=== STEP 4: Backup checkpoints ==="
cp checkpoints/classifier.pth checkpoints/classifier_backup.pth
cp checkpoints/localizer.pth checkpoints/localizer_backup.pth
cp checkpoints/unet.pth checkpoints/unet_backup.pth

echo "=== STEP 5: Q2.2 Dropout ablations ==="
python train.py --task classification --epochs 40 --lr 5e-4 --dropout 0.0 --batch-size 32 --workers 0 --project da6401-assignment2 --run-name Q2.2-drop0.0
python train.py --task classification --epochs 40 --lr 5e-4 --dropout 0.2 --batch-size 32 --workers 0 --project da6401-assignment2 --run-name Q2.2-drop0.2
python train.py --task classification --epochs 40 --lr 5e-4 --dropout 0.5 --batch-size 32 --workers 0 --project da6401-assignment2 --run-name Q2.2-drop0.5

echo "=== STEP 6: Q2.1 No BatchNorm ==="
python train.py --task classification --epochs 40 --lr 1e-4 --batch-size 32 --workers 0 --project da6401-assignment2 --run-name Q2.1-no-bn --no-batchnorm

echo "=== STEP 7: Q2.3 Freeze ablations ==="
python train.py --task segmentation --epochs 40 --lr 1e-4 --batch-size 16 --workers 0 --project da6401-assignment2 --run-name Q2.3-seg-frozen --pretrained-encoder checkpoints/classifier_backup.pth --freeze-mode full_freeze
python train.py --task segmentation --epochs 40 --lr 1e-4 --batch-size 16 --workers 0 --project da6401-assignment2 --run-name Q2.3-seg-partial --pretrained-encoder checkpoints/classifier_backup.pth --freeze-mode partial

echo "=== STEP 8: Restore backups ==="
cp checkpoints/classifier_backup.pth checkpoints/classifier.pth
cp checkpoints/localizer_backup.pth checkpoints/localizer.pth
cp checkpoints/unet_backup.pth checkpoints/unet.pth

echo "=== ALL TRAINING DONE ==="
