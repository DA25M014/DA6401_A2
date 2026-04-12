"""Create the full W&B report for DA6401 Assignment 2."""

import wandb_workspaces.reports.v2 as wr

ENTITY = "da25m014-iitm"
PROJECT = "da6401-assignment2"

report = wr.Report(
    project=PROJECT,
    entity=ENTITY,
    title="DA6401 Assignment 2 : Visual Perception Pipeline",
    description="W&B Report covering Classification, Localization, Segmentation and Meta-Analysis.",
)

# Define run sets (no filters - configure manually in UI)
def rs(name):
    return wr.Runset(project=PROJECT, entity=ENTITY, name=name)

report.blocks = [
    # Section 2.1 - BatchNorm Effect
    wr.H1("2.1 The Regularization Effect of BatchNorm"),
    wr.P(
        "Two identical VGG11 models trained — one with BatchNorm, one without — for 20 epochs. "
        "Pre-ReLU activations of the 3rd convolutional layer tracked every epoch. "
        "BatchNorm constrains the activation distribution, preventing activation drift and enabling faster, more stable convergence."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 2")],
        panels=[
            wr.LinePlot(title="Conv3 Activation Std per Epoch", x="epoch", y=["cls/conv3_activation_std"]),
            wr.LinePlot(title="train_loss, val_loss", x="epoch", y=["cls/train_loss", "cls/val_loss"]),
            wr.LinePlot(title="Validation F1", x="epoch", y=["cls/macro_f1"]),
        ],
    ),
    wr.P(
        "With BatchNorm, the 3rd convolutional layer's activation standard deviation stays tightly bounded (~0.98) "
        "across all 20 epochs. Without BatchNorm, the std collapses to ~0.09, indicating that activations are pushed "
        "into the zero region of ReLU, creating dead neurons that permanently stop learning.\n\n"
        "This drift has two consequences: (1) later layers must continuously readapt to changing input distributions, "
        "slowing convergence — our with-BN model reached F1=0.51 while without-BN plateaued at 0.49 in the same 20 "
        "epochs; (2) the collapsing variance means most pre-activations fall below zero, where ReLU outputs zero "
        "gradient — the dying ReLU problem.\n\n"
        "BatchNorm also acts as an implicit regularizer (each mini-batch's statistics inject noise), reducing the "
        "generalization gap from -0.76 (without BN) to -0.02 (with BN). This stabilization permits higher learning "
        "rates — we observed that lr=1e-3 converges stably with BN but diverges without it."
    ),

    # Section 2.2 - Dropout Ablation
    wr.H1("2.2 Internal Dynamics — Dropout Ablation"),
    wr.P(
        "Three runs: No Dropout (p=0.0), Custom Dropout p=0.2, and Custom Dropout p=0.5. "
        "Training and validation loss curves overlaid to observe how dropout controls the generalization gap. "
        "Custom implementation uses inverted dropout scaling (divide by 1-p at train time)."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 3")],
        panels=[
            wr.LinePlot(title="Training Loss — All Dropout Configs", x="epoch", y=["cls/train_loss"]),
            wr.LinePlot(title="Generalization Gap (train - val loss)", x="epoch", y=["cls/generalization_gap"]),
            wr.LinePlot(title="Validation Loss — All Dropout Configs", x="epoch", y=["cls/val_loss"]),
            wr.LinePlot(title="Validation F1", x="epoch", y=["cls/macro_f1"]),
        ],
    ),
    wr.P(
        "Without dropout (p=0.0), the model memorizes training data — train loss drops rapidly to ~1.1 while "
        "validation loss plateaus at ~1.8, creating a generalization gap of -0.69. This indicates severe overfitting: "
        "the 4096-dim FC layers contain ~90% of parameters and can easily memorize the 6000 training images.\n\n"
        "With Custom Dropout p=0.5, training loss decreases more slowly (the model sees only half its neurons per "
        "forward pass) but validation loss tracks it more closely. The gap stays near +0.01, showing dropout forces "
        "the network to learn redundant, distributed representations rather than relying on specific neuron "
        "co-activations.\n\n"
        "p=0.2 strikes a middle ground — it retains enough capacity for efficient learning (F1=0.60) while "
        "introducing sufficient stochasticity to reduce overfitting (gap=-0.38). Our inverted dropout implementation "
        "(scaling by 1/(1-p) during training) ensures expected activation magnitudes remain constant, making the "
        "transition between train and eval modes seamless."
    ),

    # Section 2.3 - Transfer Learning
    wr.H1("2.3 Transfer Learning Showdown — Segmentation"),
    wr.P(
        "Three strategies on the UNet segmentation task: (1) Frozen Encoder, (2) Partial Fine-Tuning "
        "(blocks 1-3 frozen), (3) Full Fine-Tuning. Encoder initialized from pretrained classifier."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 5")],
        panels=[
            wr.LinePlot(title="Validation Dice Score", x="epoch", y=["seg/dice_score"]),
            wr.LinePlot(title="Training Loss", x="epoch", y=["seg/train_loss"]),
            wr.LinePlot(title="Validation Loss", x="epoch", y=["seg/val_loss"]),
            wr.LinePlot(title="Pixel Accuracy", x="epoch", y=["seg/pixel_accuracy"]),
        ],
    ),
    wr.H2("Empirical Comparison"),
    wr.P(
        "Convergence Speed: Full fine-tuning converges fastest — reaching Dice > 0.83 by epoch 5 — because all "
        "encoder weights adapt to segmentation-specific features immediately. Partial fine-tuning is slightly slower "
        "(Dice > 0.83 by epoch 8) as only blocks 4-5 adapt. The frozen encoder converges slowest, reaching "
        "Dice ~0.83 only after 15 epochs since the decoder must learn to work with fixed features.\n\n"
        "Training Stability: Frozen encoder shows the most stable training curves (lowest variance between "
        "epochs) because fewer parameters update, reducing gradient noise. Full fine-tuning shows slightly more "
        "oscillation but converges to a better optimum.\n\n"
        "Computational Time: Frozen encoder is fastest per epoch as backward pass skips the encoder entirely. "
        "Full fine-tuning is ~1.3x slower due to full gradient computation through all encoder parameters.\n\n"
        "Final Performance: Full fine-tuning achieves the highest Dice score (0.850), followed by partial "
        "(0.837), then frozen (0.830). The ~2% gap between frozen and full demonstrates that the "
        "classification-trained encoder features are not perfectly transferable to pixel-level segmentation "
        "without adaptation."
    ),
    wr.H2("Theoretical Justification"),
    wr.P(
        "VGG11's convolutional hierarchy learns progressively abstract features: blocks 1-2 extract generic "
        "low-level features (edges, color gradients) that transfer well across tasks, while blocks 4-5 encode "
        "high-level, task-specific patterns (breed-specific textures for classification vs. boundary delineation "
        "for segmentation).\n\n"
        "When frozen, the encoder provides features optimized for classification — global, discriminative patterns "
        "averaged over the spatial extent. Segmentation requires dense, spatially precise features at every pixel. "
        "This domain gap means the decoder must compensate alone, limiting performance.\n\n"
        "Unfreezing later blocks allows the encoder to learn segmentation-specific feature representations: sharper "
        "boundary responses, texture-aware activations, and skip connections that preserve fine spatial detail. The "
        "gradient signal from the Dice loss propagates through these unfrozen layers, directly optimizing the "
        "features for pixel-wise overlap rather than class discrimination.\n\n"
        "Partial fine-tuning works well because early blocks (1-3) already capture universal features (Gabor-like "
        "edges, color blobs) that any vision task needs. Only the deeper, task-specific layers need re-learning."
    ),

    # Section 2.4 - Feature Maps
    wr.H1("2.4 Inside the Black Box — Feature Maps"),
    wr.P(
        "Single test image passed through the trained classifier. Feature maps from the 1st conv layer and the "
        "last conv layer (block5). Early layers detect edges; deep layers encode semantic content."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 1")],
        panels=[
            wr.MediaBrowser(media_keys=["Q2.4/input_image"]),
            wr.MediaBrowser(media_keys=["Q2.4/first_conv_feature_maps"]),
            wr.MediaBrowser(media_keys=["Q2.4/last_conv_feature_maps"]),
        ],
    ),
    wr.P(
        "The first convolutional layer (64 channels, 224x224) responds to low-level visual primitives: oriented "
        "edges at various angles, color channel differences, and intensity gradients. Each filter acts as a simple "
        "pattern detector with a 3x3 receptive field.\n\n"
        "The last convolutional layer (block5, 512 channels, 14x14) encodes high-level semantic concepts: entire "
        "face regions, ear shapes, body outlines. The spatial resolution has decreased 16x through pooling, but each "
        "pixel now represents a 92x92 receptive field in the original image.\n\n"
        "This progression — from localized, generic edge detectors to spatially coarse but semantically rich "
        "representations — is the fundamental mechanism of hierarchical feature learning in deep CNNs. Each pooling "
        "layer trades spatial precision for representational power by composing lower-level features into "
        "higher-level concepts."
    ),

    # Section 2.5 - Object Detection
    wr.H1("2.5 Object Detection — Confidence & IoU"),
    wr.P(
        "10 validation images with ground truth (green) and predicted (red) bounding boxes. IoU computed per sample "
        "in [cx, cy, w, h] pixel space. Failures flagged at IoU < 0.3."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 4")],
        panels=[
            wr.WeavePanelSummaryTable(table_name="bbox_predictions"),
        ],
    ),
    wr.P(
        "Failure Analysis: Images with ground truth boxes covering the entire image [112, 112, 224, 224] — "
        "tightly-cropped pet portraits — show the lowest IoU scores. Our model predicts a smaller, face-focused "
        "box because it learned from training examples where heads occupy a subregion of the image.\n\n"
        "Images where the pet blends into the background (similar colors, low contrast) also produce spatially "
        "offset predictions. The model performs best on well-framed, high-contrast images where the pet's head is "
        "clearly distinct from the background. This suggests the regression head has learned a strong prior for "
        "centered, medium-sized bounding boxes but struggles with extreme scales and low-contrast scenarios."
    ),

    # Section 2.6 - Segmentation Evaluation
    wr.H1("2.6 Segmentation Evaluation — Dice vs Pixel Accuracy"),
    wr.P(
        "5 sample predictions: original, ground truth trimap, predicted trimap. Pixel Accuracy appears "
        "deceptively high due to background class dominance."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 6")],
        panels=[
            wr.WeavePanelSummaryTable(table_name="segmentation_samples"),
        ],
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 1b")],
        panels=[
            wr.LinePlot(title="val_pixel_acc, val_dice", x="epoch", y=["seg/pixel_accuracy", "seg/dice_score"]),
        ],
    ),
    wr.P(
        "Pixel Accuracy measures the fraction of correctly classified pixels:\n\n"
        "PixAcc = (TP + TN) / (TP + TN + FP + FN)\n\n"
        "In Oxford-IIIT Pet trimaps, background pixels typically constitute 60-70% of the image. A trivial model "
        "predicting background everywhere achieves PixAcc around 0.65 without learning any meaningful segmentation. "
        "Our model reaches PixAcc = 0.88 at epoch 1 — but this largely reflects correct background prediction.\n\n"
        "Dice Coefficient measures overlap between predicted and ground truth regions:\n\n"
        "Dice = 2 * |P intersection G| / (|P| + |G|)\n\n"
        "Unlike Pixel Accuracy, Dice gives equal weight to each class regardless of pixel count. If the model "
        "completely misses the foreground, Dice drops to 0 even when Pixel Accuracy remains high "
        "from correct background predictions.\n\n"
        "This is why our val_dice starts at ~0.80 and rises to 0.85, while val_pixel_acc starts at 0.88 and rises "
        "to 0.91. The apparent gap reflects Dice's sensitivity to the minority foreground class that Pixel Accuracy "
        "obscures. For highly imbalanced segmentation tasks like pet trimaps, Dice is the superior evaluation metric "
        "because it directly measures how well the model segments the pet from the background."
    ),

    # Section 2.7 - Novel Images
    wr.H1("2.7 The Final Pipeline Showcase — In-the-Wild Images"),
    wr.P(
        "Three novel internet images passed through the complete multitask pipeline: breed classification, "
        "bounding box localization, and segmentation mask simultaneously."
    ),
    wr.PanelGrid(
        runsets=[rs("Run set 7")],
        panels=[
            wr.WeavePanelSummaryTable(table_name="novel_images_showcase"),
        ],
    ),
    wr.P(
        "The pipeline generalizes well to common breeds in standard poses, with the bounding box typically "
        "capturing the subject accurately when centered. However, performance degrades for unusual viewpoints, "
        "off-center subjects, and non-standard lighting, leading to poorer localization.\n\n"
        "The U-Net struggles most under distribution shifts, with boundary regions frequently misclassified in "
        "complex backgrounds. The black-and-white pug image is particularly challenging — the grayscale input "
        "loses color information that the model relies on for breed discrimination, yet the segmentation still "
        "produces a reasonable foreground mask due to the strong contrast.\n\n"
        "The golden retriever on rocks tests the model with a complex outdoor background. The segmentation "
        "must distinguish golden fur from similarly-toned rocks, creating boundary artifacts."
    ),

    # Section 2.8 - Meta Analysis
    wr.H1("2.8 Meta-Analysis and Retrospective Reflection"),
    wr.P("Comprehensive evaluation of the unified multitask pipeline across all three tasks."),
    wr.PanelGrid(
        runsets=[rs("Run set 8")],
        panels=[
            wr.WeavePanelSummaryTable(table_name="final_metrics_table"),
            wr.WeavePanelSummaryTable(table_name="per_class_f1_table"),
            wr.LinePlot(title="Localization Accuracy vs IoU Threshold", x="loc/iou_threshold", y=["loc/accuracy_at_threshold"]),
            wr.LinePlot(title="Segmentation — Fraction Above Dice Threshold", x="seg/dice_threshold", y=["seg/fraction_above_threshold"]),
        ],
    ),
    wr.PanelGrid(
        runsets=[rs("Run set all")],
        panels=[
            wr.LinePlot(title="Train vs Val Loss for All Runs", x="_step", y=["cls/train_loss", "cls/val_loss", "seg/train_loss", "seg/val_loss", "loc/train_loss", "loc/val_loss"]),
        ],
    ),
    wr.PanelGrid(
        runsets=[rs("Run set seg")],
        panels=[
            wr.LinePlot(title="Segmentation - Train vs Val Loss", x="epoch", y=["seg/train_loss", "seg/val_loss"]),
        ],
    ),
    wr.PanelGrid(
        runsets=[rs("Run set loc")],
        panels=[
            wr.LinePlot(title="Localization - Val IoU and Acc", x="epoch", y=["loc/mean_iou", "loc/acc@0.5", "loc/acc@0.75"]),
        ],
    ),

    wr.H2("Architectural Reflection — Task 1: Classification"),
    wr.P(
        "BatchNorm after every convolutional layer proved essential for training stability. Our Q2.1 ablation "
        "showed that without BN, the classifier plateaued at F1=0.49 vs 0.51 with BN in just 20 epochs — and "
        "more critically, the conv3 activation std collapsed to 0.09 without BN vs staying at 0.98 with BN, "
        "indicating widespread dying ReLU neurons.\n\n"
        "In the multi-task context, BN serves a dual role: it normalizes the encoder's feature distributions, "
        "ensuring that gradients from all three task heads (classification CE, localization MSE+IoU, segmentation "
        "CE+Dice) operate on comparable scales.\n\n"
        "Custom Dropout at p=0.5 in the FC layers successfully reduced overfitting (Q2.2: the generalization gap "
        "shrank from -0.69 without dropout to +0.01 with p=0.5). However, dropout was NOT applied in the "
        "convolutional encoder — the convolutional layers have far fewer parameters per spatial position and benefit "
        "from weight sharing, making them less prone to memorization than the 4096-dim FC layers."
    ),

    wr.H2("Encoder Adaptation — Task 2: Localization"),
    wr.P(
        "The VGG11 backbone was fine-tuned for localization using differential learning rates (encoder at 10x lower "
        "LR than the regression head). Our Q2.3 transfer learning ablation on segmentation demonstrated that "
        "freezing the encoder limited Dice to ~0.830, while full fine-tuning reached 0.850 — confirming that "
        "classification-optimized features are not perfectly transferable to dense prediction tasks.\n\n"
        "Our multi-task architecture uses separate encoders for each task (cls_encoder, loc_encoder, seg_encoder) "
        "rather than a single shared backbone. This design choice eliminates task interference — localization's MSE "
        "gradients cannot corrupt classification features, and vice versa. The trade-off is 3x parameter count, but "
        "given VGG11's moderate size, this is feasible and produces the best results."
    ),

    wr.H2("Loss Formulation — Task 3: Segmentation"),
    wr.P(
        "For segmentation, we used CrossEntropyLoss combined with a soft Dice loss:\n\n"
        "L_total = L_CE + L_Dice\n\n"
        "CE provides stable per-pixel gradients throughout training — critical for the early epochs when predictions "
        "are nearly random. The Dice component directly optimizes the evaluation metric and counteracts class "
        "imbalance: it weights each class equally regardless of pixel count, preventing the model from learning the "
        "trivial all-background solution.\n\n"
        "Our Q2.6 analysis confirmed the importance of this combination: Pixel Accuracy (dominated by background) "
        "reached 0.91, while Dice (foreground-sensitive) reached 0.85 — the gap reflecting the residual challenge "
        "of precise boundary delineation.\n\n"
        "The chosen loss was effective — achieving Dice > 0.83 across all freeze strategies. A potential improvement "
        "would be class-weighted CE (assigning higher weight to the minority foreground and boundary classes) or "
        "Focal Loss to further address the pixel imbalance."
    ),
]

report.save()
print(f"\nReport saved! URL: {report.url}")
