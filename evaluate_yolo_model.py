from pathlib import Path
import yaml
import torch
from ultralytics.models.yolo import YOLO
from torchvision import datasets

from custom_metrics import get_classification_metrics
from torchmetrics import ConfusionMatrix
import matplotlib.pyplot as plt
import seaborn as sns


import wandb



def evaluate_yolo_classifier(model_path: str, dataset: datasets.ImageFolder):
    """
    Evaluates a YOLO classification model using torchvision.datasets.ImageFolder
    for class discovery and label mapping. Only image paths are passed to YOLO.
    """
    # 1. Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Load YOLO model
    model = YOLO(model_path)
    model.to(device)
    print(f"Successfully loaded model from {model_path}")

    # 3. Load dataset (ImageFolder gives us class mapping + image paths)
    image_paths = [path for path, _ in dataset.samples]
    true_labels = [label for _, label in dataset.samples]
    class_to_idx = dataset.class_to_idx

    print(f"Found {len(image_paths)} images across {len(class_to_idx)} classes.")
    print("Class mapping:", class_to_idx)

    if not image_paths:
        raise FileNotFoundError("No images found in the provided dataset.")

    # 4. Run YOLO predictions on all image paths
    print("\nStarting evaluation...")
    results = model.predict(image_paths, verbose=False, device=device)

    # 5. Extract top-1 predicted classes
    predicted_classes = [res.probs.top1 for res in results]  # type: ignore

    targets = torch.tensor(true_labels)
    preds = torch.tensor(predicted_classes)

    return preds, targets



def evaluate_and_logs_preds_targets(preds, targets, class_to_idx):

    metrics = get_classification_metrics(num_classes=len(class_to_idx))
    metrics.update(preds, targets)
    computed_metrics = metrics.compute()

    cm = ConfusionMatrix(task="multiclass", num_classes=len(class_to_idx))
    cm.update(preds, targets)
    confusion_matrix = cm.compute().cpu().numpy()
    print("\nConfusion Matrix:")
    print(confusion_matrix)

    print("\nEvaluation Metrics:")
    for metric_name, value in computed_metrics.items():
        print(f"{metric_name}: {value:.4f}")


    # log the metrics collection to wandb as run summary
    for metric_name, value in computed_metrics.items():
        wandb.summary[metric_name] = value.item()
    
    # use preds and targets to compute a wandb confusion matrix
    wandb_cm = wandb.plot.confusion_matrix(
        y_true=targets.tolist(),
        preds=preds.tolist(),
        class_names=list(class_to_idx.keys())
    )
    wandb.log({"confusion_matrix": wandb_cm})

    # log confusion matrix as image
    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix, annot=True, fmt='d',
                xticklabels=list(class_to_idx.keys()),
                yticklabels=list(class_to_idx.keys()),
                cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    
    # Log the figure to wandb and then close it
    wandb.log({"confusion_matrix_image": wandb.Image(fig)})


    plt.close(fig)



def main():
    pass


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate a YOLO classification model using ImageFolder.")
    parser.add_argument("--model-train-dir", type=Path, required=True, help="Path to the YOLO model dir.")
    parser.add_argument("--test_data_dir", type=Path, default=Path('./datasets/knee-oa-5classes/test'), help="Path to the test dataset (ImageFolder format).")
    args = parser.parse_args()

    # Load dataset using ImageFolder
    dataset = datasets.ImageFolder(root=str(args.test_data_dir))

    model_weights = args.model_train_dir / "weights" / "best.pt"
    train_config = yaml.safe_load(
        (args.model_train_dir / "args.yaml").read_text()
    )

    run_name = f"eval-{args.model_train_dir.name}"
    preds, targets = evaluate_yolo_classifier(str(model_weights), dataset)


    # Log results to W&B
    with wandb.init(project="knee-oa-eval", job_type="evaluation", group="yolo", name=run_name):
        # log the model_path as a config parameter
        wandb.config.update(train_config)
        wandb.config.update({'test_data_dir': args.test_data_dir})

        evaluate_and_logs_preds_targets(preds, targets, dataset.class_to_idx)
