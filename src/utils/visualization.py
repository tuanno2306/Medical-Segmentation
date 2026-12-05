"""Render the highest- and lowest-Dice examples."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_examples(dataset, predictions, scores, path):
    ranked = sorted(range(len(scores)), key=lambda idx: scores[idx]["dice"])
    low_count = min(5, (len(ranked) + 1) // 2)
    high_count = min(5, len(ranked) - low_count)
    examples = [
        (f"Lowest #{rank}", idx)
        for rank, idx in enumerate(ranked[:low_count], start=1)
    ]
    examples.extend(
        (f"Highest #{rank}", idx)
        for rank, idx in enumerate(reversed(ranked[len(ranked) - high_count:]), start=1)
    )
    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.4 * len(examples)),
                             squeeze=False, layout="constrained")
    for (label, idx), row in zip(examples, axes):
        image, target = dataset[idx]
        if dataset.rgb_mean is not None:
            image = (image * dataset.rgb_std + dataset.rgb_mean).clamp(0, 1)
        score = scores[idx]
        row[0].imshow(image.permute(1, 2, 0))
        row[0].set_title(f"{label} Dice\n{score['filename']}", fontsize=9)
        row[1].imshow(target[0], cmap="gray", vmin=0, vmax=1)
        row[1].set_title("Ground truth")
        row[2].imshow(predictions[idx], cmap="gray", vmin=0, vmax=1)
        row[2].set_title(f"Prediction | Dice {score['dice']:.3f}, IoU {score['iou']:.3f}")
        for ax in row:
            ax.axis("off")
    fig.savefig(path, dpi=160)
    plt.close(fig)
