from src.utils.visualization import plot_training_history


def main():
    plot_training_history(
        history_path="outputs/runs/unet_full_metrics/logs/history.csv",
        output_dir="outputs/runs/unet_full_metrics/plots"
    )


if __name__ == "__main__":
    main()
