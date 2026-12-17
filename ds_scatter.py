import common_train
import matplotlib.pyplot as plt

if __name__ == "__main__":
    print(f"Loading dataset...")
    all_samples = common_train.load_samples_from_csv("../monolith/data/nr_pong_v4/phys/v19", verbose=True)

    x_positions = []
    y_positions = []

    print(f"Extracting positions...")
    for idx in range(len(all_samples)):
        current_sample  = all_samples.iloc[idx]
        x_positions.append(current_sample["ball_x"])
        y_positions.append(current_sample["ball_y"])

    print(f"Extracted {len(x_positions):_} positions")

    plt.scatter(x=x_positions, y=y_positions, marker="+")
    plt.savefig("scatterplot.png")