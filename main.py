import argparse
import random

import numpy as np

from fuzzy_clustering import FCM
from visualization import draw_model_2d


def main():
    parser = argparse.ArgumentParser(description="Cluster random 2D points with FCM.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="write plot.html without opening a browser",
    )
    args = parser.parse_args()

    random.seed(42)
    data = [[random.randint(1, 100), random.randint(1, 100)] for _ in range(1000)]
    X = np.array(data)
    fcm = FCM(n_clusters=5, m=2, max_iter=15, random_state=42)
    predicted_membership = fcm.learn(X)
    print("u:\n")
    print(predicted_membership)
    print("\n\n")
    draw_model_2d(
        fcm, data=X, membership=predicted_membership, show_figure=not args.no_show
    )


if __name__ == "__main__":
    main()
