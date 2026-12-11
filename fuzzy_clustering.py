import logging

import numpy as np

EPSILON = 0.00001


def compute_distance_squared(x, c):
    sum_of_sq = 0.0
    for i in range(len(x)):
        sum_of_sq += (x[i] - c[i]) ** 2
    return sum_of_sq


class FCM:
    def __init__(self, n_clusters=2, m=2, max_iter=10, random_state=None):
        """
        n_clusters: number of clusters
        m: weighting parameter
        max_iter: number of iterations
        random_state: optional seed for reproducible initial memberships
        """
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if m <= 1:
            raise ValueError("m must be greater than 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")

        self.n_clusters = n_clusters
        self.cluster_centers_ = None
        self.u = None
        self.m = m
        self.max_iter = max_iter
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)

    def initiate_random_membership(self, num_of_points):
        rng = np.random.default_rng(self.random_state)
        self.u = rng.dirichlet(np.ones(self.n_clusters), size=num_of_points)

    def compute_cluster_centers(self, X):
        centers = []

        for c in range(self.n_clusters):
            weights = self.u[:, c] ** self.m
            weight_sum = weights.sum()
            if weight_sum == 0:
                weight_sum = EPSILON
            centers.append((weights @ X) / weight_sum)

        self.cluster_centers_ = centers
        return centers

    def compute_distances(self, X):
        distances = np.zeros((X.shape[0], len(self.cluster_centers_)), dtype=np.float64)
        for i in range(X.shape[0]):
            for c in range(len(self.cluster_centers_)):
                distances[i][c] = compute_distance_squared(
                    X[i], self.cluster_centers_[c]
                )
        return distances

    def update_membership(self, X):
        distances = self.compute_distances(X)
        exponent = 2.0 / (self.m - 1)

        for i in range(X.shape[0]):
            zero_distance_clusters = np.flatnonzero(distances[i] == 0.0)
            if zero_distance_clusters.size:
                self.u[i] = 0.0
                self.u[i, zero_distance_clusters] = 1.0 / zero_distance_clusters.size
                continue

            for clus in range(len(self.cluster_centers_)):
                distance_ratios = distances[i][clus] / distances[i]
                self.u[i][clus] = np.sum(distance_ratios**exponent) ** -1

    def learn(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional array")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        self.initiate_random_membership(X.shape[0])
        for _ in range(self.max_iter):
            centers = self.compute_cluster_centers(X)
            self.update_membership(X)
        print("centers:\n")
        print(centers)
        print("\n\n")
        return self.u
