import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from tqdm import tqdm


def find_optimal_k(data, max_k=10):
    scores = []

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, n_init=10)
        model.fit(data)
        labels = model.labels_
        scores.append(silhouette_score(data, labels))


    best_k = scores.index(max(scores)) + 2
    return best_k


def my_kmeans(X, k, num_iters, tol, point_size):
    np.random.seed(42)

    colors = ['purple', 'dodgerblue', 'gold', 'green', 'red', 'cyan', 'brown']

    centroid_ids = np.random.choice(X.shape[0], k, replace=False)
    centroids = X[centroid_ids]

    for i in tqdm(range(num_iters)):

        clusters = {i: [] for i in range(k)}

        for x in X:
            distances = np.linalg.norm(centroids - x, axis=1)
            cluster_idx = distances.argmin()
            clusters[cluster_idx].append(x)

        new_centroids = {}
        for cluster in clusters:
            if len(clusters[cluster]) == 0:
                new_centroids[cluster] = centroids[cluster]
            else:
                new_centroids[cluster] = np.mean(clusters[cluster], axis=0)

        new_centroids = dict(sorted(new_centroids.items()))
        new_centroids = np.array(list(new_centroids.values()))

        plt.clf()

        for cluster in clusters:
            points = np.asarray(clusters[cluster])
            if len(points) > 0:
                plt.scatter(points[:, 0], points[:, 1],
                            s=point_size,
                            c=colors[cluster % len(colors)])

        plt.pause(1.5)


        plt.scatter(new_centroids[:, 0], new_centroids[:, 1],
                    s=250,
                    marker='X',
                    c='black',
                    edgecolors='yellow')

        plt.pause(2)

        shift = np.linalg.norm(new_centroids - centroids)

        if shift <= tol:
            plt.scatter(new_centroids[:, 0], new_centroids[:, 1],
                        s=350,
                        marker='X',
                        c='darkred',
                        edgecolors='white')
            plt.pause(5)
            break

        centroids = new_centroids.copy()

    return centroids, clusters


def main():
    X, y = load_iris(return_X_y=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = find_optimal_k(X_scaled)
    print(f"optimal K = {k}")

    X_2d = PCA(n_components=2).fit_transform(X_scaled)

    plt.ion()

    centroids, clusters = my_kmeans(X_2d, k, num_iters=100, tol=1e-4, point_size=15)


if __name__ == "__main__":
    main()