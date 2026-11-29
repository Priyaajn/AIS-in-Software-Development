
import numpy as np


class ArtificialImmuneSystem:

    def __init__(self, n_clones=10, mutation_rate=0.1, n_generations=50):
        self.n_clones = n_clones
        self.mutation_rate = mutation_rate
        self.n_generations = n_generations

    def affinity(self, antibody, antigen):
        return -np.linalg.norm(antibody - antigen)

    def clone_and_mutate(self, antibody):
        clones = [
            antibody + np.random.normal(
                0,
                self.mutation_rate,
                size=antibody.shape
            )
            for _ in range(self.n_clones)
        ]
        return clones

    def fit(self, X, y):
        self.memory_cells = []

        for cls in np.unique(y):
            class_samples = X[y == cls]
            antibody = np.mean(class_samples, axis=0)

            for _ in range(self.n_generations):
                clones = self.clone_and_mutate(antibody)

                affinities = [
                    np.mean([
                        self.affinity(clone, sample)
                        for sample in class_samples
                    ])
                    for clone in clones
                ]

                antibody = clones[np.argmax(affinities)]

            self.memory_cells.append((cls, antibody))

    def predict(self, X):
        predictions = []

        for sample in X:
            affinities = [
                self.affinity(antibody, sample)
                for cls, antibody in self.memory_cells
            ]

            best_match = np.argmax(affinities)
            predictions.append(
                self.memory_cells[best_match][0]
            )

        return np.array(predictions)
