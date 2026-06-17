import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# === Chaotic Sine Map for Initialization ===
def sine_chaotic_map(size, mu=0.99):
    x = np.random.rand()
    chaos = []
    for _ in range(size):
        x = mu * np.sin(np.pi * x)
        chaos.append(x)
    return np.array(chaos)

# === Fitness Function (1 - accuracy) ===
def fitness_function(solution, X, y):
    selected = np.where(solution > 0.5)[0]
    if len(selected) == 0:
        return 1
    X_new = X[:, selected]
    X_train, X_test, y_train, y_test = train_test_split(X_new, y, test_size=0.3)
    clf = SVC()
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return 1 - accuracy_score(y_test, pred)

# === Full SC-DBO + GA Hybrid Algorithm ===
def sc_dbo_ga(X, y, num_agents=50, max_iter=10):
    dim = X.shape[1]
    lb, ub = 0, 1

    positions = np.array([sine_chaotic_map(dim) for _ in range(num_agents)])
    velocities = np.copy(positions)

    best_fit = float("inf")
    best_pos = None
    worst_pos = None

    for t in range(max_iter):
        fitnesses = np.array([fitness_function(pos, X, y) for pos in positions])
        best_idx = np.argmin(fitnesses)
        worst_idx = np.argmax(fitnesses)
        best_pos = positions[best_idx]
        worst_pos = positions[worst_idx]
        best_fit = fitnesses[best_idx]
        R = 1 - t / max_iter

        for i in range(num_agents):
            x = positions[i]
            x_prev = velocities[i]
            Δ = 1 if np.random.rand() > 0.5 else -1
            k, b, S = 0.1, 0.3, 0.5
            r4 = np.random.rand()
            # print(r4)
            if r4 < 0.2:
                # Equation (1): Ball Rolling
                # x_i(t+1) = x_i(t) + Δ * k * x_i(t-1) + b * |x_i(t) − Xw|
                delta_x = np.abs(x - worst_pos)
                x_new = x + Δ * k * x_prev + b * delta_x

            elif r4 < 0.4:
                # Equation (2): Dancing Behavior
                # x_i(t+1) = x_i(t) + tan(θ) * |x_i(t) − x_i(t−1)|
                θ = np.random.uniform(0, np.pi)
                x_new = x + np.tan(θ) * np.abs(x - x_prev)

            elif r4 < 0.6:
                # Equation (3): Spawning Boundaries
                # Lb* = max(X* × (1 − R), Lb)
                # Ub* = min(X* × (1 + R), Ub)
                
                Lb_star = np.maximum(best_pos * (1 - R), lb)
                Ub_star = np.minimum(best_pos * (1 + R), ub)
                b1 = np.random.rand(dim)
                b2 = np.random.rand(dim)
                # Equation (4): Brood Ball Position
                # B_i(t+1) = X* + b1 * (B_i(t) − Lb*) + b2 * (B_i(t) − Ub*)
                x_new = best_pos + b1 * (x - Lb_star) + b2 * (x - Ub_star)

            elif r4 < 0.8:
                # GA Crossover + Mutation
                mate_idx = np.random.randint(num_agents)
                crossover_point = np.random.randint(1, dim - 1)
                new_position = np.concatenate((
                    positions[i][:crossover_point],
                    positions[mate_idx][crossover_point:]
                ))

                mutation_prob = 0.1
                for d in range(dim):
                    if np.random.rand() < mutation_prob:
                        new_position[d] = np.random.rand()

                x_new = new_position

            elif r4 < 0.9:
                # Equation (5): Foraging Area Boundaries
                # Lbb = max(Xb × (1 − R), Lb), Ubb = min(Xb × (1 + R), Ub)
                Lbb = np.maximum(best_pos * (1 - R), lb)
                Ubb = np.minimum(best_pos * (1 + R), ub)
                C1 = np.random.normal()
                C2 = np.random.rand()
                # Equation (6): Small Dung Beetle Foraging
                # x_i(t+1) = x_i(t) + C1 * (x_i(t) − Lbb) + C2 * (x_i(t) − Ubb
                x_new = x + C1 * (x - Lbb) + C2 * (x - Ubb)

            else:
                # Equation (7): Stealing Behavior
                # x_i(t+1) = Xb + S * g * (|x_i(t) − X*| + |x_i(t) − Xb|)
                g = np.random.normal(size=dim)
                term = np.abs(x - best_pos) + np.abs(x - worst_pos)
                x_new = best_pos + S * g * term

            x_new = np.clip(x_new, lb, ub)
            velocities[i] = np.copy(positions[i])
            positions[i] = x_new

        print(f"Iteration {t+1}/{max_iter} ")

    selected = np.where(best_pos > 0.5)[0]
    return selected



# from sklearn.datasets import load_breast_cancer

# data = load_breast_cancer()
# X, y = data.data, data.target

# solution, selected_features, acc = sc_dbo_ga(X, y)
# print("\n📌 Selected Features:", selected_features)
# print("✅ Classification Accuracy:", acc)


