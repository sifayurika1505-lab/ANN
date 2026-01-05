import numpy as np

# Fungsi aktivasi sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Turunan sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Data input XOR
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

# Target output
y = np.array([[0],
              [1],
              [1],
              [0]])

# Inisialisasi bobot dan bias
np.random.seed(1)
weight_input_hidden = np.random.uniform(-1, 1, (2, 2))
bias_hidden = np.random.uniform(-1, 1, (1, 2))

weight_hidden_output = np.random.uniform(-1, 1, (2, 1))
bias_output = np.random.uniform(-1, 1, (1, 1))

# Parameter training
learning_rate = 0.5
epoch = 10000

# Training ANN
for i in range(epoch):
    # ===== FEEDFORWARD =====
    hidden_input = np.dot(X, weight_input_hidden) + bias_hidden
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, weight_hidden_output) + bias_output
    final_output = sigmoid(final_input)

    # ===== BACKPROPAGATION =====
    error = y - final_output
    d_output = error * sigmoid_derivative(final_output)

    error_hidden = d_output.dot(weight_hidden_output.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # ===== UPDATE BOBOT =====
    weight_hidden_output += hidden_output.T.dot(d_output) * learning_rate
    bias_output += np.sum(d_output, axis=0, keepdims=True) * learning_rate

    weight_input_hidden += X.T.dot(d_hidden) * learning_rate
    bias_hidden += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

# ===== HASIL =====
print("Hasil Output ANN setelah training:")
print(np.round(final_output))
