import numpy as np
import pandas as pd

def load_data():
    print("Reading file and converting to numbers...")
    # Using the path you found in your last screenshot
    path = r'C:\Users\saidi\Downloads\Digit_Recognizer\mnist_train.csv'
    
    # We skip the first row (header) and use only 5000 images to keep it fast
    df = pd.read_csv(path, header=None, skiprows=1, nrows=5000)
    data = np.array(df).astype(float)
    
    np.random.shuffle(data)
    data_train = data.T
    Y_train = data_train[0].astype(int) 
    X_train = data_train[1:] / 255.0    
    
    print(f"Success! Loaded {X_train.shape[1]} images.")
    return X_train, Y_train

# --- MATH FUNCTIONS ---
def init_params():
    W1 = np.random.rand(10, 784) - 0.5
    b1 = np.random.rand(10, 1) - 0.5
    W2 = np.random.rand(10, 10) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return W1, b1, W2, b2

def ReLU(Z):
    return np.maximum(0, Z)

def softmax(Z):
    exp = np.exp(Z - np.max(Z)) # Subtract max for numerical stability
    return exp / exp.sum(axis=0)

def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, 10))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T

def backward_prop(Z1, A1, Z2, A2, W2, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = 1/m * dZ2.dot(A1.T)
    db2 = 1/m * np.sum(dZ2)
    dZ1 = W2.T.dot(dZ2) * (Z1 > 0)
    dW1 = 1/m * dZ1.dot(X.T)
    db1 = 1/m * np.sum(dZ1)
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 -= alpha * dW1
    b1 -= alpha * db1
    W2 -= alpha * dW2
    b2 -= alpha * db2
    return W1, b1, W2, b2

def gradient_descent(X, Y, alpha, iterations):
    W1, b1, W2, b2 = init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backward_prop(Z1, A1, Z2, A2, W2, X, Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        if i % 50 == 0:
            predictions = np.argmax(A2, 0)
            accuracy = np.sum(predictions == Y) / Y.size
            print(f"Iteration {i}: Accuracy = {accuracy:.4f}")
    return W1, b1, W2, b2

if __name__ == "__main__":
    X_train, Y_train = load_data()
    W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 0.15, 500)



    import matplotlib.pyplot as plt

def test_prediction(index, W1, b1, W2, b2, X, Y):
    current_image = X[:, index, None]
    prediction = np.argmax(forward_prop(W1, b1, W2, b2, current_image)[3], 0)
    label = Y[index]
    print(f"Prediction: {prediction}")
    print(f"Label: {label}")
    
    # Show the image
    first_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(first_image, interpolation='nearest')
    plt.show()

# Call this after your training is done
#test_prediction(0, W1, b1, W2, b2, X_train, Y_train)
#test_prediction(1, W1, b1, W2, b2, X_train, Y_train)

def interactive_test(W1, b1, W2, b2, X, Y):
    while True:
        index_str = input(f"\nEnter an index (0 to {X.shape[1]-1}) to predict, or 'q' to quit: ")
        if index_str.lower() == 'q':
            break
        try:
            index = int(index_str)
        except ValueError:
            print("Please enter a valid number.")

# Add this to your existing 'if __name__ == "__main__":' block
if __name__ == "__main__":
    X_train, Y_train = load_data()
    W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 0.15, 500)
    
    # Start the interactive testing
    