# Handwritten Digit Recognizer from Scratch 🧠

An end-to-end Machine Learning project featuring a 2-layer Neural Network built entirely from scratch using Python and NumPy (no TensorFlow or PyTorch). This project includes a custom-built GUI that allows users to draw digits and receive real-time predictions.

## 🚀 Key Features
* **Zero Frameworks:** Implemented forward propagation, backpropagation, and gradient descent using pure mathematics and NumPy.
* **High Accuracy:** Achieves **~89-91% accuracy** on the MNIST dataset.
* **Interactive Drawing App:** Built with Tkinter to allow live testing of the model's performance.

## 🛠️ Technical Details
The model uses a simple but effective architecture:
1. **Input Layer:** 784 neurons (representing 28x28 pixel images).
2. **Hidden Layer:** 10 neurons with **ReLU** activation.
3. **Output Layer:** 10 neurons (digits 0-9) with **Softmax** activation for classification.

## 📁 Project Structure
* `main.py`: Contains the data loading, training logic, and mathematical functions.
* `app.py`: The Tkinter GUI application for drawing and real-time inference.
* `.gitignore`: Prevents the large MNIST dataset from being uploaded.

## ⚙️ How to Run
1. Clone this repository.
2. Ensure you have the `mnist_train.csv` file in the root directory.
3. Install dependencies: `pip install numpy pandas pillow matplotlib`
4. Run `python app.py` to train the model and start the drawing window.
