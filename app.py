import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import main  # This pulls in your functions from main.py

# --- THE DRAWING APP CLASS ---
class DigitApp:
    def __init__(self, root, W1, b1, W2, b2):
        self.root = root
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.root.title("Draw a Digit")

        self.canvas = tk.Canvas(root, width=280, height=280, bg='black')
        self.canvas.pack()

        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)
        
        tk.Button(root, text="Predict", command=self.predict).pack(side=tk.LEFT)
        tk.Button(root, text="Clear", command=self.clear).pack(side=tk.RIGHT)

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        self.draw.ellipse([x1, y1, x2, y2], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)

    def predict(self):
        img_resized = self.image.resize((28, 28))
        img_array = np.array(img_resized).reshape(784, 1) / 255.0
        
        # We call the math function from your main.py file
        _, _, _, A2 = main.forward_prop(self.W1, self.b1, self.W2, self.b2, img_array)
        prediction = np.argmax(A2, 0)[0]
        
        print(f"AI Prediction: {prediction}")
        self.root.title(f"AI Guessed: {prediction}")

# --- THE STARTING POINT ---


if __name__ == "__main__":
    # 1. Load data and train first 
    X_train, Y_train = main.load_data()
    print("Training the brain... please wait...")
    
    # This line creates the 'W1' and 'W2' variables the app needs
    W1, b1, W2, b2 = main.gradient_descent(X_train, Y_train, 0.15, 500)
    
    # 2. Only NOW do we start the App and give it the trained variables
    print("Opening Drawing Window...")
    root = tk.Tk()
    app = DigitApp(root, W1, b1, W2, b2)
    root.mainloop()