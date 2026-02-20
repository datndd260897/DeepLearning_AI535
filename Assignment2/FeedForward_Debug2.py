"""
INSERT YOUR NAME HERE
Dinh Duc Dat Nguyen
934-601-450
DEEP LEARNING ASSIGNMENT 2: Feed-Forward Neural Network with Debugging Challenge

================================================================================
DEBUGGING REQUIREMENT
================================================================================

This assignment REQUIRES you to use Python's debugger (pdb) to find and fix bugs.

You MUST include in your report:
1. Screenshots showing pdb sessions where you identified each bug
2. The exact pdb commands you used (p, n, s, c, l, w, etc.)
3. The variable values that helped you identify each bug

================================================================================
ASSIGNMENT STRUCTURE
================================================================================

There are TWO types of tasks in this assignment:

1. DEBUG TASKS: Code is provided but contains bugs. Use pdb to find and fix them.
   
2. TODO TASKS: You must implement from scratch.
   Look for: # TODO: Implement this ...

================================================================================
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib
import pdb

from numpy.f2py.crackfortran import dimensionpattern
from numpy.ma.core import append

font = {'weight': 'normal', 'size': 22}
matplotlib.rc('font', **font)
import logging
logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')


######################################################
# Q1 Implement Init, Forward, and Backward For Layers
######################################################


class SigmoidCrossEntropy:
    """
    Compute the cross entropy loss after sigmoid.
    
    DEBUG TASK: This implementation has bugs. Use pdb to find them.
    
    REQUIRED DEBUGGING:
    1. Set a breakpoint at the start of forward()
    2. Step through and inspect: logits.shape, sigmoid.shape, loss.shape
    3. Check for NaN/Inf values with: p np.isnan(sigmoid).any()
    4. Verify the loss is being averaged correctly
    """
    
    def forward(self, logits, labels):
        # ====================================================================
        # DEBUGGING EXERCISE: Uncomment the pdb line and run the code
        # Use these commands to investigate:
        #   p logits.shape
        #   p logits.min(), logits.max()
        #   p np.exp(-logits)  # What happens with large positive logits?
        #   p np.isnan(sigmoid).any()
        #   p np.isinf(sigmoid).any()
        # ====================================================================
        # pdb.set_trace()  # UNCOMMENT THIS LINE FOR DEBUGGING
        
        self.logits = logits
        self.labels = labels
        
        # Debug TASK:
        # HINT: What happens when logits = 100? What about logits = -100?
        
        sigmoid = 1 / (1 + np.exp(-logits))
        
        self.sigmoid = sigmoid

       
        # loss = -labels * np.log(sigmoid) - (1 - labels) * np.log(1 - sigmoid)
        #
        # return loss.sum()
        eps = 1e-15
        sigmoid_clipped = np.clip(sigmoid, eps, 1 - eps)

        loss = -(labels * np.log(sigmoid_clipped) + (1 - labels) * np.log(1 - sigmoid_clipped))

        return (loss.mean() , sigmoid)
    
    def backward(self):
        
        # import pdb; # pdb.set_trace()  # UNCOMMENT THIS LINE FOR DEBUGGING
        
        # DEBUG TASK - There is a bug in this section
        # HINT: If forward() returns MEAN loss, what should gradient be?
        batch_size = self.logits.shape[0]
        grad = (self.sigmoid - self.labels)/batch_size
        
        return grad 


class ReLU:
    """
    Rectified Linear Unit activation function.
    
    DEBUG TASK: This implementation has a critical bug. Use pdb to find it.
    
    REQUIRED DEBUGGING:
    1. Create a test input: x = np.array([[-1, 0, 1], [2, -2, 0.5]])
    2. Set breakpoint and step through forward()
    3. Compare input.shape vs output.shape - they should match!
    """
    
    def forward(self, input):
       # ====================================================================
       # Debug TASK
        # pdb.set_trace()  # UNCOMMENT THIS LINE FOR DEBUGGING
        
        self.input = input
        
        
        # output = np.max(input, 0)
        output = np.maximum(input, 0)

        return output
    
    def backward(self, grad):
       
        # import pdb; # pdb.set_trace()  # UNCOMMENT THIS LINE FOR DEBUGGING
    
        mask = (self.input >= 0).astype(float)
        return grad * mask
    
    def step(self, step_size, momentum=0, weight_decay=0):
        return


class LinearLayer:
    """
    A fully connected linear layer: output = input @ weights + bias
    
    DEBUG TASK: Multiple bugs in __init__, backward, and step methods.
    
    REQUIRED DEBUGGING:
    1. In backward(): Check shapes of grad, grad_input, grad_weights, grad_bias
    2. In step(): What happens when velocity is None?
    """
    
    def __init__(self, input_dim, output_dim):
        # ====================================================================
        # DEBUGGING EXERCISE: After training starts poorly, come back here
        #   p self.weights.std()  # Is this reasonable?
        #   p self.weights.mean()
        #   # For a network with 3072 inputs, what should std be?
        # ====================================================================
        
        # DEBUG TASK - Bug: Poor weight initialization
        # self.weights = np.random.randn(input_dim, output_dim)
        self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.bias = np.zeros((1, output_dim))
        
        # DEBUG TASK - Bug: What happens when step() tries to use these?
        self.vel_weights = np.zeros_like(self.weights)
        self.vel_bias = np.zeros_like(self.bias)
    
    def forward(self, input):
        # pdb.set_trace()
        self.input = input
        return input @ self.weights + self.bias
    
    def backward(self, grad):
        """
        DEBUG TASK: Two bugs in this method related to shapes and transposes.
        
        Use pdb to trace through:
            p grad.shape           # Should be (batch_size, output_dim)
            p self.input.shape     # Should be (batch_size, input_dim)
            p self.weights.shape   # Should be (input_dim, output_dim)
        
        """
         # DEBUG TASK - Bug:
        # import pdb; # pdb.set_trace()  # UNCOMMENT THIS LINE FOR DEBUGGING
        
        # This line is correct
        self.grad_weights = self.input.T @ grad
        
       

        self.grad_bias = grad.sum(axis=0)

        # grad_input = grad @ self.grad_weights
        grad_input = grad @ self.weights.T
        
        # CHECKPOINT: Verify grad_input shape
        expected_shape = (grad.shape[0], self.weights.shape[0])
       
        
        return grad_input
    
    def step(self, step_size, momentum=0.8, weight_decay=0.0):
        """
        DEBUG TASK: This method will CRASH. Use pdb to find out why.
        Set a breakpoints and identify the problem.
        """
        # import pdb; # pdb.set_trace() 
        # DEBUG TASK 
        self.vel_weights = momentum * self.vel_weights + self.grad_weights
        self.vel_bias = momentum * self.vel_bias + self.grad_bias
        
        
        
        self.weights = self.weights - step_size * self.vel_weights
        self.bias= self.bias - step_size * self.vel_bias


class LeakyReLU:
    """
    Leaky ReLU activation: f(x) = x if x > 0, else alpha * x
    
    TODO: Implement this from scratch (not a debug task).
    Use alpha = 0.01
    
    Test your implementation with pdb:
        x = np.array([[-2, -1, 0, 1, 2]])
        layer = LeakyReLU()
        out = layer.forward(x)
        # out should be: [[-0.02, -0.01, 0, 1, 2]]
    """
    
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.input = None
    
    def forward(self, input):
        # TODO: Implement this
        try:
            self.input = input
            out = np.where(input > 0, input, self.alpha * input)
            # pdb.set_trace()  # Use this to test your implementation
        except:
            raise Exception('TODO: Implement LeakyReLU forward pass')
        return out

    
    def backward(self, grad):
        # TODO: Implement this
        try:
            dx = np.ones_like(self.input)
            dx[self.input <= 0] = self.alpha
            dx[self.input > 0] = 1
        except:
            raise Exception('TODO: Implement LeakyReLU backward pass')
        return grad * dx

    def step(self, step_size, momentum=0, weight_decay=0):
        return


######################################################
#Implement Evaluation for Monitoring Training
######################################################

def evaluate(model, X_val, Y_val, batch_size):
    """
    TODO: Implement this function from scratch.
    
    Given a model, X/Y dataset, and batch size, return:
    - avg_loss: average cross-entropy loss
    - accuracy: fraction of correctly classified examples

    Use pdb to verify your implementation:
        p predictions.shape
        p (predictions > 0.5).astype(int)
        p accuracy
    """
    num_examples = X_val.shape[0]
    total_loss = 0
    total_correct = 0

    loss_fn = SigmoidCrossEntropy()
    for i in range(0, num_examples, batch_size):
        X_batch = X_val[i:i + batch_size]
        Y_batch = Y_val[i:i + batch_size]

        logits = model.forward(X_batch)

        batch_loss_mean, sigmoid_value = loss_fn.forward(logits, Y_batch)
        current_batch_size = X_batch.shape[0]
        total_loss += batch_loss_mean * current_batch_size

        predictions = (sigmoid_value > 0.5).astype(int)

        correct = np.sum(predictions == Y_batch)
        total_correct += correct


    avg_loss = total_loss / num_examples
    avg_accuracy = total_correct / num_examples

    return avg_loss, avg_accuracy


#####################################################
# Network Architecture
#####################################################

class FeedForwardNeuralNetwork:
    """
    TODO: Build the network architecture.

    Requirements:
    - For num_layers >= 3, use LeakyReLU after the second linear layer
    - Use regular ReLU after all other hidden layers
    """

    def __init__(self, input_dim, output_dim, hidden_dim, num_layers):
        self.layers = []

        if num_layers == 1:
            self.layers = [LinearLayer(input_dim, output_dim)]
        else:
            # TODO: Build multi-layer network
            try:
                for i in range(num_layers):
                    d_in = input_dim if i == 0 else hidden_dim
                    d_out = output_dim if i == num_layers - 1 else hidden_dim
                    self.layers.append(LinearLayer(d_in, d_out))

                    if i < num_layers - 1:
                        if num_layers >= 3 and i >= 1:
                            self.layers.append(LeakyReLU())
                        else:
                            self.layers.append(ReLU())
            except:
                raise Exception('TODO: Build multi-layer network')

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def step(self, step_size, momentum, weight_decay):
        for layer in self.layers:
            layer.step(step_size, momentum, weight_decay)


def train_network(X_train, Y_train, X_test, Y_test, params, verbose=True):
    """
    Runs training for a specific set of hyperparameters.
    Returns dictionaries containing history and final metrics.
    """
    # Unpack parameters
    input_dim = X_train.shape[1]
    output_dim = 1
    hidden_dim = params['width']
    num_layers = params['layers']
    batch_size = params['batch_size']
    step_size = params['step_size']
    momentum = params.get('momentum', 0.8)
    weight_decay = params.get('weight_decay', 0.0)
    max_epochs = params['epochs']

    # Initialize Network and Loss
    net = FeedForwardNeuralNetwork(input_dim, output_dim, hidden_dim, num_layers)
    loss_fn = SigmoidCrossEntropy()

    # Metrics storage
    history = {
        'train_loss_iter': [],
        'train_acc_iter': [],
        'val_loss_epoch': [],
        'val_acc_epoch': []
    }

    num_examples = X_train.shape[0]

    for epoch in range(max_epochs):
        # Shuffle
        indices = np.random.permutation(num_examples)
        X_shuffled = X_train[indices]
        Y_shuffled = Y_train[indices]

        for batch_start in range(0, num_examples, batch_size):
            X_batch = X_shuffled[batch_start:batch_start + batch_size]
            Y_batch = Y_shuffled[batch_start:batch_start + batch_size]

            # Forward
            logits = net.forward(X_batch)
            loss, sigmoid_val = loss_fn.forward(logits, Y_batch)

            # Backward
            grad = loss_fn.backward()
            net.backward(grad)
            net.step(step_size, momentum, weight_decay)

            # Record Iteration Metrics
            history['train_loss_iter'].append(loss)

            predictions = (sigmoid_val >= 0.5).astype(int)
            batch_acc = np.mean(predictions == Y_batch)
            history['train_acc_iter'].append(batch_acc)

        # Epoch Evaluation
        val_loss, val_acc = evaluate(net, X_test, Y_test, batch_size)
        history['val_loss_epoch'].append(val_loss)
        history['val_acc_epoch'].append(val_acc)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Ep {epoch + 1:3d} | Val Acc: {val_acc * 100:.2f}%")

    # Final Evaluation
    final_test_loss, final_test_acc = evaluate(net, X_test, Y_test, batch_size)

    return history, final_test_acc


def main():
    # 1. Load and Preprocess Data
    data = pickle.load(open('cifar_2class_py3.p', 'rb'))
    X_train = data['train_data']
    Y_train = data['train_labels']
    X_test = data['test_data']
    Y_test = data['test_labels']

    # Normalization
    mean = np.concatenate([X_train, X_test]).mean(axis=0)
    std = np.concatenate([X_train, X_test]).std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    Y_train = Y_train.reshape(-1, 1)
    Y_test = Y_test.reshape(-1, 1)

    print(f"Data Loaded: Train {X_train.shape}, Test {X_test.shape}")

    # =========================================================================
    # PART A: Baseline Training (Detailed Curves)
    # =========================================================================
    baseline_params = {
        'batch_size': 128,
        'epochs': 50,  # Set to 100 or 200 for final report
        'step_size': 0.01,
        'layers': 3,
        'width': 128
    }

    print("\n--- Running Baseline Training ---")
    base_history, base_final_acc = train_network(X_train, Y_train, X_test, Y_test, baseline_params)
    print(f"Baseline Final Test Acc: {base_final_acc * 100:.2f}%")

    # Plot 1: Training Curves (2x2 Grid)
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    # Train Loss vs Iterations
    axs[0, 0].plot(base_history['train_loss_iter'], color='tab:red', alpha=0.6)
    axs[0, 0].set_title('Training Loss vs. Iterations')
    axs[0, 0].set_xlabel('Iterations (Batches)')
    axs[0, 0].set_ylabel('Loss')

    # Val Loss vs Epochs
    axs[0, 1].plot(base_history['val_loss_epoch'], color='tab:red', marker='o')
    axs[0, 1].set_title('Validation Loss vs. Epochs')
    axs[0, 1].set_xlabel('Epochs')
    axs[0, 1].set_ylabel('Loss')

    # Train Acc vs Iterations
    axs[1, 0].plot(base_history['train_acc_iter'], color='tab:blue', alpha=0.6)
    axs[1, 0].set_title('Training Acc vs. Iterations')
    axs[1, 0].set_xlabel('Iterations')
    axs[1, 0].set_ylabel('Accuracy')

    # Val Acc vs Epochs
    axs[1, 1].plot(base_history['val_acc_epoch'], color='tab:blue', marker='o')
    axs[1, 1].set_title('Validation Acc vs. Epochs')
    axs[1, 1].set_xlabel('Epochs')
    axs[1, 1].set_ylabel('Accuracy')

    plt.tight_layout()
    plt.savefig('baseline_curves.png')
    plt.show()

    # =========================================================================
    # PART B: Hyperparameter Tuning
    # =========================================================================
    print("\n--- Starting Hyperparameter Tuning ---")

    # Tuning configurations
    tune_epochs = 50  # Use fewer epochs for tuning to save time

    batch_sizes = [32, 64, 128]
    lrs = [0.001, 0.01, 0.1]
    widths = [64, 128, 256]

    # Store results
    batch_accs = []
    lr_accs = []
    width_accs = []

    # 1. Tune Batch Size
    print("Tuning Batch Size...")
    for b in batch_sizes:
        p = baseline_params.copy()
        p['batch_size'] = b
        p['epochs'] = tune_epochs
        _, acc = train_network(X_train, Y_train, X_test, Y_test, p, verbose=False)
        batch_accs.append(acc)
        print(f"Batch {b}: {acc:.4f}")

    # 2. Tune Learning Rate
    print("Tuning Learning Rate...")
    for lr in lrs:
        p = baseline_params.copy()
        p['step_size'] = lr
        p['epochs'] = tune_epochs
        _, acc = train_network(X_train, Y_train, X_test, Y_test, p, verbose=False)
        lr_accs.append(acc)
        print(f"LR {lr}: {acc:.4f}")

    # 3. Tune Width
    print("Tuning Hidden Width...")
    for w in widths:
        p = baseline_params.copy()
        p['width'] = w
        p['epochs'] = tune_epochs
        _, acc = train_network(X_train, Y_train, X_test, Y_test, p, verbose=False)
        width_accs.append(acc)
        print(f"Width {w}: {acc:.4f}")

    # =========================================================================
    # PART C: Tuning Plots & Table
    # =========================================================================

    # Create the 3 Tuning Plots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Batch Size Plot
    ax1.plot(batch_sizes, batch_accs, marker='o', linestyle='-', color='purple')
    ax1.set_title('Test Acc vs. Batch Size')
    ax1.set_xlabel('Batch Size')
    ax1.set_ylabel('Accuracy')
    ax1.set_xticks(batch_sizes)

    # Learning Rate Plot
    ax2.plot(np.log10(lrs), lr_accs, marker='o', linestyle='-', color='green')
    ax2.set_title('Test Acc vs. Log Learning Rate')
    ax2.set_xlabel('Log10(Learning Rate)')
    ax2.set_ylabel('Accuracy')

    # Width Plot
    ax3.plot(widths, width_accs, marker='o', linestyle='-', color='orange')
    ax3.set_title('Test Acc vs. Hidden Width')
    ax3.set_xlabel('Layer Width')
    ax3.set_ylabel('Accuracy')
    ax3.set_xticks(widths)

    plt.tight_layout()
    plt.savefig('tuning_plots.png')
    plt.show()

    # Print Hyperparameter Table
    print("\n" + "=" * 40)
    print("FINAL HYPERPARAMETER TABLE")
    print("=" * 40)
    print(f"{'Parameter':<20} | {'Value':<10}")
    print("-" * 40)
    for k, v in baseline_params.items():
        print(f"{k:<20} | {v:<10}")
    print(f"{'Final Test Acc':<20} | {base_final_acc:.4f}")
    print("=" * 40)


if __name__ == "__main__":
    main()




#####################################################
# Utility Functions
#####################################################

def displayExample(x):
    """Display a CIFAR image from flattened format."""
    r = x[:1024].reshape(32, 32)
    g = x[1024:2048].reshape(32, 32)
    b = x[2048:].reshape(32, 32)
    plt.imshow(np.stack([r, g, b], axis=2).astype(np.uint8))
    plt.axis('off')
    plt.show()


if __name__ == "__main__":

    # x = np.array([[-1, 0, 1], [2, -2, 0.5]])
    # layer = ReLU()
    # layer.forward(x)
    #
    #
    # x = np.array([[-2, -1, 0, 1, 2]])
    # layer = LeakyReLU()
    # out = layer.forward(x)

    main()
