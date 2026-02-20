"""
================================================================================
PDB DEBUGGING TUTORIAL FOR DEEP LEARNING
================================================================================

This tutorial will teach you how to use Python's debugger (pdb) to find and fix
bugs in neural network code.

RUN THIS FILE:
    python pdb_tutorial.py

Follow along and practice each section.
================================================================================
"""

import numpy as np


def section1_basic_breakpoints():
    """
    SECTION 1: Setting Breakpoints

    A breakpoint pauses your code so you can inspect variables.
    """
    print("\n" + "=" * 60)
    print("SECTION 1: Basic Breakpoints")
    print("=" * 60)

    x = np.array([1, 2, 3, 4, 5])
    y = x * 2

    print("\nI'm about to set a breakpoint.")
    print("When you see the (Pdb) prompt, type these commands:")
    print("  p x or x      -> prints the value of x")
    print("  p y or y      -> prints the value of y")
    print("  p x + y or x + y    -> you can print expressions too!")
    print("  c         -> continue (exit the debugger)")
    print()

    import pdb
    pdb.set_trace()  # <-- BREAKPOINT

    z = x + y
    print(f"Result: {z}")


def section2_inspecting_shapes():
    """
    SECTION 2: Inspecting Array Shapes

    Shape mismatches are one the most common bugs one encounters during training a network.
    """
    print("\n" + "=" * 60)
    print("SECTION 2: Inspecting Shapes (Most Important!)")
    print("=" * 60)

    # Common neural network tensors
    batch_size = 4
    input_dim = 10
    hidden_dim = 5
    output_dim = 1

    X = np.random.randn(batch_size, input_dim)  # Input
    W1 = np.random.randn(input_dim, hidden_dim)  # First layer weights
    b1 = np.zeros((1, hidden_dim))  # First layer bias
    W2 = np.random.randn(hidden_dim, output_dim)  # Second layer weights

    print("\nAt the breakpoint, try:")
    print("  p X.shape")
    print("  p W1.shape")
    print("  p (X @ W1).shape")
    print("  p (X @ W1 + b1).shape")
    print("  c  -> to continue")
    print()

    import pdb
    pdb.set_trace()  # <-- BREAKPOINT

    h_out = X @ W1 + b1  # Hidden layer
    out = h_out @ W2  # Output

    print(f"Output shape: {out.shape}")


def section3_finding_nan_inf():
    """
    SECTION 3: Finding NaN and Inf Values

    Numerical instability causes NaN/Inf in neural networks.
    """
    print("\n" + "=" * 60)
    print("SECTION 3: Finding NaN and Inf")
    print("=" * 60)

    # Simulate what happens in sigmoid with large values
    logits = np.array([[100], [-100], [0], [50], [-50]])

    print("\nThis simulates the sigmoid numerical instability bug.")
    print("At the breakpoint, try:")
    print("  p logits")
    print("  p np.exp(-logits)        -> What happens with large positive?")
    print("  p np.exp(-logits[0])     -> exp(-100) = ?")
    print("  p 1 / (1 + np.exp(-100)) -> sigmoid(100)")
    print("  p 1 / (1 + np.exp(100))  -> sigmoid(-100) - PROBLEM!")
    print("  p np.isinf(np.exp(100))  -> Is it infinity?")
    print("  c  -> to continue")
    print()

    import pdb;
    pdb.set_trace()  # <-- BREAKPOINT

    # This will cause issues!
    sigmoid = 1 / (1 + np.exp(-logits))

    print(f"Sigmoid values: {sigmoid.flatten()}")
    print(f"Any NaN? {np.isnan(sigmoid).any()}")
    print(f"Any Inf? {np.isinf(sigmoid).any()}")


def section4_stepping_through_code():
    """
    SECTION 4: Stepping Through Code Line by Line

    Use 'n' (next) and 's' (step) to execute code line by line.
    """
    print("\n" + "=" * 60)
    print("SECTION 4: Stepping Through Code")
    print("=" * 60)

    print("\nAt the breakpoint, try:")
    print("  n  -> execute NEXT line (don't go into functions)")
    print("  n  -> again")
    print("  p a, b, c  -> check values after each step")
    print("  n  -> keep going")
    print("  c  -> continue when done")
    print()

    import pdb;
    pdb.set_trace()  # <-- BREAKPOINT

    a = 1
    b = 2
    c = a + b
    d = c * 2
    result = d ** 2

    print(f"Result: {result}")


def section5_debugging_backward_pass():
    """
    SECTION 5: Debugging a Backward Pass

    This simulates debugging a neural network backward pass.
    """
    print("\n" + "=" * 60)
    print("SECTION 5: Debugging Backward Pass")
    print("=" * 60)

    # Simulate forward pass
    batch_size = 4
    input_dim = 5
    output_dim = 3

    X = np.random.randn(batch_size, input_dim)
    W = np.random.randn(input_dim, output_dim)

    # Forward: Y = X @ W
    Y = X @ W

    # Gradient from next layer
    grad_Y = np.random.randn(batch_size, output_dim)

    print("\nThis is a LINEAR LAYER backward pass with a BUG.")
    print("At the breakpoint, figure out what's wrong:")
    print()
    print("  p grad_Y.shape    -> (4, 3)")
    print("  p W.shape         -> (5, 3)")
    print("  p X.shape         -> (4, 5)")
    print()
    print("We need grad_X with shape (4, 5).")
    print("Try: p (grad_Y @ W).shape")
    print("That gives the wrong shape! What should we do?")
    print("Try: p (grad_Y @ W.T).shape")
    print()
    print("  c  -> to continue")
    print()

    import pdb;
    pdb.set_trace()  # <-- BREAKPOINT

    # BUGGY backward pass - wrong shape!
    # grad_X = grad_Y @ W      # This is wrong!
    grad_X = grad_Y @ W.T  # This is correct!

    print(f"grad_X shape: {grad_X.shape}")
    print(f"Expected shape: ({batch_size}, {input_dim})")


def section6_common_debugging_patterns():
    """
    SECTION 6: Common Debugging Patterns for Neural Networks
    """
    print("\n" + "=" * 60)
    print("SECTION 6: Common Debugging Patterns")
    print("=" * 60)

    print("""
PATTERN 1: Check shapes at every step
-----------------------------------------
(Pdb) p input.shape
(Pdb) p weights.shape
(Pdb) p (input @ weights).shape
(Pdb) p output.shape


PATTERN 2: Check for numerical issues
-----------------------------------------
(Pdb) p np.isnan(tensor).any()    # Any NaN?
(Pdb) p np.isinf(tensor).any()    # Any Inf?
(Pdb) p tensor.min(), tensor.max() # Value range
(Pdb) p np.where(np.isnan(tensor)) # Where are NaNs?


PATTERN 3: Check gradient flow
-----------------------------------------
(Pdb) p layer.grad_weights         # Are gradients computed?
(Pdb) p layer.grad_weights.mean()  # Are they reasonable?
(Pdb) p np.abs(layer.grad_weights).max()  # Not exploding?


PATTERN 4: Compare expected vs actual
-----------------------------------------
(Pdb) p expected_shape
(Pdb) p actual.shape
(Pdb) p expected_shape == actual.shape


PATTERN 5: Check loss is decreasing
-----------------------------------------
(Pdb) p loss           # Current loss
(Pdb) p prev_loss      # Previous loss  
(Pdb) p loss < prev_loss  # Is it decreasing?


PATTERN 6: Verify matrix multiplication compatibility
-----------------------------------------
(Pdb) p A.shape        # (m, n)
(Pdb) p B.shape        # (n, p) <- middle dimensions must match!
(Pdb) p (A @ B).shape  # (m, p)
""")


def section7_exercise():
    """
    SECTION 7: Exercise - Find the Bug!

    This function has a bug. Use pdb to find and understand it.
    """
    print("\n" + "=" * 60)
    print("SECTION 7: Exercise - Find the Bug!")
    print("=" * 60)

    print("""
This ReLU implementation has a bug. Your task:
1. Set a breakpoint
2. Figure out what's wrong
3. Understand the difference between np.max and np.maximum
""")

    def buggy_relu(x):
        """ReLU with a bug - can you find it?"""
        return np.max(x, 0)  # BUG!

    def correct_relu(x):
        """Correct ReLU"""
        return np.maximum(x, 0)

    x = np.array([[-1, 2, -3], [4, -5, 6]])

    print(f"\nInput x:\n{x}")
    print(f"Input shape: {x.shape}")
    print()
    print("At the breakpoint:")
    print("  p buggy_relu(x)")
    print("  p buggy_relu(x).shape   <- What's wrong?")
    print("  p correct_relu(x)")
    print("  p correct_relu(x).shape <- This is correct")
    print("  c  -> to continue")
    print()

    import pdb;
    pdb.set_trace()  # <-- BREAKPOINT

    buggy_result = buggy_relu(x)
    correct_result = correct_relu(x)

    print(f"Buggy result:\n{buggy_result}")
    print(f"Buggy shape: {buggy_result.shape}")
    print()
    print(f"Correct result:\n{correct_result}")
    print(f"Correct shape: {correct_result.shape}")


def main():
    """Run all sections of the tutorial."""
    print("""
================================================================================
                        PDB DEBUGGING TUTORIAL
================================================================================

This tutorial will teach you to use pdb for debugging neural networks.

IMPORTANT COMMANDS:
    p expr    - Print expression
    n         - Next line
    s         - Step into function
    c         - Continue execution
    l         - List code
    q         - Quit debugger
    h         - Help

Press Enter to start each section.
When you see (Pdb), type commands and press Enter.
================================================================================
""")

    sections = [
        ("Basic Breakpoints", section1_basic_breakpoints),
        ("Inspecting Shapes", section2_inspecting_shapes),
        ("Finding NaN/Inf", section3_finding_nan_inf),
        ("Stepping Through Code", section4_stepping_through_code),
        ("Debugging Backward Pass", section5_debugging_backward_pass),
        ("Common Patterns (No Breakpoint)", section6_common_debugging_patterns),
        ("Exercise - Find the Bug", section7_exercise),
    ]

    for i, (name, func) in enumerate(sections, 1):
        input(f"\nPress Enter to start Section {i}: {name}...")
        func()

    print("\n" + "=" * 60)
    print("TUTORIAL COMPLETE!")
    print("=" * 60)
    print("""
You now know how to:
✓ Set breakpoints with: import pdb; pdb.set_trace()
✓ Print variables and shapes
✓ Find NaN/Inf values  
✓ Step through code line by line
✓ Debug backward passes

Now apply these skills to fix the bugs in FeedForward_Debug.py!

Remember: Your report must include pdb screenshots showing how you found bugs.
""")


if __name__ == "__main__":
    main()