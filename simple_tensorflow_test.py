"""
SIMPLE TENSORFLOW TEST - Understanding Neural Networks
======================================================

This program teaches a computer to recognize patterns using TensorFlow.
Think of it like teaching a student how to solve math problems!

WHAT IS TENSORFLOW?
-------------------
TensorFlow is a tool that helps computers learn from examples, just like how
you learn from practice problems. Instead of writing specific rules, we show
the computer many examples and it figures out the pattern on its own.

WHAT IS A NEURAL NETWORK?
--------------------------
Imagine your brain has neurons that fire and connect to solve problems.
A neural network is a computer program that mimics this!

Components:
1. INPUT LAYER - Like your eyes seeing information
2. HIDDEN LAYERS - Like your brain thinking about it
3. OUTPUT LAYER - Like your mouth giving the answer

THE PROBLEM WE'RE SOLVING:
---------------------------
We'll teach the computer a simple relationship: y = 2x + 1

For example:
- When x = 1, then y = 3
- When x = 2, then y = 5
- When x = 3, then y = 7

Instead of telling the computer this formula, we'll give it examples
and let it figure out the pattern on its own!

This is called "MACHINE LEARNING" - the computer learns from data.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("=" * 70)
print("TENSORFLOW SIMPLE LEARNING TEST")
print("Teaching a Computer to Learn Patterns!")
print("=" * 70)
print()

# ==============================================================================
# STEP 1: PREPARE THE DATA
# ==============================================================================
print("STEP 1: Preparing Training Data")
print("-" * 70)
print("We're teaching the computer the relationship: y = 2x + 1")
print()

# Create training data (examples for the computer to learn from)
# Think of these as practice problems with answers
x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float).reshape(-1, 1)
y_train = np.array([3.0, 5.0, 7.0, 9.0, 11.0, 13.0], dtype=float)

print("Training Examples (What we show the computer):")
print("┌─────────┬─────────┐")
print("│    x    │    y    │")
print("├─────────┼─────────┤")
for x, y in zip(x_train.flatten(), y_train):
    print(f"│  {x:5.1f}  │  {y:5.1f}  │")
print("└─────────┴─────────┘")
print()

# ==============================================================================
# STEP 2: BUILD THE NEURAL NETWORK
# ==============================================================================
print("STEP 2: Building the Neural Network (Brain)")
print("-" * 70)
print("Creating a simple neural network with:")
print("  - 1 input (x value)")
print("  - 1 neuron (the 'thinker')")
print("  - 1 output (predicted y value)")
print()

# Build a simple neural network
# Sequential means: data flows in one direction (input → output)
model = tf.keras.Sequential([
    # Dense layer = fully connected layer (like neurons connecting)
    # units=1 means we have 1 neuron
    # input_shape=[1] means we give it 1 number at a time
    tf.keras.layers.Dense(units=1, input_shape=[1])
])

print("✓ Neural network created!")
print()

# ==============================================================================
# STEP 3: CONFIGURE THE LEARNING PROCESS
# ==============================================================================
print("STEP 3: Configuring How the Computer Learns")
print("-" * 70)
print("Optimizer: 'sgd' (Stochastic Gradient Descent)")
print("  - This is HOW the computer improves its guesses")
print("  - Like adjusting your study method based on practice test scores")
print()
print("Loss Function: 'mean_squared_error'")
print("  - This is HOW the computer measures mistakes")
print("  - It's like counting points you got wrong on a test")
print()

# Compile the model (set up the learning rules)
model.compile(
    optimizer='sgd',              # How to learn (gradient descent)
    loss='mean_squared_error'     # How to measure mistakes
)

print("✓ Learning rules configured!")
print()

# ==============================================================================
# STEP 4: TRAIN THE MODEL (LEARNING PROCESS)
# ==============================================================================
print("STEP 4: Training the Model (Learning from Examples)")
print("-" * 70)
print("The computer will:")
print("1. Make a guess")
print("2. Check how wrong it was")
print("3. Adjust its internal 'formula'")
print("4. Repeat 500 times")
print()
print("This is like doing 500 practice problems to get better!")
print()

# Train the model
# epochs=500 means "practice 500 times"
# verbose=0 means "don't print every single practice"
print("Training in progress...")
history = model.fit(x_train, y_train, epochs=500, verbose=0)

print("✓ Training complete!")
print()

# ==============================================================================
# STEP 5: TEST THE MODEL (SEE WHAT IT LEARNED)
# ==============================================================================
print("STEP 5: Testing What the Computer Learned")
print("-" * 70)
print("Let's see if the computer figured out the pattern!")
print()

# Test with new values the computer has never seen before
test_values = np.array([7.0, 8.0, 10.0])

print("Testing with NEW numbers (computer hasn't seen these before):")
print()
print("┌────────┬────────────┬────────────┬──────────┐")
print("│   x    │ Predicted  │  Correct   │  Error   │")
print("├────────┼────────────┼────────────┼──────────┤")

for x_test in test_values:
    # Ask the model to predict
    prediction = model.predict(np.array([[x_test]]), verbose=0)[0][0]
    correct_answer = 2 * x_test + 1
    error = abs(prediction - correct_answer)
    
    print(f"│  {x_test:4.1f}  │   {prediction:6.2f}   │   {correct_answer:6.2f}   │  {error:5.2f}   │")

print("└────────┴────────────┴────────────┴──────────┘")
print()

# ==============================================================================
# STEP 6: VISUALIZE THE RESULTS
# ==============================================================================
print("STEP 6: Creating Visualization")
print("-" * 70)

# Create a range of x values for smooth plotting
x_plot = np.linspace(0, 10, 100).reshape(-1, 1)
y_predicted = model.predict(x_plot, verbose=0)
y_actual = 2 * x_plot.flatten() + 1

# Create the plot
plt.figure(figsize=(10, 6))

# Plot training data
plt.scatter(x_train.flatten(), y_train, color='blue', s=100, label='Training Data', zorder=5)

# Plot actual line
plt.plot(x_plot.flatten(), y_actual, 'g--', linewidth=2, label='Actual: y = 2x + 1', alpha=0.7)

# Plot predicted line
plt.plot(x_plot.flatten(), y_predicted, 'r-', linewidth=2, label='Computer\'s Prediction', alpha=0.7)

# Plot test points
test_predictions = model.predict(test_values.reshape(-1, 1), verbose=0)
plt.scatter(test_values, test_predictions.flatten(), color='orange', s=100,
            marker='^', label='Test Predictions', zorder=5)

plt.xlabel('X Value', fontsize=12)
plt.ylabel('Y Value', fontsize=12)
plt.title('How Well Did the Computer Learn?\n(Green = Correct Answer, Red = Computer\'s Guess)', 
          fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Save the plot
plt.savefig('tensorflow_learning_result.png', dpi=150, bbox_inches='tight')
print("✓ Graph saved as 'tensorflow_learning_result.png'")
print()

plt.show()

# ==============================================================================
# STEP 7: LOOK INSIDE THE "BRAIN"
# ==============================================================================
print("STEP 7: Looking Inside the Neural Network's 'Brain'")
print("-" * 70)
print("The computer learned a formula using these internal values:")
print()

# Get the weights (the learned parameters)
weights = model.get_weights()
weight = weights[0][0][0]  # The slope it learned
bias = weights[1][0]       # The intercept it learned

print(f"The computer's formula: y = {weight:.4f} × x + {bias:.4f}")
print(f"The correct formula:    y = 2.0000 × x + 1.0000")
print()
print("How close did it get?")
print(f"  Slope (should be 2.0):  {weight:.4f} → Error: {abs(weight - 2.0):.4f}")
print(f"  Y-intercept (should be 1.0): {bias:.4f} → Error: {abs(bias - 1.0):.4f}")
print()

# ==============================================================================
# STEP 8: SHOW LEARNING PROGRESS
# ==============================================================================
print("STEP 8: How Did Learning Progress Over Time?")
print("-" * 70)

# Plot the learning curve
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'])
plt.xlabel('Practice Attempt (Epoch)', fontsize=12)
plt.ylabel('Mistake Size (Loss)', fontsize=12)
plt.title('Learning Progress: Computer Getting Better Over Time', 
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Annotate key points
plt.annotate('Started here\n(making big mistakes)', 
             xy=(0, history.history['loss'][0]), 
             xytext=(50, history.history['loss'][0]),
             arrowprops=dict(arrowstyle='->', color='red', lw=2),
             fontsize=10, color='red')

plt.annotate('Ended here\n(much better!)', 
             xy=(499, history.history['loss'][-1]), 
             xytext=(400, history.history['loss'][-1] + 5),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=10, color='green')

plt.savefig('learning_progress.png', dpi=150, bbox_inches='tight')
print("✓ Learning progress graph saved as 'learning_progress.png'")
print()

plt.show()

# ==============================================================================
# SUMMARY AND EXPLANATION
# ==============================================================================
print("=" * 70)
print("SUMMARY: WHAT JUST HAPPENED?")
print("=" * 70)
print()
print("🎓 WHAT WE DID:")
print("   1. Showed the computer 6 examples of x and y values")
print("   2. The computer practiced 500 times to find the pattern")
print("   3. It figured out the formula almost perfectly!")
print("   4. We tested it with new numbers it had never seen")
print()
print("🧠 HOW IT LEARNED:")
print("   - Started with random guesses")
print("   - Measured how wrong each guess was")
print("   - Adjusted its internal 'formula' to do better")
print("   - Repeated until it got really good")
print()
print("💡 WHY THIS IS AMAZING:")
print("   - We didn't tell it the formula (y = 2x + 1)")
print("   - It figured it out from examples alone!")
print("   - This is how computers learn to:")
print("     • Recognize faces in photos")
print("     • Understand spoken words")
print("     • Translate languages")
print("     • Play games like chess")
print("     • Drive cars")
print()
print("🚀 REAL-WORLD APPLICATIONS:")
print("   - Medical diagnosis from X-rays")
print("   - Spam email detection")
print("   - Music and movie recommendations")
print("   - Weather prediction")
print("   - Self-driving cars")
print("   - Voice assistants (Siri, Alexa)")
print()
print("=" * 70)
print("CONCLUSION")
print("=" * 70)
print()
print("You just witnessed MACHINE LEARNING in action!")
print()
print("The computer learned from examples, just like you learn from")
print("practice problems in school. The more it practiced, the better")
print("it got at predicting the answer.")
print()
print("This simple example used only 1 input and 1 output, but")
print("modern neural networks can have:")
print("  - Thousands of inputs")
print("  - Millions of neurons")
print("  - Multiple layers")
print()
print("That's how they can do amazing things like understand speech,")
print("recognize objects in images, and even write stories!")
print()
print("=" * 70)
print("✓ TEST COMPLETE!")
print("=" * 70)
