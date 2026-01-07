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

# Show learning progress
print("Learning Progress (First, Middle, Last):")
print(f"  After 1st practice:    Error = {history.history['loss'][0]:.4f}")
print(f"  After 250th practice:  Error = {history.history['loss'][249]:.4f}")
print(f"  After 500th practice:  Error = {history.history['loss'][-1]:.4f}")
print()
print("Notice how the error gets smaller! The computer is learning! 📚")
print()

# ==============================================================================
# STEP 5: TEST THE MODEL (SEE WHAT IT LEARNED)
# ==============================================================================
print("STEP 5: Testing What the Computer Learned")
print("-" * 70)
print("Let's see if the computer figured out the pattern!")
print()

# Test with new values the computer has never seen before
test_values = np.array([7.0, 8.0, 10.0, 100.0])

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

    print(f"│  {x_test:6.1f}  │   {prediction:8.2f}   │   {correct_answer:8.2f}   │  {error:6.2f}   │")

print("└────────┴────────────┴────────────┴──────────┘")
print()

if all(abs(model.predict(np.array([[x]]), verbose=0)[0][0] - (2*x + 1)) < 0.5 for x in test_values):
    print("✓ EXCELLENT! The computer learned the pattern very well! 🎉")
else:
    print("⚠ The computer learned something, but could use more practice!")
print()

# ==============================================================================
# STEP 6: LOOK INSIDE THE "BRAIN"
# ==============================================================================
print("STEP 6: Looking Inside the Neural Network's 'Brain'")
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
print(f"  Slope (should be 2.0):       {weight:.4f} → Error: {abs(weight - 2.0):.4f}")
print(f"  Y-intercept (should be 1.0): {bias:.4f} → Error: {abs(bias - 1.0):.4f}")
print()

# ==============================================================================
# INTERACTIVE TEST
# ==============================================================================
print("STEP 7: Try It Yourself!")
print("-" * 70)
print("Let's test the computer with YOUR own numbers!")
print()

try:
    user_input = input("Enter a number (or press Enter to skip): ")
    if user_input.strip():
        x_user = float(user_input)
        prediction = model.predict(np.array([[x_user]]), verbose=0)[0][0]
        correct = 2 * x_user + 1
        
        print()
        print(f"You entered: x = {x_user}")
        print(f"Computer predicted: y = {prediction:.2f}")
        print(f"Correct answer:     y = {correct:.2f}")
        print(f"Error: {abs(prediction - correct):.4f}")
        print()
except:
    print("Skipping interactive test...")
    print()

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
print("   - Started with random guesses (big errors)")
print("   - Measured how wrong each guess was")
print("   - Adjusted its internal 'formula' to do better")
print("   - Repeated until it got really good (small errors)")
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
print("   - Language translation (Google Translate)")
print("   - Face recognition (unlock your phone)")
print()
print("=" * 70)
print("KEY CONCEPTS YOU LEARNED")
print("=" * 70)
print()
print("1. MACHINE LEARNING")
print("   Computers learn from examples instead of being explicitly programmed")
print()
print("2. NEURAL NETWORKS")
print("   Computer models inspired by how the human brain works")
print()
print("3. TRAINING")
print("   The process of showing examples to the computer so it can learn")
print()
print("4. PREDICTION")
print("   Using what was learned to make guesses about new data")
print()
print("5. LOSS/ERROR")
print("   How we measure how wrong the computer's guesses are")
print()
print("6. OPTIMIZATION")
print("   The process of getting better by reducing errors")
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
print("This simple example used only:")
print("  - 6 training examples")
print("  - 1 input (x)")
print("  - 1 neuron")
print("  - 1 output (y)")
print()
print("But modern neural networks can have:")
print("  - Millions of training examples")
print("  - Thousands of inputs")
print("  - Billions of neurons")
print("  - Multiple outputs")
print()
print("That's how they can do amazing things like understand speech,")
print("recognize objects in images, write stories, and even create art!")
print()
print("=" * 70)
print("✓ TEST COMPLETE! You now understand the basics of TensorFlow! 🎓")
print("=" * 70)
print()
print("Next steps:")
print("  - Try changing the training data in the code")
print("  - Try more complex formulas (like y = x² or y = 3x + 5)")
print("  - Learn about deeper networks with multiple layers")
print("  - Explore image recognition and text processing")
print()
