# This is a simple test of TensorFlow, explained like you're in high school.
# TensorFlow is a tool that helps computers do math really fast, especially with lots of numbers.
# It's like a super calculator for building smart programs, like those that recognize pictures or predict things.

# First, we need to tell Python we want to use TensorFlow. We import it, like getting a book from the library.
import tensorflow as tf

# Now, let's create some "tensors". Think of tensors as boxes that hold numbers.
# They're like lists or arrays, but TensorFlow can do math on them quickly.

# Here's a tensor with just one number: 5. We call it 'a'.
a = tf.constant(5.0)  # tf.constant means it doesn't change, like a fixed number.

# Another tensor with 3.0, called 'b'.
b = tf.constant(3.0)

# Let's add them together! Like 5 + 3 = 8.
# In TensorFlow, we use tf.add to do this.
sum_result = tf.add(a, b)

# We can also multiply them: 5 * 3 = 15.
multiply_result = tf.multiply(a, b)

# To see the answers, we need to "run" the calculations.
# TensorFlow is lazy - it plans the math but doesn't do it until you ask.
# We use tf.print to show the results.
print("Adding 5 and 3:")
tf.print(sum_result)  # This should print 8.0

print("Multiplying 5 and 3:")
tf.print(multiply_result)  # This should print 15.0

# Let's try with lists of numbers. Like adding two lists: [1, 2] + [3, 4] = [4, 6]
list_a = tf.constant([1.0, 2.0])  # A list with two numbers
list_b = tf.constant([3.0, 4.0])  # Another list

list_sum = tf.add(list_a, list_b)

print("Adding two lists [1, 2] and [3, 4]:")
tf.print(list_sum)  # Should print [4, 6]

# Cool, right? TensorFlow can handle big lists or even pictures (which are big lists of numbers).
# This is the basics - you can build more complex stuff from here!