import numpy
import matplotlib.pyplot as plt

xValues = numpy.random.randn(100) * 5/3 + 5
numpy.sort(xValues)
varianceNoise = 4 #This controls how "random" our data is
learningRate = 0.01 #This makes learning very slow or very fast. Lower is slower.
w = 0
b = 0

noise = varianceNoise * numpy.random.randn(100)
y = 2 * xValues + 3 + noise 
xNorm = (xValues - xValues.mean()) / xValues.std()

losses = []

for i in range(500):
    y_pred = w * xNorm + b

    loss = (y_pred - y) ** 2 #calculates the loss of the function
    losses.append(loss)

    error = y_pred - y
    grad_w = (2 * xNorm * error).mean() #partial derivative
    grad_b = (2 * error).mean() #partial derivative

    w = w - learningRate * grad_w
    b = b - learningRate * grad_b

w_raw = w / xValues.std()
b_raw = b - w * xValues.mean() / xValues.std()

plt.scatter(xValues, y)
plt.plot(xValues, w_raw * xValues + b_raw)
plt.show()

print(w_raw, b_raw, loss.mean())