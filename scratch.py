import numpy
import matplotlib.pyplot as plt

#function changers
lr = 0.01

a_x1 = numpy.random.randn(100) + 2
a_x2 = numpy.random.randn(100) + 2
b_x1 = numpy.random.randn(100) + 5
b_x2 = numpy.random.randn(100) + 5

a = numpy.column_stack([a_x1, a_x2])
b = numpy.column_stack([b_x1, b_x2])
x = numpy.vstack([a, b])
y = numpy.concatenate([numpy.zeros(100), numpy.ones(100)])
w1 = 0
w2 = 0
slopes = [w1,w2]
intercept = 0

x_mean = x.mean(axis = 0) #axis = 0 collapses down rows, so we get 2 means. axis = 1 is columns
x_std = x.std(axis = 0)
x_norm = ((x - x_mean) / x_std)

for i in range(1000):
    score = x_norm @ slopes + intercept
    sigmoid = 1 / (1 + numpy.exp(-score))
    result = ((sigmoid) ** y) * ((1 - sigmoid) ** (1 - y))
    loss = -numpy.log(result).mean()
    if (i % 100 == 0):
        print(loss)

    grad_b = (sigmoid - y)
    grad_w1 = (grad_b * x_norm[:,0]).mean()
    grad_w2 = (grad_b * x_norm[:,1]).mean()
    grad_b = grad_b.mean()

    intercept = intercept - lr * grad_b
    w1 = w1 - lr * grad_w1
    w2 = w2 - lr * grad_w2
    slopes = [w1, w2]

while True:
    guess_x1 = float(input("What x coordinate do you want to be predicted?: "))
    guess_x2 = float(input("What y coordinate do you want to be predicted?: "))
    guess = numpy.array([guess_x1, guess_x2])

    guess_norm = ((numpy.array(guess) - x_mean)/ x_std)
    score_guess = guess_norm @ slopes + intercept
    p = 1 / (1 + numpy.exp(-score_guess))
    if p > 0.5:
        print("The point you chose is in group B")
        print(f"Confidence: {(p*100):.2f}%")
    else:
        print("The point you chose is in group A")
        print(f"Confidence: {((1-p)*100):.2f}%")



