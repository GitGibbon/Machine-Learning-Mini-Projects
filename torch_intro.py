import torch

lr = 0.01
a = torch.randn(100, 2) + 2
b = torch.randn(100, 2) + 5
y1 = torch.zeros(100)
y2 = torch.ones(100)
data = torch.cat([a, b], dim=0)
y = torch.cat([y1, y2], dim=0)

# dim = 0 means that the std and average are collapsed along the first axis, not the second
# this results in 2 means and two stds rather than 200.
mean = data.mean(dim=0)
std = data.std(dim=0)
data_n = ((data - mean)/std)
data_n = data_n.to(float)

w = torch.tensor([0,0], dtype = float, requires_grad=True)
y_int = torch.tensor([0], dtype = float, requires_grad=True)

for i in range(1000):
    # the @ performs matrix multiplacation
    # the score also represents the models raw "evidence" that this is group B
    score = data_n @ w + y_int
    # the sigmoid is that score that we use exponents to squash into a percent it is B
    sigmoid = torch.sigmoid(score)
    final = ((sigmoid) ** y) * ((1 - sigmoid) ** (1 - y))
    # we use log to heavily punish wrong answers that are "confident"
    loss = -torch.log(final).mean()
    loss.backward()
    with torch.no_grad():
        w -= w.grad * lr
        y_int -= y_int.grad * lr
        w.grad.zero_()
        y_int.grad.zero_()

while True:
    x_guess = float(input("What x coordinate would you like to search? "))
    y_guess = float(input("What y coordinate would you like to search? "))
    guess = torch.tensor([x_guess,y_guess], dtype = float)
    with torch.no_grad():
        guess_norm = (guess - mean) / std
        # When we print guess_score, we get a value for grad_fn because we made
        # guess score with w and y_int, so it assumes we want a record of the gradients for later
        guess_score = guess_norm @ w + y_int
        # each grad_fn links to the grad_fn of it's inputs to calculate the gradient
        p = torch.sigmoid(guess_score)
    if p > 0.5:
        print(f"This point is in cluster B. Confidence: {((p.item()) * 100):.2f}%")
    else:
        print(f"This point is in cluster A. Confidence: {((1 - p.item()) * 100):.2f}%")