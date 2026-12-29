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

layer = torch.nn.Linear(2, 1)

loss_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(layer.parameters(), lr=lr)
for i in range(1000):
    # the score also represents the models raw "evidence" that this is group B
    optimizer.zero_grad()  
    score = layer(data_n).squeeze(dim=1)
    loss = loss_fn(score, y)
    loss.backward()
    optimizer.step()

while True:
    x_guess = float(input("What x coordinate would you like to search? "))
    y_guess = float(input("What y coordinate would you like to search? "))
    guess = torch.tensor([x_guess,y_guess], dtype = float)
    with torch.no_grad():
        guess_norm = (guess - mean) / std
        guess_norm = guess_norm.to(torch.float32)
        # When we print guess_score, we get a value for grad_fn because we made
        # guess score with w and y_int, so it assumes we want a record of the gradients for later
        guess_score = layer(guess_norm)
        # each grad_fn links to the grad_fn of it's inputs to calculate the gradient
        p = torch.sigmoid(guess_score)
    if p > 0.5:
        print(f"This point is in cluster B. Confidence: {((p.item()) * 100):.2f}%")
    else:
        print(f"This point is in cluster A. Confidence: {((1 - p.item()) * 100):.2f}%")