import matplotlib.pyplot as plt

loss = []

with open("loss.txt") as f:
    for line in f:
        loss.append(float(line.strip()))
        print(line)

plt.figure(figsize=(10,6))
plt.yscale('log')
plt.plot(loss)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Gradient Descent Convergence")
plt.savefig("Loss.png")
plt.show()
