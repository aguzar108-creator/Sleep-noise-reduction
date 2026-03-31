import glob
import matplotlib.pyplot as plt

batch_size = '128'
f_all = glob.glob('./stage_weights_fine/1*attention_feature_0*_*h5')
f_all.sort()

loss = []
for f in f_all:
    loss.append(float(f[-11:-3]))

print(loss.index(min(loss))+1)

plt.xlabel('epoch')
plt.ylabel('loss')
x = list(range(len(loss)+1))
del x[0]
plt.plot(x, loss)
plt.savefig('learning_curve.png')