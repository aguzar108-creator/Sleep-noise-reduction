import pyedflib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import mne
import glob
import xml.etree.ElementTree as ET
import pickle
import pandas as pd
from sklearn.metrics import mean_squared_error
from mne import io
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
import filemani
import matplotlib.pyplot as plt
import csv
import pprint
from tensorflow.keras import backend as K

hist = []
pred = []
trued =[]


#def tweedie_loss(p):

@tf.keras.saving.register_keras_serializable(package="Custom")
class TweedieLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        p=1.5,
        reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
        name="tweedie_loss",
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.p = p

    def call(self, y_true, y_pred):
        y_pred = tf.maximum(y_pred, 1e-6)
        y_true = tf.maximum(y_true, 1e-6)

        p = self.p
        term1 = tf.pow(y_true, 2 - p) / ((1 - p) * (2 - p))
        term2 = y_true * tf.pow(y_pred, 1 - p) / (1 - p)
        term3 = tf.pow(y_pred, 2 - p) / (2 - p)
        dev = 2 * (term1 - term2 + term3)

        return tf.reduce_mean(dev, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"p": self.p})
        return config

# EDFファイルの読み込み関数
def load_edf(file_path):
    # EDFファイルを開く
    with pyedflib.EdfReader(file_path) as f:
        # データの取得
        num_signals = f.signals_in_file
        signal_labels = f.getSignalLabels()
        signals = np.zeros((num_signals, f.getNSamples()[0]))  # 各信号のサンプル数は同じと仮定

        for i in range(num_signals):
            signals[i, :] = f.readSignal(i)
    
    return signals, signal_labels

# モデルを使って予測する関数
def predict_with_model(model, X, y_true):
    # 予測
    predictions = model.predict(X).reshape(-1) * 100.0

    # ★ 0〜100 に制限（ここが目的）
    predictions = np.clip(predictions, 0.0, 100.0)

    # 保存
    pred.extend(predictions.tolist())
    print(pred)

    # RMSE
    rmse = mean_squared_error(y_true.reshape(-1), predictions)

    # 絶対誤差
    hist.extend(np.abs(predictions - y_true.reshape(-1)))

    return rmse


# テストの実行
def test_model(model):
    j=0
    #fold =[['/home/snagi/insomno/i2716_ir25253_IM290105_20220528231130.edf','/home/snagi/insomno/i2716_ir25253_IM290105_20220528231130.rml']]
    fold = filemani.data2
    pre = []
    tr = []
    rm = []

    for fpath in fold: 
        tree = ET.parse(fpath[1])
        root = tree.getroot()
        t_dur = root.findall('.//{http://www.respironics.com/PatientStudy.xsd}Duration')
        Duration = int(t_dur[0].text)
        N_epo = Duration // 30 #長さを計算している　エポック数はデータによって違う　判定したエポック数を取り出している
        edf = pyedflib.EdfReader(fpath[0])
            
        [ch0, ch1, ch2, ch3] = [0, 1, 2, 3]
        Fp1 = edf.readSignal(ch0)
        Fp1 = Fp1[:N_epo * 30 * 200] #判定結果に対応するシグナルを切り出している　#1エポック30秒　サンプルレート200
        Nu2 = edf.readSignal(5) #NUが接触抵抗値
        Nu2 = Nu2[29::30].reshape(-1, 1) #型変換してる        
        
        X = []
        y = []
        for i in range(N_epo):
            X.append(Fp1[i*6000:(i+1)*6000])
            y.append(Nu2[i])
        X = np.array(X, dtype=np.float32)
        # 学習時と同じ正規化
        X = (X - np.mean(X, axis=1, keepdims=True)) / (
            np.std(X, axis=1, keepdims=True) + 1e-6
        )
        # channel 次元追加
        X = np.expand_dims(X, axis=-1)   # (N, 6000, 1)

        y = np.array(y)
        
        for i in range(len(y)):
            trued.append(y[i][0])
        
        #np.set_printoptions(threshold=1000000) #省略されないようにしてる
        #print(y)
        
        rmaray = predict_with_model(model, X,y)
        rm.append(rmaray)

    avg = sum(rm)/len(rm)
    rmse = np.sqrt(avg)

    #print("RMSE",rmse)

# モデルをテスト

# 2. モデルを読み込む
filename = 'fp1model.pkl'
#model = pickle.load(open(filename, 'rb'))

model = tf.keras.models.load_model(
    "my_model.keras",
    #custom_objects={"loss_fn": (loss_fn)}
)


pred.clear()
trued.clear()
hist.clear()
test_model(model)

fig, ax = plt.subplots()
ax.plot(pred, trued)
plt.savefig("data.png")

fig = plt.figure()
ax = fig.add_subplot(1,1,1)

ax.hist(hist, bins=50)
ax.set_title('abs histglam')
ax.set_xlabel('x')
ax.set_ylabel('y')
plt.savefig("hist.png")


mae = mean_absolute_error(trued, pred)
print('MAE : {:.3f}'.format(mae))# {:.3f}で小数点以下は3桁で表示

rmse = np.sqrt(mean_squared_error(trued, pred))
print('RMSE : {:.3f}'.format(rmse))

print("y NaN:", np.isnan(pred).any())
print("y inf:", np.isinf(pred).any())
print("y min:", np.min(pred))
print("y max:", np.max(pred))


pred = np.array(pred)
trued = np.array(trued)

plt.figure(figsize=(6, 6))
plt.scatter(trued, pred, alpha=0.5)

# y=x の基準線
min_val = min(trued.min(), pred.min())
max_val = max(trued.max(), pred.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')

plt.xlabel("True value (Nu)")
plt.ylabel("Predicted value (Nu)")
plt.title("Prediction vs True")
plt.grid(True)

plt.tight_layout()
plt.savefig("pred_vs_true.png")
plt.show()