import mne
import numpy as np
import glob
import xml.etree.ElementTree as ET
import pyedflib
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from sklearn.metrics import mean_tweedie_deviance
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import filemani
import csv
import pprint
import tensorflow as tf
from tensorflow.keras import backend as K
#from __future__ import absolute_import, division, print_function,unicode_literals

from tensorflow.keras.layers import GlobalAveragePooling1D

# TensorFlow、Keras
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

# ヘルパーライブラリ
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit



#カスタム使う呪文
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

import numpy as np

@tf.keras.saving.register_keras_serializable(package="Custom")
class WeightedMAE(tf.keras.losses.Loss):
    def __init__(self, name="weighted_mae"):
        super().__init__(name=name)

    def call(self, y_true, y_pred):
        # Nuは0〜100想定
        weight = 1.0 + 3.0 * (y_true / 100.0)
        return tf.reduce_mean(weight * tf.abs(y_true - y_pred))

    def get_config(self):
        return super().get_config()


def zero_crossing_count(signal):
    """
    signal: (T,) の1次元配列
    """
    return np.sum(np.diff(np.sign(signal)) != 0)

def zero_crossing_count_thresh(signal, eps=1e-6):
    s = signal.copy()
    s[np.abs(s) < eps] = 0
    return np.sum(np.diff(np.sign(s)) != 0)

# EDFファイルの読み込み
edf_file = '/home/snagi/insomno/data2/i2715_ir25243_IM290102_20220528001625.edf'
raw_data = mne.io.read_raw_edf(edf_file, preload=True)

#fold = [['insomno/device_data2/i1019_ir16766/i1019_ir16766_IK100119_20000101000000.edf','insomno/device_data2/i1019_ir16766/mt99/00001376-Edf-192.168.1.176.rml']]
fold = filemani.data1

sequence_length = 6000  # 1秒分のデータ
channels = 1

# 1D-CNNモデルの構築
from tensorflow.keras.layers import GlobalAveragePooling1D

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])



y_true = [2, 0, 1, 4]
y_pred = [0.5, 0.5, 2., 2.]

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="mae",
    metrics=["mae"]
)


x=[]
y=[]
groups=[]   # ★追加：被験者ID

for fpath in fold:
    #if fpath in ftest:
     #   continue
    
    subject_id = fpath[0].split("/")[-1][:5]   # ★追加
    tree = ET.parse(fpath[1])
    root = tree.getroot()
    t_dur = root.findall('.//{http://www.respironics.com/PatientStudy.xsd}Duration')
    Duration = int(t_dur[0].text)
    N_epo = Duration // 30 #長さを計算している　エポック数はデータによって違う　判定したエポック数を取り出している
    edf = pyedflib.EdfReader(fpath[0])
            
    [ch0, ch1, ch2, ch3] = [0, 1, 2, 3]
    Fp1 = edf.readSignal(ch0)
    Fp1 = Fp1[:N_epo * 30 * 200] #判定結果に対応するシグナルを切り出している　#1エポック30秒　サンプルレート200
    Fp2 = edf.readSignal(ch1)
    Fp2 = Fp2[:N_epo * 30 * 200]
    A1 = edf.readSignal(ch2)
    A1 = A1[:N_epo * 30 * 200]
    A2 = edf.readSignal(ch3)
    A2 = A2[:N_epo * 30 * 200]

    Nu2 = edf.readSignal(5) #NUが接触抵抗値
    Nu3 = edf.readSignal(6)
    Nu5 = edf.readSignal(8)
    Nu6 = edf.readSignal(9)

    Nu2 = Nu2[29::30].reshape(-1, 1) #型変換してる
    Nu3 = Nu3[29::30].reshape(-1, 1)
    Nu5 = Nu5[29::30].reshape(-1, 1)
    Nu6 = Nu6[29::30].reshape(-1, 1)

    i=0

    #1000サンプルごとのスライディングウィンドウを作成
    window_size = 1000
    step_size = 500

    from tensorflow.keras import layers, models
    
    for i in range(N_epo):
            x.append(Fp1[i*6000:(i+1)*6000])
            y.append(float(Nu2[i]))
            groups.append(subject_id)   # ★追加：このエポックの被験者ID

x = np.array(x)
x = np.expand_dims(x, axis=-1)  # (N, 6000, 1)
zc = np.array([zero_crossing_count_thresh(xi.reshape(-1)) for xi in x])
# 各サンプルをゼロ平均・1標準偏差に(gpt)
x = (x - np.mean(x, axis=1, keepdims=True)) / (
     np.std(x, axis=1, keepdims=True) + 1e-6)

y = np.clip(y, 0.0, 100.0)
#y = y / 100.0   # ← これだけでOK
y = np.log1p(y)

def compute_fft_power(x, fs):
    """
    x: (N, T, C)
    return: freq, power (N, F)
    """
    N, T, C = x.shape

    fft_vals = np.fft.rfft(x, axis=1)   # 時間方向FFT
    power = np.abs(fft_vals) ** 2        # (N, F, C)

    power_mean = power.mean(axis=2)      # チャンネル平均
    freq = np.fft.rfftfreq(T, d=1/fs)

    return freq, power_mean

fs = 200  # 例：250Hz
freq, power = compute_fft_power(x, fs)


bands = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
}

def band_power(freq, power, band):
    fmin, fmax = band
    idx = (freq >= fmin) & (freq < fmax)
    return power[:, idx].mean(axis=1)

features = []

for band in bands.values():
    bp = band_power(freq, power, band)
    features.append(bp)

X_fft = np.stack(features, axis=1)

N = x.shape[0]
X_fft.shape == (N, 4)  # delta, theta, alpha, beta

alpha = X_fft[:, 2]
beta = X_fft[:, 3]
theta = X_fft[:, 1]

total_power = X_fft.sum(axis=1)

alpha_rel = alpha / (total_power + 1e-8)
theta_rel = theta / (total_power + 1e-8)
beta_rel  = beta  / (total_power + 1e-8)

alpha_rel_log = np.log(alpha_rel + 1e-8)
theta_rel_log = np.log(theta_rel + 1e-8)
beta_rel_log  = np.log(beta_rel + 1e-8)

alpha_theta_ratio = alpha / (theta + 1e-8)
alpha_beta_ratio  = alpha / (beta + 1e-8)
ratio1_log = np.log(alpha_theta_ratio + 1e-8)
ratio2_log = np.log(alpha_beta_ratio + 1e-8)
high = band_power(freq, power, (30, 80))
high_log = np.log(high + 1e-8)

mask = np.log(alpha + 1e-8) >= -10

zc = zc[mask]
alpha_log = alpha_rel_log[mask]
beta_log = beta_rel_log[mask]
theta_log = theta_rel_log[mask]
ratio1_log = ratio1_log[mask]
ratio2_log = ratio2_log[mask]
high_log = high_log[mask]
y = y[mask]
groups = np.array(groups)
groups = groups[mask]   # ★これ忘れるとズレて崩壊します


metrics = ['loss', 'mae']  # 使用する評価関数を指定

plt.figure(figsize=(10, 5))  # グラフを表示するスペースを用意


X = np.stack([
    zc,
    beta_log,
    ratio2_log,
    high_log
], axis=1)

split = int(len(X) * 0.8)

from sklearn.model_selection import train_test_split

from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(gss.split(X, y, groups=groups))

X_train, X_val = X[train_idx], X[val_idx]
y_train, y_val = y[train_idx], y[val_idx]

from sklearn.preprocessing import StandardScaler
import joblib

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

joblib.dump(scaler, "scaler.pkl")

import scipy.stats as stats


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64
)


#history = model.fit(x, y, epochs=20, batch_size=32, validation_split=0.2)

for i in range(len(metrics)):
    metric = metrics[i]

    plt.subplot(1, 2, i+1)  # figureを1×2のスペースに分け、i+1番目のスペースを使う
    plt.title(metric)  # グラフのタイトルを表示
    
    plt_train = history.history[metric]  # historyから訓練データの評価を取り出す
    plt_test  = history.history['val_' + metric]
    
    plt.plot(plt_train, label='training')  # 訓練データの評価をグラフにプロット
    plt.plot(plt_test, label='test')  # テストデータの評価をグラフにプロット
    plt.legend()  # ラベルの表示

plt.savefig("metricsnn.png")
filename = 'fp1model.pkl'
model.save("my_model.keras")