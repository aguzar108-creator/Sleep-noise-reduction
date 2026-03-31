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

def zero_crossing_count_thresh(signal, eps=1e-6):
    s = signal.copy()
    s[np.abs(s) < eps] = 0
    return np.sum(np.diff(np.sign(s)) != 0)


def compute_fft_power(x, fs):
    fft_vals = np.fft.rfft(x, axis=1)
    power = np.abs(fft_vals) ** 2
    freq = np.fft.rfftfreq(x.shape[1], d=1/fs)
    return freq, power


def band_power(freq, power, fmin, fmax):
    idx = (freq >= fmin) & (freq < fmax)
    return power[:, idx].mean(axis=1)

from sklearn.metrics import mean_absolute_error

def permutation_importance_keras(model, X, y, n_repeats=10, random_state=0):
    rng = np.random.RandomState(random_state)

    # baseline（モデル出力は log1p スケールなので expm1 で戻す）
    base_pred = np.expm1(model.predict(X, verbose=0).reshape(-1))
    base_pred = np.clip(base_pred, 0.0, 100.0)
    base_mae = mean_absolute_error(y, base_pred)

    importances = np.zeros(X.shape[1], dtype=np.float64)

    for j in range(X.shape[1]):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            idx = rng.permutation(X.shape[0])
            Xp[:, j] = Xp[idx, j]  # j列だけシャッフル

            pred = np.expm1(model.predict(Xp, verbose=0).reshape(-1))
            pred = np.clip(pred, 0.0, 100.0)

            mae = mean_absolute_error(y, pred)
            deltas.append(mae - base_mae)

        importances[j] = np.mean(deltas)

    return base_mae, importances


def test_model(model, scaler):
    fold = filemani.data2
    rm = []
    results = []

    X_all = []
    y_all = []


    for fpath in fold:        
        subject_id = fpath[0].split("/")[-1][:5]
        tree = ET.parse(fpath[1])
        root = tree.getroot()
        Duration = int(root.findall(
            './/{http://www.respironics.com/PatientStudy.xsd}Duration'
        )[0].text)

        N_epo = Duration // 30
        edf = pyedflib.EdfReader(fpath[0])

        Fp1 = edf.readSignal(0)
        Fp1 = Fp1[:N_epo * 30 * 200]

        Nu2 = edf.readSignal(5)
        Nu2 = Nu2[29::30].reshape(-1)

        X_wave = []
        y = []

        for i in range(N_epo):
            X_wave.append(Fp1[i*6000:(i+1)*6000])
            y.append(Nu2[i])

        X_wave = np.array(X_wave, dtype=np.float32)

        # 波形正規化（学習時と同じ）
        X_wave = (X_wave - np.mean(X_wave, axis=1, keepdims=True)) / (
            np.std(X_wave, axis=1, keepdims=True) + 1e-6
        )

        y = np.array(y)

        # ==========================
        # ここから特徴量抽出
        # ==========================

        zc = np.array([
            zero_crossing_count_thresh(sig)
            for sig in X_wave
        ])

        fs = 250
        freq, power = compute_fft_power(X_wave, fs)

        delta = band_power(freq, power, 1, 4)
        theta = band_power(freq, power, 4, 8)
        alpha = band_power(freq, power, 8, 13)
        beta  = band_power(freq, power, 13, 30)

        total = delta + theta + alpha + beta + 1e-8

        alpha_rel = alpha / total
        theta_rel = theta / total
        beta_rel  = beta  / total

        alpha_log = np.log(alpha_rel + 1e-8)
        theta_log = np.log(theta_rel + 1e-8)
        beta_log  = np.log(beta_rel  + 1e-8)
        high = band_power(freq, power, 30, 80)
        high_log = np.log(high + 1e-8)

        ratio1_log = np.log(alpha / (theta + 1e-8) + 1e-8)
        ratio2_log = np.log(alpha / (beta  + 1e-8) + 1e-8)

        # ★ 7入力ベクトル作成
        X_feat = np.stack([
            zc,
            beta_log,
            ratio2_log,
            high_log
        ], axis=1)

        import joblib
        scaler = joblib.load("scaler.pkl")

        # 学習時と同じ scaler を使用
        X_feat = scaler.transform(X_feat)
        predictions = model.predict(X_feat).reshape(-1)
        predictions = np.expm1(predictions)

        # 指標計算
        rmse = np.sqrt(mean_squared_error(y, predictions))
        mae  = mean_absolute_error(y, predictions)
        r    = np.corrcoef(y, predictions)[0, 1]

        results.append({
            "subject": subject_id,
            "rmse": rmse,
            "mae": mae,
            "r": r,
            "n_epoch": len(y)
        })

        # 予測
        predictions = model.predict(X_feat).reshape(-1)# * 100.0
        
        # 学習時 log1p しているなら
        predictions = np.expm1(predictions)
        predictions = np.clip(predictions, 0.0, 100.0)

        pred.extend(predictions.tolist())

        trued.extend(y.tolist())

        rm.append(mean_squared_error(y, predictions))

                # 学習時と同じ scaler を使用
        X_feat = scaler.transform(X_feat)

        # ★ permutation用に貯める（全testを結合）
        X_all.append(X_feat)
        y_all.append(y.copy())

        
    X_all = np.concatenate(X_all, axis=0)   # (N_total, 7)
    y_all = np.concatenate(y_all, axis=0)   # (N_total,)

    return results, X_all, y_all
    #return results#np.sqrt(sum(rm)/len(rm))




# モデルをテスト

# 2. モデルを読み込む
filename = 'fp1model.pkl'
#model = pickle.load(open(filename, 'rb'))

model = tf.keras.models.load_model(
    "my_model.keras",
    #custom_objects={"loss_fn": (loss_fn)}
)

import joblib
scaler = joblib.load("scaler.pkl")

pred.clear()
trued.clear()
hist.clear()

import pandas as pd
import matplotlib.pyplot as plt

results, X_test, y_test = test_model(model, scaler)
df = pd.DataFrame(results)
print(df)

feature_names = [
    "zc",
    "beta_log",
    "log(alpha/beta)",
    "highlog"
]

base_mae, imps = permutation_importance_keras(
    model, X_test, y_test,
    n_repeats=10,
    random_state=42
)

print("Baseline MAE:", base_mae)
for name, v in sorted(zip(feature_names, imps), key=lambda x: x[1], reverse=True):
    print(f"{name}: {v:.6f} (MAE increase)")

plt.figure(figsize=(8,4))
order = np.argsort(imps)[::-1]
plt.bar(np.array(feature_names)[order], imps[order])
plt.xticks(rotation=45, ha="right")
plt.ylabel("RMSE increase by permutation")
plt.title("Permutation Importance (test set)")
plt.tight_layout()
plt.show()
plt.savefig("perm_importance.png")

plt.figure(figsize=(8,4))
plt.bar(df["subject"], df["rmse"])
plt.xticks(rotation=90)
plt.title("RMSE per subject")
plt.show()
plt.savefig("bara.png")

plt.figure()
plt.hist(trued, bins=50, alpha=0.5)
plt.hist(pred, bins=50, alpha=0.5)
plt.xlabel("Resistance (kOhm)")
plt.ylabel("Count")
plt.title("True vs Predicted Resistance")
plt.show()
plt.savefig("nuhist.png")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

pred = np.array(pred)
trued = np.array(trued)

# 相関・R2も出す
r = np.corrcoef(trued, pred)[0, 1]
r2 = r2_score(trued, pred)

plt.figure(figsize=(7, 7))

plt.scatter(trued, pred, alpha=0.4)

# y=x 基準線
min_val = min(trued.min(), pred.min())
max_val = max(trued.max(), pred.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')

plt.xlabel("True value (Nu)")
plt.ylabel("Predicted value (Nu)")
plt.title(f"Prediction vs True\nr={r:.3f}, R2={r2:.3f}")

plt.grid(True)
plt.tight_layout()
plt.savefig("pred_vs_true.png")
plt.show()

print("y min:", np.min(trued))
print("y max:", np.max(trued))
print("y mean:", np.mean(trued))

plt.hist(trued, bins=50)
plt.savefig("Nu2map.png")
plt.show()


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