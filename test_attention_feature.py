import tracemalloc


def format_bytes(size):
    power = 2 ** 10  # 2**10 = 1024
    n = 0
    power_labels = ['B', 'MB', 'GB', 'TB']
    while size > power and n <= len(power_labels):
        size /= power
        n += 1
    return 'current used memory: {:.3f} {}'.format(size, power_labels[n])


def log_memory():
    snapshot = tracemalloc.take_snapshot()
    size = sum([stat.size for stat in snapshot.statistics('filename')])
    print(format_bytes(size))


tracemalloc.start()
print('-- start --')
log_memory()

import glob
import xml.etree.ElementTree as ET
import pyedflib
import matplotlib.pyplot as plt
import pickle

import time  # to measure analysis time.
import os  # for getting the information of os.(current directory, etc.)
import struct  # for unpacking the binary file data.
import math  # for using floor function used in model.
import scipy
import copy
import random

random.seed(0)
import numpy as np  # for making and using ndarray.
import tensorflow as tf  # to use tensorflow module, which is useful framework to handle large operation flow.

# from tensorflow.python.client import device_lib
# device_lib.list_local_devices()
# set random seed manually
np.random.seed(6391)
# rn.seed(7498)
# tf.set_random_seed(5027)

import collections

# import keras  # to use Keras module, which is useful framework to write simple model structure of artificial nural network.
# import tensorflow.keras.backend.tensorflow_backend as KTF
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.models import load_model
# from tensorflow.keras.layers.advanced_activations import ELU
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Layer, ELU

import sys
import h5py
import csv
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score, recall_score, accuracy_score, precision_score, f1_score

from matplotlib import pyplot as plt
from scipy.fftpack import fft, fftfreq

import math
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, concatenate, Attention
from tensorflow.keras.layers import Conv1D, MaxPooling1D, InputLayer, Input, MaxPool1D, AveragePooling1D
from tensorflow.keras.layers import GlobalAveragePooling1D, GlobalMaxPooling1D, BatchNormalization, LayerNormalization
from tensorflow.keras.layers import Lambda, Reshape

from tensorflow.keras.optimizers import Adam

# definition of custum objects

import numpy as np
from matplotlib import pyplot as plt
from scipy import signal

samplerate = 200  # 300(Ph1.5)


class LayerNormalization(Layer):
    def __init__(self, **kwargs):
        super(LayerNormalization, self).__init__(**kwargs)
        self.epsilon = 1e-6

    def build(self, input_shape):
        self.built = False

    def call(self, x):
        mean = K.mean(x, axis=-1, keepdims=True)
        std = K.std(x, axis=-1, keepdims=True)
        norm = (x - mean) * (1 / (std + self.epsilon))
        return norm

    def compute_output_shape(self, input_shape):
        return input_shape


def cat_cross(y_true, y_pred):
    return -tf.reduce_sum(y_true * tf.log(tf.clip_by_value(y_pred, 1e-10, 1.0)))


def SoftMax_(Layer):
    def __init__(self, **kwargs):
        super(SoftMax_, self).__init__(**kwargs)

    def build(self, input_shape):
        self.build = True  # self.built = True

    def call(self, x):
        return K.softmax(x)

    def compute_output_shape(self, input_shape):
        return input_shape


# バターワースフィルタ（バンドパス）
def bandpass(x, samplerate, fp, fs, gpass, gstop):
    fn = samplerate / 2  # ナイキスト周波数
    wp = fp / fn  # ナイキスト周波数で通過域端周波数を正規化
    ws = fs / fn  # ナイキスト周波数で阻止域端周波数を正規化
    N, Wn = signal.buttord(wp, ws, gpass, gstop)  # オーダーとバターワースの正規化周波数を計算
    b, a = signal.butter(N, Wn, "band")  # フィルタ伝達関数の分子と分母を計算
    y = signal.filtfilt(b, a, x)  # 信号に対してフィルタをかける
    return y


def bandstop(x, samplerate, fp, fs, gpass, gstop):
    fn = samplerate / 2  # ナイキスト周波数
    wp = fp / fn  # ナイキスト周波数で通過域端周波数を正規化
    ws = fs / fn  # ナイキスト周波数で阻止域端周波数を正規化
    N, Wn = signal.buttord(wp, ws, gpass, gstop)  # オーダーとバターワースの正規化周波数を計算
    b, a = signal.butter(N, Wn, "bandstop")  # フィルタ伝達関数の分子と分母を計算
    y = signal.filtfilt(b, a, x)  # 信号に対してフィルタをかける
    return y


# fp = np.array([11, 16])     #通過域端周波数[Hz]※ベクトル spin
# fs = np.array([7, 20])      #阻止域端周波数[Hz]※ベクトル
fp = np.array([0.3, 35])  # k-d
fs = np.array([0.15, 70])
gpass = -3  # 3                       #通過域端最大損失[dB]
gstop = -5.5  # 40                      #阻止域端最小損失[dB]

# model

class MeanMax(Layer):
    def __init__(self):
        super(MeanMax, self).__init__()

    def call(self, inputs):
        # 使用TensorFlow的操作替代NumPy操作
        mean = tf.reduce_mean(inputs, axis=1)
        max_val = tf.reduce_max(inputs, axis=1)
        concatenated = tf.concat([mean, max_val], axis=1)
        return concatenated


def get_position(seq_len, d_model):
    position_encoding = np.array([
        [pos / np.power(10000, 2 * (i // 2) / d_model) for i in range(d_model)]
        for pos in range(seq_len)
    ])
    position_encoding[:, 0::2] = np.sin(position_encoding[:, 0::2])  # 2i
    position_encoding[:, 1::2] = np.cos(position_encoding[:, 1::2])  # 2i+1
    return position_encoding

bai = 1
bai2 = 8
fb = 1
sub = 1


n_epo = 1


def StageModel_3ch(at1, at2, at3):
    rec = 2
    # MAIN PART
    eeg_input_main = Input(shape=(int(math.floor(6000*n_epo)), 3), dtype='float32', name='eeg')
    eeg = Conv1D(32 * fb, 50 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg = ELU()(eeg)
    eeg = Conv1D(32 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs2')(eeg)
    eeg = ELU()(eeg)  # exponential linear unit as activation function
    eeg = Conv1D(16 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs3')(eeg)
    eeg = ELU()(eeg)
    eeg = MaxPool1D(pool_size=10)(eeg)  # Max pooling layer
    eeg = LayerNormalization()(eeg)
    FL = tf.reshape(eeg, [-1, 30*n_epo, 20, 16])
    FL = tf.reshape(FL, [-1, 30*n_epo, 320])
    for _ in range(rec):
        FL = at1(FL)
    FL = concatenate([tf.reduce_max(FL, axis=1), tf.reduce_mean(FL, axis=1)], axis=1)

    eeg2 = Conv1D(32 * fb, 50 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg2 = ELU()(eeg2)
    eeg2 = Conv1D(32 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl2')(eeg2)
    eeg2 = ELU()(eeg2)  # exponential linear unit as activation function
    eeg2 = Conv1D(16 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl3')(eeg2)
    eeg2 = ELU()(eeg2)
    eeg2 = MaxPool1D(pool_size=10)(eeg2)  # Max pooling layer
    eeg2 = LayerNormalization()(eeg2)
    FS = tf.reshape(eeg2, [-1, 30*n_epo, 20, 16])
    FS = tf.reshape(FS, [-1, 30*n_epo, 320])
    for _ in range(rec):
        FS = at2(FS)
    FS = concatenate([tf.reduce_max(FS, axis=1), tf.reduce_mean(FS, axis=1)], axis=1)

    features = concatenate([eeg, eeg2])  # ([eeg,eog,emg,cam])
    features = Conv1D(5, 10, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fcam')(features)
    features = tf.reshape(features, [-1, 30*n_epo, 20, 5])
    CAMtes = tf.reshape(features, [-1, 30*n_epo, 100])
    for _ in range(rec):
        CAMtes = at3(CAMtes)
    CAMtes = concatenate([tf.reduce_max(CAMtes, axis=1), tf.reduce_mean(CAMtes, axis=1)], axis=1)

    context_all = concatenate([FS, FL, CAMtes], axis=1)
    main_output = Dense(5, activation='softmax')(context_all)

    return Model(inputs=[eeg_input_main], outputs=[main_output])


def multihead_attention(dim_f):
    dim = 20 * dim_f
    e_input = Input(shape=(n_epo * 30, dim), dtype='float32', name='eeg')
    e_posi = get_position(n_epo *30, dim)
    e_input += e_posi

    q1 = Dense(dim)(e_input)
    v1 = Dense(dim)(e_input)
    k1 = Dense(dim)(e_input)
    context1 = Attention()([q1, v1, k1])

    q2 = Dense(dim)(e_input)
    v2 = Dense(dim)(e_input)
    k2 = Dense(dim)(e_input)
    context2 = Attention()([q2, v2, k2])

    q3 = Dense(dim)(e_input)
    v3 = Dense(dim)(e_input)
    k3 = Dense(dim)(e_input)
    context3 = Attention()([q3, v3, k3])

    q4 = Dense(dim)(e_input)
    v4 = Dense(dim)(e_input)
    k4 = Dense(dim)(e_input)
    context4 = Attention()([q4, v4, k4])

    q5 = Dense(dim)(e_input)
    v5 = Dense(dim)(e_input)
    k5 = Dense(dim)(e_input)
    context5 = Attention()([q5, v5, k5])

    context_all = concatenate([context1, context2, context3, context4, context5], axis=-1)
    context_all = Dense(dim)(context_all)
    return Model(inputs=[e_input], outputs=[context_all])


dim = 1480


def Stages_mean_max_norm():
    # MAIN PART (int(math.floor(1)),5)
    preds_input_main = Input(shape=(int(math.floor(11)), dim), dtype='float32', name='pred')
    normed_in = BatchNormalization()(preds_input_main)
    # x_main=Flatten()(preds_input_main)
    x_main = Flatten()(normed_in)
    x_main = Dense(5)(x_main)
    main_output = Activation('softmax', name='stages')(x_main)
    return Model(inputs=[preds_input_main], outputs=[main_output])


# test

f2_edf = glob.glob("./data2/*edf")
f_old = []
for f in f2_edf:
    f_old.append((f, f.replace('edf', 'rml')))

data_test = 'new'

n_data = 800

f = open('11epo_set_'+str(n_data)+'.pickle', mode='rb')
set_all = pickle.load(f)
f.close()

fold = []
for i in range(5):
    fold.extend(set_all[i])

weakNames = ['0base']

for set_n in [1]:
    if data_test == 'old':
        ftest = f_old
    else:
        ftest = set_all[set_n]

    at1 = multihead_attention(16)
    at2 = multihead_attention(16)
    at3 = multihead_attention(5)
    model = StageModel_3ch(at1, at2, at3)

    model.load_weights('./stage_weights_fine/' + str(set_n) + '_attention_0base.h5')

    model2 = Stages_mean_max_norm()
    model2.load_weights(
        './stage_weights_fine/' + str(set_n) + '_attention_feature_0base.h5')

    loaded = np.load('./norm/' + str(set_n) + 'norm_0base.npz')
    mean_e = loaded["mean_E"]
    std_e = loaded["std_E"]

    ss1 = None
    ss2 = None
    acc_all = []
    for fpath in ftest:
        tree = ET.parse(fpath[1])
        root = tree.getroot()
        t_dur = root.findall('.//{http://www.respironics.com/PatientStudy.xsd}Duration')
        Duration = int(t_dur[0].text)
        N_epo = Duration // 30

        # Stage=root.findall('.//{http://www.respironics.com/PatientStudy.xsd}Stage')
        Stage = root.findall(
            './/{http://www.respironics.com/PatientStudy.xsd}UserStaging//{http://www.respironics.com/PatientStudy.xsd}Stage')
        Stage_all = []
        s_before = None
        start1 = None
        start2 = None
        if len(Stage) > 0:
            for s in Stage:
                start2 = int(s.get('Start'))
                s = s.get('Type')
                if s == 'Wake':
                    s = 0
                elif s == 'NonREM1':
                    s = 2
                elif s == 'NonREM2':
                    s = 3
                elif s == 'NonREM3':
                    s = 4
                elif s == 'REM':
                    s = 1
                else:
                    s = -1
                if start1 is None:
                    pass
                else:
                    dur = (start2 - start1) // 30
                    Stage_all.extend([s_before] * dur)
                start1 = start2
                s_before = s
            Stage_all.extend([s] * ((Duration - start2) // 30))
            Stage_all = np.array(Stage_all).astype(int)[:N_epo]

            edf = pyedflib.EdfReader(fpath[0])
            [ch0, ch1, ch2, ch3] = [0, 1, 2, 3]


            Fp1 = edf.readSignal(ch0)
            Fp1 = Fp1[:N_epo * 30 * 200]
            Fp2 = edf.readSignal(ch1)
            Fp2 = Fp2[:N_epo * 30 * 200]
            A1 = edf.readSignal(ch2)
            A1 = A1[:N_epo * 30 * 200]
            A2 = edf.readSignal(ch3)
            A2 = A2[:N_epo * 30 * 200]
            Ma = (A1 + A2) / 2
            Fp1Ma = Fp1 - Ma
            Fp2Ma = Fp2 - Ma
            Fp1M2 = Fp1 - A2
            Fp2M2 = Fp2 - A2
            Fp1M1 = Fp1 - A1
            Fp2M1 = Fp2 - A1
            Fp1Fp2 = Fp1 - Fp2
            M1M2 = A1 - A2

            edf._close()
            del edf

            [eeg1, eeg2, eeg3] = [Fp1Ma, Fp2Ma, Fp1Fp2]  # 0base

            fp = np.array([0.3, 35])  # k-d
            fs = np.array([0.15, 70])
            gpass = -3  # 3                       #通過域端最大損失[dB]
            gstop = -5.5  # 40                      #阻止域端最小損失[dB]
            fp2 = np.array([49.9, 50.1])  # k-d
            fs2 = np.array([45, 55])
            gpass2 = 3  # 3                       #通過域端最大損失[dB]
            gstop2 = 40  # 40                      #阻止域端最小損失[dB]

            eeg1f = -bandpass(eeg1, samplerate, fp, fs, gpass, gstop)
            eeg1f = bandstop(eeg1f, samplerate, fp2, fs2, gpass2, gstop2)
            eeg1f = eeg1f.reshape(N_epo, -1, 1)

            eeg2f = -bandpass(eeg2, samplerate, fp, fs, gpass, gstop)
            eeg2f = bandstop(eeg2f, samplerate, fp2, fs2, gpass2, gstop2)
            eeg2f = eeg2f.reshape(N_epo, -1, 1)

            eeg3f = -bandpass(eeg3, samplerate, fp, fs, gpass, gstop)
            eeg3f = bandstop(eeg3f, samplerate, fp2, fs2, gpass2, gstop2)
            eeg3f = eeg3f.reshape(N_epo, -1, 1)

            EEG = np.concatenate([eeg1f, eeg2f, eeg3f], axis=2)

            EEG = EEG[Stage_all > -1]
            EEG = (EEG - mean_e) / std_e
            SS = Stage_all[Stage_all > -1]

            # make feature

            cam_model = Model(inputs=model.input,
                              outputs=model.layers[-2].output)
            Feature = cam_model.predict(EEG)
            del cam_model
            print('feature:', np.shape(Feature))

            # make slice of 11 epoch

            slice_all = []
            Feature = list(Feature)
            i = 5
            while i < len(Feature):
                slice_each = Feature[i - 5:i + 6]
                if len(slice_each) < 11:
                    break
                slice_all.append(slice_each)
                i += 1
            Feature = np.array(slice_all)
            del slice_all
            SS = SS[5:-5]

            SSconf = model2.predict([Feature])
            SSpre = np.argmax(SSconf, axis=1)
            acc = sum(SSpre == SS) / len(SS)
            print('acc', acc)

        if ss1 is None:
            ss1 = SSpre
            ss2 = SS
        else:
            ss1 = np.concatenate([ss1, SSpre], axis=0)
            ss2 = np.concatenate([ss2, SS], axis=0)
    acc_fin = sum(ss1 == ss2) / len(ss1)
    #acc_all.append(acc_fin)
    print('final acc:', acc_fin)
    kappa = cohen_kappa_score(ss1, ss2)
    print('kappa:', kappa)
    cm = confusion_matrix(ss2, ss1)
    print(cm)
    #acc_all = pd.DataFrame(acc_all)
    #acc_all.to_csv('acc_all_'+model_test+'_'+data_test + '_' + str(set_n)+'.csv')

    from matplotlib.colors import ListedColormap
    import seaborn as sns
    from sklearn.metrics import f1_score

    fig, axes = plt.subplots(1, 1, figsize=(8, 8), sharey=True)
    #axes = axes.ravel()

    # 绘制混淆矩阵数量图
    sns.heatmap(cm, square=True, cmap=ListedColormap(['seashell']), cbar=False, annot=True, fmt='d', linewidths=0.5,
                ax=axes, annot_kws={"fontsize": 25})
    axes.set_xticklabels(['Wake', 'REM', 'N1', 'N2', 'N3', ], fontsize=18)
    axes.set_yticklabels(['Wake', 'REM', 'N1', 'N2', 'N3', ], fontsize=18)
    axes.set_xlabel("Predicted", fontsize=25)
    axes.set_ylabel("Ground Truth", fontsize=25)
    axes.set_title("Count", fontsize=25)

    plt.savefig('混同行列'+str(set_n)+'.eps', format='eps')