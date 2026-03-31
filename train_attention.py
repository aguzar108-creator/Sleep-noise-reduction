import tracemalloc

tracemalloc.start()
print('-- start --')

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
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Layer, ELU

from sklearn.metrics import confusion_matrix, cohen_kappa_score, recall_score, accuracy_score, precision_score, f1_score

import math
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, concatenate
from tensorflow.keras.layers import Conv1D, MaxPooling1D, InputLayer, Input, MaxPool1D, AveragePooling1D, Attention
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

    print('features', np.shape(FS), np.shape(FL), np.shape(CAMtes))
    context_all = concatenate([FS, FL, CAMtes], axis=1)
    print('context_all', np.shape(context_all))
    main_output = Dense(5, activation='softmax')(context_all)

    return Model(inputs=[eeg_input_main], outputs=[main_output])


def multihead_attention(dim_f):
    dim = 20 * dim_f
    e_input = Input(shape=(n_epo * 30, dim), dtype='float32', name='eeg')
    print('attention input:', np.shape(e_input))
    #e_posi = get_position(n_epo *30, dim)
    #e_input += e_posi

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
    print('attention_output:', np.shape(context_all))
    return Model(inputs=[e_input], outputs=[context_all])


# data loader


def data_loader(eeg, stages):  # generator batch
    i = 0
    while 1:
        eeg_each = []
        ss_each = []
        while 1:
            if i == len(stages):
                break
            if stages[i] == -1:
                pass
            else:
                ss_each.append(stages[i])
                eeg_each.append(eeg[i])
                #eeg_each.append(tf.reshape(eeg[i - 5:i + 6], [-1, 3]))
            i += 1
            if len(ss_each) == 32:
                break

        eeg_each = np.array(eeg_each)
        ss_each = np.array(ss_each)
        if i == len(stages):
            i = 0
        else:
            yield eeg_each, ss_each


# train feature

fine_tune = True

n_data = 800

f = open('11epo_set_' + str(n_data) + '.pickle', mode='rb')
set_all = pickle.load(f)
f.close()

fold = []
for i in range(5):
    fold.extend(set_all[i])

weakNames = ['0base', '1base', '2xfp1', '3xfp2', '4xm1', '5xm2', '6xfp1m1', '7xfp1m2', '8xfp2m1', '9xfp2m2']

for model_num in [0]:
    weakname = weakNames[model_num]
    print('model:', weakname)

    if model_num in [0, 1, 4, 5]:
        num_ch = 3
    elif model_num in [2, 3]:
        num_ch = 2
    else:
        num_ch = 1

    for set_n in [0,1,2,3,4]:
        at1 = multihead_attention(16)
        at2 = multihead_attention(16)
        at3 = multihead_attention(5)
        model2 = StageModel_3ch(at1, at2, at3)

        if set_n == 4:
            fval = set_all[0]
        else:
            fval = set_all[set_n + 1]
        ftest = set_all[set_n]
        flagV = 0
        flag = 0
        fnum = 69
        nvnum = 0
        ntnum = 0
        dnum = 0
        for fpath in fold:
        #for fpath in set_all[2][:2] + set_all[1][:2]:
            if fpath in ftest:
                continue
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

                # Nu2 = edf.readSignal(9)
                # Nu3 = edf.readSignal(10)
                # Nu5 = edf.readSignal(12)
                # Nu6 = edf.readSignal(13)
                # Nu2 = Nu2[29::30].reshape(-1, 1)
                # Nu3 = Nu3[29::30].reshape(-1, 1)
                # Nu5 = Nu5[29::30].reshape(-1, 1)
                # Nu6 = Nu6[29::30].reshape(-1, 1)

                edf._close()
                del edf

                # Eall = np.concatenate([Nu2, Nu3, Nu5, Nu6], axis=1)
                # Eall = Eall.astype(np.float32)
                # argNp = np.sum(Eall[(Stage_all > -1), :] == 100, axis=0)
                # maxN = np.max(argNp)
                # ratio = (maxN / np.sum((Stage_all > -1)))

                if model_num == 0:
                    [eeg1, eeg2, eeg3] = [Fp1Ma, Fp2Ma, Fp1Fp2]  # 0base
                elif model_num == 1:
                    [eeg1, eeg2, eeg3] = [Fp1Ma, Fp2Ma, M1M2]  # 1base
                elif model_num == 2:
                    [eeg1, eeg2] = [Fp2Ma, M1M2]  # 2xFp1
                elif model_num == 3:
                    [eeg1, eeg2] = [Fp1Ma, M1M2]  # 3xFp2
                elif model_num == 4:
                    [eeg1, eeg2, eeg3] = [Fp1M2, Fp2M2, Fp1Fp2]  # 4xM1
                elif model_num == 5:
                    [eeg1, eeg2, eeg3] = [Fp1M1, Fp2M1, Fp1Fp2]  # 5xM2
                elif model_num == 6:
                    eeg1 = Fp2M2  # 6xFp1M1
                elif model_num == 7:
                    eeg1 = Fp2M1  # 7xFp1M2
                elif model_num == 8:
                    eeg1 = Fp1M2  # 8xFp2M1
                elif model_num == 9:
                    eeg1 = Fp1M1  # 9xFp2M2

                fp = np.array([0.3, 35])  # k-d
                fs = np.array([0.15, 70])
                gpass = -3  # 3                       #通過域端最大損失[dB]
                gstop = -5.5  # 40                      #阻止域端最小損失[dB]
                fp2 = np.array([49.9, 50.1])  # k-d
                fs2 = np.array([45, 55])
                gpass2 = 3  # 3                       #通過域端最大損失[dB]
                gstop2 = 40  # 40                      #阻止域端最小損失[dB]
                eeg1f = -bandpass(eeg1, samplerate, fp, fs, gpass, gstop)
                eeg1f = bandstop(eeg1f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)
                if num_ch in [2, 3]:
                    eeg2f = -bandpass(eeg2, samplerate, fp, fs, gpass, gstop)
                    eeg2f = bandstop(eeg2f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)
                if num_ch == 3:
                    eeg3f = -bandpass(eeg3, samplerate, fp, fs, gpass, gstop)
                    eeg3f = bandstop(eeg3f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)

                if num_ch == 3:
                    eeg_concf = np.concatenate([eeg1f, eeg2f, eeg3f], axis=2)
                    del eeg1f, eeg2f, eeg3f
                elif num_ch == 2:
                    eeg_concf = np.concatenate([eeg1f, eeg2f], axis=2)
                    del eeg1f, eeg2f
                else:
                    eeg_concf = eeg1f
                    del eeg1f

                eegN = eeg_concf.astype(np.float32)
                StageN = Stage_all

                eegN = eegN[StageN > -1]
                StageN = StageN[StageN > -1]
                StageN = StageN[5:-5]
                pad = np.array([-1,-1,-1,-1,-1]).astype(int)
                StageN = np.concatenate([pad, StageN, pad], axis=0)

                if eegN.shape[0] > 60:
                    if fpath in fval:  # val data making
                        print('val:', fpath)
                        if flagV == 0:
                            EEGval = eegN
                            SSval = StageN
                            flagV = 1
                        else:
                            EEGval = np.concatenate([EEGval, eegN], axis=0)
                            SSval = np.concatenate([SSval, StageN])
                        nvnum += 1
                    else:
                        print('train:', fpath)
                        if flag == 0:  # training data making
                            EEGtra = eegN
                            SStra = StageN
                            flag = 1
                        else:
                            EEGtra = np.concatenate([EEGtra, eegN], axis=0)
                            SStra = np.concatenate([SStra, StageN])
                        ntnum += 1
                else:
                    print('small number of epoch', eegN.shape[0])

        loaded = np.load('./norm/' + str(set_n) + 'norm_' + weakname + '.npz')
        mean_e = loaded["mean_E"]
        std_e = loaded["std_E"]
        EEGtra = (EEGtra - mean_e) / std_e
        EEGval = (EEGval - mean_e) / std_e



        print('train:', EEGtra.shape, SStra.shape)
        print('val:', EEGval.shape, SSval.shape)

        step1 = np.shape(SStra[SStra > -1])[0] // 32
        step2 = np.shape(SSval[SSval > -1])[0] // 32
        datatra = data_loader(EEGtra, SStra)
        dataval = data_loader(EEGval, SSval)
        print('step:', step1, step2)

        # fine-tuning
        model2.load_weights('./stage_weights_fine/4_attention_11epo.h5')
        lr = 0.00001
        #lr = 0.00005
        model2.compile(optimizer=Adam(learning_rate=lr, beta_1=0.9, beta_2=0.999, epsilon=1e-8),
                       loss='SparseCategoricalCrossentropy',
                       metrics=['SparseCategoricalAccuracy'])
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            './stage_weights_fine/' + str(set_n) + '_attention_{epoch:03d}_{val_loss:04f}.h5',
            monitor='val_loss',
            verbose=0,
            save_best_only=False,
            save_weights_only=True,
            mode='auto',
            save_freq='epoch')

        batch_size = 32
        hist = model2.fit(datatra, steps_per_epoch=step1,
                          epochs=50, verbose=1, validation_data=dataval, validation_steps=step2,
                          callbacks=[checkpoint])

        model2.save('./stage_weights_fine/last.h5')
        print('model is saved')
