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

n_data = 800

f = open('11epo_set_' + str(n_data) + '.pickle', mode='rb')
set_all = pickle.load(f)
f.close()

fold = []
for i in range(5):
    fold.extend(set_all[i])

for set_n in [0]:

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
    count = 1
    for fpath in fold[10:20]:
    #for fpath in set_all[2][:2] + set_all[1][:2]:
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
            [eeg1, eeg2, eeg3] = [Fp1Ma, Fp2Ma, Fp1Fp2]  # 0base

            fp = np.array([0.3, 35])  # k-d
            fs = np.array([0.15, 70])
            gpass = -3  # 3                       #通過域端最大損失[dB]
            gstop = -5.5  # 40                      #阻止域端最小損失[dB]
            fp2 = np.array([49.9, 50.1])  # k-d
            fs2 = np.array([45, 55])
            gpass2 = 3  # 3                       #通過域端最大損失[dB]
            gstop2 = 40  # 40                      #阻止域端最小損失[dB]
            samplerate = 200
            eeg1f = -bandpass(eeg1, samplerate, fp, fs, gpass, gstop)
            eeg1f = bandstop(eeg1f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)
            eeg2f = -bandpass(eeg2, samplerate, fp, fs, gpass, gstop)
            eeg2f = bandstop(eeg2f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)
            eeg3f = -bandpass(eeg3, samplerate, fp, fs, gpass, gstop)
            eeg3f = bandstop(eeg3f, samplerate, fp2, fs2, gpass2, gstop2).reshape(N_epo, -1, 1)

            eeg_concf = np.concatenate([eeg1f, eeg2f, eeg3f], axis=2)

            eegN = eeg_concf.astype(np.float32)
            StageN = Stage_all

            eegN = eegN[StageN > -1]
            StageN = StageN[StageN > -1]
            #StageN = StageN[5:-5]
            #pad = np.array([-1,-1,-1,-1,-1]).astype(int)
            #StageN = np.concatenate([pad, StageN, pad], axis=0)


        loaded = np.load('./norm/' + str(set_n) + 'norm_0base.npz')
        mean_e = loaded["mean_E"]
        std_e = loaded["std_E"]
        eegN = (eegN - mean_e) / std_e

        print('train:', eegN.shape, StageN.shape)
        data_num = '000' + str(count)
        np.savez('data_for_att/data'+data_num[-3:], x=eegN, y=StageN)
        count += 1