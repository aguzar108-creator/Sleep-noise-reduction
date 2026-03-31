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

import xml.etree.ElementTree as ET
import pyedflib
import pickle

import random

random.seed(0)
import numpy as np  # for making and using ndarray.
import tensorflow as tf  # to use tensorflow module, which is useful framework to handle large operation flow.

# from tensorflow.python.client import device_lib
# device_lib.list_local_devices()
# set random seed manually
np.random.seed(6391)

from tensorflow.keras import backend as K
from tensorflow.keras import regularizers

import math
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, concatenate, Layer, ELU
from tensorflow.keras.layers import Conv1D, MaxPooling1D, InputLayer, Input, MaxPool1D, AveragePooling1D
from tensorflow.keras.layers import GlobalAveragePooling1D, GlobalMaxPooling1D, BatchNormalization, LayerNormalization

from tensorflow.keras.optimizers import Adam

# definition of custum objects

import numpy as np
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


# model

bai = 1
bai2 = 8
fb = 1
sub = 1


def StageModel_3ch():
    # MAIN PART
    eeg_input_main = Input(shape=(int(math.floor(6000)), 3), dtype='float32', name='eeg')
    eeg = Conv1D(32 * fb, 50 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg = ELU()(eeg)
    eeg = Conv1D(32 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs2')(eeg)
    eeg = ELU()(eeg)  # exponential linear unit as activation function
    eeg = Conv1D(16 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs3')(eeg)
    eeg = ELU()(eeg)
    eeg = MaxPool1D(pool_size=10)(eeg)  # Max pooling layer
    eeg = LayerNormalization()(eeg)

    eeg2 = Conv1D(32 * fb, 50 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg2 = ELU()(eeg2)
    eeg2 = Conv1D(32 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl2')(eeg2)
    eeg2 = ELU()(eeg2)  # exponential linear unit as activation function
    eeg2 = Conv1D(16 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl3')(eeg2)
    eeg2 = ELU()(eeg2)
    eeg2 = MaxPool1D(pool_size=10)(eeg2)  # Max pooling layer
    eeg2 = LayerNormalization()(eeg2)

    features = concatenate([eeg, eeg2])  # ([eeg,eog,emg,cam])
    features = Conv1D(5, 10, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fcam')(features)  # 50
    x_main = GlobalAveragePooling1D()(features)
    # x_main = GlobalMaxPooling1D()(features)
    main_output = Activation('softmax', name='stages')(x_main)

    return Model(inputs=[eeg_input_main], outputs=[main_output])


def StageModel_2ch():
    # MAIN PART
    eeg_input_main = Input(shape=(int(math.floor(6000)), 2), dtype='float32', name='eeg')
    eeg = Conv1D(32 * fb, 50 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg = ELU()(eeg)
    eeg = Conv1D(32 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs2')(eeg)
    eeg = ELU()(eeg)  # exponential linear unit as activation function
    eeg = Conv1D(16 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs3')(eeg)
    eeg = ELU()(eeg)
    eeg = MaxPool1D(pool_size=10)(eeg)  # Max pooling layer
    eeg = LayerNormalization()(eeg)

    eeg2 = Conv1D(32 * fb, 50 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg2 = ELU()(eeg2)
    eeg2 = Conv1D(32 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl2')(eeg2)
    eeg2 = ELU()(eeg2)  # exponential linear unit as activation function
    eeg2 = Conv1D(16 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl3')(eeg2)
    eeg2 = ELU()(eeg2)
    eeg2 = MaxPool1D(pool_size=10)(eeg2)  # Max pooling layer
    eeg2 = LayerNormalization()(eeg2)

    features = concatenate([eeg, eeg2])  # ([eeg,eog,emg,cam])
    features = Conv1D(5, 10, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fcam')(features)  # 50
    x_main = GlobalAveragePooling1D()(features)
    # x_main = GlobalMaxPooling1D()(features)
    main_output = Activation('softmax', name='stages')(x_main)

    return Model(inputs=[eeg_input_main], outputs=[main_output])


def StageModel_1ch():
    # MAIN PART
    eeg_input_main = Input(shape=(int(math.floor(6000)), 1), dtype='float32', name='eeg')
    eeg = Conv1D(32 * fb, 50 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg = ELU()(eeg)
    eeg = Conv1D(32 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs2')(eeg)
    eeg = ELU()(eeg)  # exponential linear unit as activation function
    eeg = Conv1D(16 * fb, 10 * bai, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fs3')(eeg)
    eeg = ELU()(eeg)
    eeg = MaxPool1D(pool_size=10)(eeg)  # Max pooling layer
    eeg = LayerNormalization()(eeg)

    eeg2 = Conv1D(32 * fb, 50 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl1')(
        eeg_input_main)  # convolutional layer 1 50  filter96
    eeg2 = ELU()(eeg2)
    eeg2 = Conv1D(32 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl2')(eeg2)
    eeg2 = ELU()(eeg2)  # exponential linear unit as activation function
    eeg2 = Conv1D(16 * fb, 10 * bai2, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fl3')(eeg2)
    eeg2 = ELU()(eeg2)
    eeg2 = MaxPool1D(pool_size=10)(eeg2)  # Max pooling layer
    eeg2 = LayerNormalization()(eeg2)

    features = concatenate([eeg, eeg2])  # ([eeg,eog,emg,cam])
    features = Conv1D(5, 10, kernel_regularizer=regularizers.l2(0.001), padding='same', name='fcam')(features)  # 50
    x_main = GlobalAveragePooling1D()(features)
    # x_main = GlobalMaxPooling1D()(features)
    main_output = Activation('softmax', name='stages')(x_main)

    return Model(inputs=[eeg_input_main], outputs=[main_output])


dim = int(16 * 2 * 2 + 5 * 2)


def Stages_mean_max_norm():
    # MAIN PART (int(math.floor(1)),5)
    preds_input_main = Input(shape=(int(math.floor(6)), dim), dtype='float32', name='pred')
    normed_in = BatchNormalization()(preds_input_main)
    # x_main=Flatten()(preds_input_main)
    x_main = Flatten()(normed_in)
    x_main = Dense(5)(x_main)
    main_output = Activation('softmax', name='stages')(x_main)
    return Model(inputs=[preds_input_main], outputs=[main_output])


def sepa_predict(model, eeg, SStra, n):
    l = len(SStra)
    l = l // n
    cam = model.predict([eeg[:l, :, :]])
    i = 1
    while i <= n - 2:
        print(i)
        cam_each = model.predict([eeg[l * i:l * (i + 1), :, :]])
        cam = np.concatenate([cam, cam_each], axis=0)
        i += 1
    cam_each = model.predict([eeg[l * (n - 1):, :, :]])
    cam = np.concatenate([cam, cam_each], axis=0)
    return cam


# train feature

n_data = 800

f = open('11epo_set_'+str(n_data)+'.pickle', mode='rb')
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

    if num_ch == 3:
        model = StageModel_3ch()
    elif num_ch == 2:
        model = StageModel_2ch()
    else:
        model = StageModel_1ch()

    for set_n in [0, 1, 2, 3, 4]:
        model.load_weights('./stage_weights_6epo/' + str(set_n) + '_6epo_' + weakname + '.h5')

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

                eeg1f = np.empty(0)
                eeg2f = np.empty(0)
                eeg3f = np.empty(0)
                filter_epo = 6
                j = 6000
                while 1:
                    if j > len(Fp1Ma):
                        break
                    if j > int(filter_epo * 6000):
                        start = int(j - filter_epo * 6000)
                    else:
                        start = 0
                    Fp1Ma_epo = -bandstop(bandpass(eeg1[start:j], samplerate, fp, fs, gpass, gstop), samplerate, fp2,
                                          fs2, gpass2, gstop2)[-6000:]
                    eeg1f = np.append(eeg1f, Fp1Ma_epo)
                    if num_ch in [2, 3]:
                        Fp2Ma_epo = -bandstop(bandpass(eeg2[start:j], samplerate, fp, fs, gpass, gstop), samplerate,
                                              fp2, fs2, gpass2, gstop2)[-6000:]
                        eeg2f = np.append(eeg2f, Fp2Ma_epo)
                    if num_ch == 3:
                        Fp1Fp2_epo = -bandstop(bandpass(eeg3[start:j], samplerate, fp, fs, gpass, gstop), samplerate,
                                               fp2, fs2, gpass2, gstop2)[-6000:]
                        eeg3f = np.append(eeg3f, Fp1Fp2_epo)

                    j += 6000

                eeg1f = eeg1f.reshape(N_epo, -1, 1)
                if num_ch in [2, 3]:
                    eeg2f = eeg2f.reshape(N_epo, -1, 1)
                if num_ch == 3:
                    eeg3f = eeg3f.reshape(N_epo, -1, 1)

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

        EEGtra = EEGtra[SStra > -1]
        EEGval = EEGval[SSval > -1]

        loaded = np.load('./norm_800/'+str(set_n)+'norm_' + weakname + '.npz')
        mean_e = loaded["mean_E"]
        std_e = loaded["std_E"]
        EEGtra = (EEGtra - mean_e) / std_e
        EEGval = (EEGval - mean_e) / std_e

        SStra = SStra[SStra > -1]
        SSval = SSval[SSval > -1]

        num_classes = 5

        # ss_pre = model.predict([EEGtra])
        # ss_pre = np.argmax(ss_pre, axis=1)
        # acc = sum(ss_pre == SStra) / len(SStra)
        # print('acc', acc)

        SStra = tf.keras.utils.to_categorical(SStra, num_classes)
        SSval = tf.keras.utils.to_categorical(SSval, num_classes)
        print('train:', EEGtra.shape, SStra.shape)
        print('val:', EEGval.shape, SSval.shape)

        # make feature

        cam_model = Model(inputs=model.input,
                          outputs=model.layers[-3].output)
        cam = sepa_predict(cam_model, EEGtra, SStra, 20)
        CAMtes = np.concatenate([np.mean(cam, axis=1), np.max(cam, axis=1)], axis=1)
        del cam_model, cam

        FeatureS_model = Model(inputs=model.input,
                               outputs=model.layers[-6].output)
        Feature = sepa_predict(FeatureS_model, EEGtra, SStra, 20)
        FeatureStes = np.concatenate([np.mean(Feature, axis=1), np.max(Feature, axis=1)], axis=1)
        del FeatureS_model, Feature

        FeatureL_model = Model(inputs=model.input,
                               outputs=model.layers[-5].output)
        Feature = sepa_predict(FeatureL_model, EEGtra, SStra, 20)
        FeatureLtes = np.concatenate([np.mean(Feature, axis=1), np.max(Feature, axis=1)], axis=1)
        del FeatureL_model, Feature

        Ftra = np.concatenate([FeatureStes, FeatureLtes, CAMtes], axis=1)
        del EEGtra, FeatureStes, FeatureLtes, CAMtes

        cam_model = Model(inputs=model.input,
                          outputs=model.layers[-3].output)
        cam = sepa_predict(cam_model, EEGval, SSval, 20)
        CAMtes = np.concatenate([np.mean(cam, axis=1), np.max(cam, axis=1)], axis=1)

        FeatureS_model = Model(inputs=model.input,
                               outputs=model.layers[-6].output)
        Feature = sepa_predict(FeatureS_model, EEGval, SSval, 20)
        FeatureStes = np.concatenate([np.mean(Feature, axis=1), np.max(Feature, axis=1)], axis=1)

        FeatureL_model = Model(inputs=model.input,
                               outputs=model.layers[-5].output)
        Feature = sepa_predict(FeatureL_model, EEGval, SSval, 20)
        FeatureLtes = np.concatenate([np.mean(Feature, axis=1), np.max(Feature, axis=1)], axis=1)

        Fval = np.concatenate([FeatureStes, FeatureLtes, CAMtes], axis=1)
        del EEGval, FeatureStes, FeatureLtes, CAMtes

        # make slice of 6 epoch

        slice_all = []
        Ftra = list(Ftra)
        i = 5
        while i < len(Ftra):
            slice_each = Ftra[i - 5:i + 1]
            if len(slice_each) < 6:
                break
            slice_all.append(slice_each)
            i += 1
        Ftra = np.array(slice_all)
        del slice_all

        slice_all = []
        Fval = list(Fval)
        i = 5
        while i < len(Fval):
            slice_each = Fval[i - 5:i + 1]
            if len(slice_each) < 6:
                break
            slice_all.append(slice_each)
            i += 1
        Fval = np.array(slice_all)
        del slice_all

        SStra = SStra[5:]
        SSval = SSval[5:]

        print(np.shape(Ftra), np.shape(SStra))
        print(np.shape(Fval), np.shape(SSval))

        model2 = Stages_mean_max_norm()
        # fine-tuning
        lr = 0.00001
        model2.compile(optimizer=Adam(learning_rate=lr, beta_1=0.9, beta_2=0.999, epsilon=1e-8),
                       loss='categorical_crossentropy',
                       metrics=['accuracy'])
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            './stage_weights_6epo/' + str(set_n) + '_6epo_feature_' + weakname + '.h5',
            monitor='val_loss',
            verbose=0,
            save_best_only=True,
            save_weights_only=True,
            mode='auto',
            save_freq='epoch')

        batch_size = 32
        hist = model2.fit(x=Ftra, y=SStra, batch_size=batch_size,
                          epochs=50, verbose=1, shuffle=True, validation_data=([Fval, SSval]), callbacks=[checkpoint])

        model.save('./stage_weights_6epo/last.h5')
        print('model is saved')