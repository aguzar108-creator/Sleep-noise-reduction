import mne
import numpy as np
import glob
import xml.etree.ElementTree as ET
import pyedflib

# EDFファイルの読み込み
edf_file = '/home/snagi/insomno/data2/i2715_ir25243_IM290102_20220528001625.edf'
raw_data = mne.io.read_raw_edf(edf_file, preload=True)

fold = [['insomno/device_data2/i1019_ir16766/i1019_ir16766_IK100119_20000101000000.edf','insomno/device_data2/i1019_ir16766/mt99/00001376-Edf-192.168.1.176.rml'],['insomno/device_data2/i1019_ir16767/i1019_ir16767_IK100119_20000101000000.edf','insomno/device_data2/i1019_ir16767/mt99/00000102-Edf-169.254.159.13.rml']]


for fpath in fold: 
    #if fpath in ftest:
     #   continue
    print('a' + fpath[1])
    tree = ET.parse(fpath[1])
    root = tree.getroot()
    t_dur = root.findall('.//{http://www.respironics.com/PatientStudy.xsd}Duration')
    Duration = int(t_dur[0].text)
    N_epo = Duration // 30 #長さを計算している　エポック数はデータによって違う　判定したエポック数を取り出している
    print(N_epo)
    edf = pyedflib.EdfReader(fpath[0])
    print('b' + fpath[1])
            
    [ch0, ch1, ch2, ch3] = [0, 1, 2, 3]
    Fp1 = edf.readSignal(ch0)
    print(len(Fp1))
    print(len)
    Fp1 = Fp1[:N_epo * 30 * 200] #判定結果に対応するシグナルを切り出している　#1エポック30秒　サンプルレート200
    Fp2 = edf.readSignal(ch1)
    Fp2 = Fp2[:N_epo * 30 * 200]
    A1 = edf.readSignal(ch2)
    A1 = A1[:N_epo * 30 * 200]
    A2 = edf.readSignal(ch3)
    A2 = A2[:N_epo * 30 * 200]

    raw_data = [Fp1,Fp2,A1,A2]

    Nu2 = edf.readSignal(5) #NUが接触抵抗値
    #print(len(Nu2))
    Nu3 = edf.readSignal(6)
    #print(len(Nu3))
    Nu5 = edf.readSignal(8)
    #print(len(Nu5))
    Nu6 = edf.readSignal(9)
    #print(len(Nu6))

    Nu2 = Nu2[29::30].reshape(-1, 1) #型変換してる
    Nu3 = Nu3[29::30].reshape(-1, 1)
    Nu5 = Nu5[29::30].reshape(-1, 1)
    Nu6 = Nu6[29::30].reshape(-1, 1)

    print(len(Nu2))

    # データをNumpy配列に変換
    Fp1data = Fp1.get_data()  # (n_channels, n_samples)
    Fp2data = Fp2.get_data()  # (n_channels, n_samples)
    A1data = A1.get_data()  # (n_channels, n_samples)
    A2data = A2.get_data()  # (n_channels, n_samples)


    # 時間軸取得
    Fp1times = Fp1data.times
    Fp2times = Fp2data.times
    A1times = A1data.times
    A2times = A2data.times

    # サンプリング周波数
    sfreq = data.info['sfreq']

    # バンドパスフィルタの適用（例: 1 Hz - 40 Hz）
    raw_data.filter(1, 40)

    # 正規化
    Fp1d = (Fp1d - np.mean(Fp1d, axis=1, keepdims=True)) / np.std(Fp1d, axis=1, keepdims=True)
    Fp21d = (Fp1d - np.mean(Fp2d, axis=1, keepdims=True)) / np.std(Fp2d, axis=1, keepdims=True)
    Fp1d = (Fp1d - np.mean(Fp1d, axis=1, keepdims=True)) / np.std(Fp1d, axis=1, keepdims=True)
    Fp1d = (Fp1d - np.mean(Fp1d, axis=1, keepdims=True)) / np.std(Fp1d, axis=1, keepdims=True)

    #1000サンプルごとのスライディングウィンドウを作成
    window_size = 1000
    step_size = 500

    # スライディングウィンドウによる分割
    segments = []
    for start in range(0, data.shape[1] - window_size, step_size):
        end = start + window_size
        segments.append(data[:, start:end])

    segments = np.array(segments)  # (num_segments, n_channels, window_size)

    # CNN用にデータを4次元に変換 (num_segments, window_size, n_channels, 1)
    X = np.expand_dims(segments, axis=-1)

    from tensorflow.keras import layers, models

    # CNN回帰モデルの構築
    model = models.Sequential()

    # 1つ目の畳み込み層
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(X.shape[1], X.shape[2], X.shape[3])))
    model.add(layers.MaxPooling2D((2, 2)))

    # 2つ目の畳み込み層
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # 3つ目の畳み込み層
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # 全結合層
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(1))  # 回帰タスクなので活性化関数は指定しない（線形出力）

    # モデルのコンパイル
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

    # モデルの概要を表示
    model.summary()

    # 仮のターゲットデータ（実際のタスクに応じて調整してください）
    y = [Nu2,Nu3,Nu5,Nu6]

    # モデルの訓練
    model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2)