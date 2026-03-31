import glob
import random
import pickle

dir=glob.glob("./device_data3/*")

data = []
for d in dir:
    eeg = glob.glob(d + '/*edf')
    rml = glob.glob(d + '/mt*/*rml')
    if len(eeg) == 1 and len(rml) == 1:
        data.append((eeg[0],rml[0]))
    else:
        print(eeg)


random.shuffle(data)
print(len(data))

n_data = len(data)
cut1 = round(n_data/5)
cut2 = round(n_data*2/5)
cut3 = round(n_data*3/5)
cut4 = round(n_data*4/5)

print('cut', cut1, cut2, cut3, cut4)

f = open('11epo_set_800.pickle', mode='rb')
set800 = pickle.load(f)
f.close()

set0 = data[:cut1] + set800[0]
set1 = data[cut1:cut2] + set800[1]
set2 = data[cut2:cut3] + set800[2]
set3 = data[cut3:cut4] + set800[3]
set4 = data[cut4:] + set800[4]
set_all = [set0, set1, set2, set3, set4]
print([len(set0), len(set1), len(set2), len(set3), len(set4)])

f = open('11epo_set_1700.pickle', mode='wb')
pickle.dump(set_all, f)
f.close()