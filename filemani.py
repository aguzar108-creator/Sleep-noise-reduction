import os

def get_file_paths(directory, extensions=None):
    file_paths = []
    if extensions is not None:
        extensions = tuple(extensions)  # tupleに変換して後のstartswithに対応
    for root, _, files in os.walk(directory):
        for file in files:
            if extensions is None or file.endswith(extensions):
                file_path = os.path.join(root, file)
                file_paths.append(file_path)
    return file_paths

# 使用例
directory = "/home/snagi/insomno/device_data"
extensions = ['.edf', '.rml']  # 拡張子をリストで指定
file_paths = get_file_paths(directory, extensions)

s = 'SOREMfilter'

a=[]
truefile=[]
truefile2=[]

number =000000000
rflag=0

for path in file_paths:
    if not path[33:37]==number:
        number = path[33:37]
        a.append(path)
        rflag = 0
    else:
        if path.endswith(".rml") and rflag==0:
            a.append(path)
            truefile.append(a)
            a = []
            rflag=1



data1 = truefile
data1 = data1[0:40]

directory = "/home/snagi/insomno/device_data2"
extensions = ['.edf', '.rml']  # 拡張子をリストで指定
file_paths = get_file_paths(directory, extensions)

for path in file_paths:
    if not path[33:37]==number:
        number = path[33:37]
        a.append(path)
        rflag = 0
    else:
        if path.endswith(".rml") and rflag==0:
            a.append(path)
            truefile2.append(a)
            a = []
            rflag=1


data2 = truefile[41:80]

#file_paths = [i for i in file_paths if i in s]


#for path in file_paths:
    #print(path)