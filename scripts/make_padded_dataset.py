'''
to add:

patient number value line
standard scaling only for the values we want
add the times into the same array so they can be indexed? Or just make a time array.. lets think

save the dataset and try it with a training loop.. also would be much better for liquid time constant model


'''
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from helperfunctions import remove_value, get_patient, cleavebaseline, turntodata
from sklearn.model_selection import train_test_split
import torch
from sklearn.preprocessing import StandardScaler
verbose = True
device = torch.device('cuda:' + str(0))
print("starting")

datapath = "../data/"
dataset = pd.read_csv(datapath + "IGPS_formatted_dataOCT.csv")

x_train, x_test = train_test_split(dataset['patient'].unique(),test_size=0.3,random_state=42)
x_train,x_test = remove_value(x_train,x_test)

# x_train = x_train[0:1]
# print('patient values',dataset.loc[(dataset['patient'] == x_train[0])])
# print('patient values',dataset.loc[(dataset['patient'] == x_train[1])])
totalarray = torch.zeros(size=[len(x_train),16,6])
totalcount = 0

lenlist = []

# x_train = x_train[0:2]
for patient in x_train:
    if verbose: print('patient num:',patient)

    patientid = patient
    patient_df = get_patient(dataset,patient)[1]
    patient_df = patient_df.dropna()
    patient_df_sorted = patient_df.sort_values(by='visit')
    print('patient_df_sorted_beforecleave',patient_df_sorted)
    patient_df_sorted = cleavebaseline(patient_df_sorted,baseline=0.1)
    print('aftercleave',patient_df_sorted)
    xog,y,timesog = turntodata(patient_df_sorted)

    print(type(xog))
    if verbose:
        print("xog shape: ",xog.shape)

    lenlist.append(xog.shape[0])

    trainingscaler = StandardScaler() # i dont think i want this here
    x = trainingscaler.fit_transform(xog)


    if verbose:
        print("x shape: ",x.shape)
    # xvals = np.linspace(0,6,300)
    # numpoints
    xvals = timesog
    # y_interp = x
    # if verbose:
    #     print("x input shape: ",x.shape)
  
    xt = torch.tensor(np.expand_dims(x,axis=0),dtype=torch.float).to(device)
    timest = torch.tensor(xvals,dtype=torch.float).unsqueeze(0).unsqueeze(-1).to(device)
    print("xt size",xt.size())
# Column of ones (same number of rows, 1 column)
    new_col = (torch.ones((xt.size(1)))* int(patient)).unsqueeze(-1).unsqueeze(0).to(device)  # or any constant value like torch.full((x.size(0), 1), 5)
    print('times shape',timest.shape)
    print(xt.shape)
    # Concatenate along dimension 1 (c olumns)
    x_with_col = torch.cat((xt, new_col), dim=2).to(device)
    x_with_times = torch.cat((x_with_col, timest), dim=2).to(device)
    print(x_with_times)

    if x.shape[0] < 16:
        # if 16 - x.shape[0] < 4:
        #     padding = (0, 0, 4, 16 - x.shape[0] - 4) # Add 1 element to each side (left, right, top, bottom)
        # else:
        padding = (0, 0, 4, 16 - x.shape[0] - 4) # Add 1 element to each side (left, right, top, bottom)

        # Pad the tensor with a constant value (default is 0)
        x_with_times = F.pad(x_with_times, padding, mode='constant', value=0)
        # print(xt)



    # xt = torch.tensor(np.expand_dims(x,axis=0),dtype=torch.float).to(device)
    # timest = torch.tensor(xvals,dtype=torch.float).to(device)

    totalarray[totalcount] = x_with_times
    totalcount+=1

    # samp_trajs = xt[:,:,:]
    # samp_ts = timest[:]

print('final made',totalarray[-1])

    # print('h',np.shape(h))
print('lenlist',lenlist)
print(xt)
print(timesog)


# torch.save(totalarray, "fullpaddedxtest.pt")
newtest = torch.load("fullpaddedxtrain.pt")
print('finalnew',newtest[-1])

 