'''
This is a file for creating LTC models
it will also create a dataset with a split for itself to train and save that to the same icon
'''


import argparse
import torch.nn as nn
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from helperfunctions import remove_value

from ncps.wirings import AutoNCP 
from ncps.torch import LTC
import pytorch_lightning as pl

import torch.utils.data as data

import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from helperfunctions import remove_value, get_patient, cleavebaseline, turntodata
from sklearn.model_selection import train_test_split
import torch
from sklearn.preprocessing import StandardScaler

save = True
verbose = True
device = torch.device('cuda:' + str(0))


# Initialize parser
parser = argparse.ArgumentParser(description="model params")

# Add optional arguments with defaults
parser.add_argument("--namestring", default="namestring", help="Your name (default: namestring)")
parser.add_argument("--verbose", action="store_true", help="Print extra information")

parser.add_argument("--neurons", default=16,help='total number of neurons including motor neurons (outputs)')
parser.add_argument("--outputsize", default=1,help="output size")
parser.add_argument("--inputsize", default=5,help='input size')

parser.add_argument("--continuestatus", action="store_true", help="there exists a pretrained instance")
parser.add_argument("--iter", default=0,help="nODE latent dim")
# Parse the arguments
args = parser.parse_args()

def masked_mse_loss(output, target, mask):
    loss_raw = (output - target) ** 2  # shape: [B, T, F]
    loss_per_timestep = loss_raw.mean(dim=-1)  # [B, T], mean over features
    masked_loss = (loss_per_timestep * mask).sum() / mask.sum()
    return masked_loss

def padd_data(dataset,idlist = None,datasetlen=16,dimsize=5,toplen = 3,verbose=1):
    '''
    dataset is a pd dataset i think, with a column 'patient' that is a patient id number
    it pads the front with frontlen and then adds onto the back how every many to reach the datasetlen which needs to be longer
    than any of the sequences.. this like keeps everything the same len to speed up training

    there is masking in the loss function (seen above) to compensate for padding in the loss.. I need to get the mask from pad
    data so I can mask the padded 0s
    toplen = padded 0s in front of any sequence

    Plan:
    - add in mask making into the padded model - done 
    #pad model takes a len for the beginning and end
    mask needs to be the same size and put a 0 with the pad and 1's with the normal
    - make an array of 1s the same size as the oriignal and pad
    - make an array of ones the size of the new and use the dimensions to iterate and change to 0s
    - 

    - run tests and then finish code - done


    - ponder about ramifications for padding visit number.. should be cool right - masked on training so it doesnt matter



    '''

    longestsequencelen = dataset['patient'].value_counts().max()

    datasetlen = longestsequencelen + toplen
    batchsize = len(dataset['patient'].unique())

    totalarray = torch.zeros(size=[len(dataset['patient'].unique()),datasetlen,dimsize])
    totalcount = 0 #this tracks what patient were at in the padded dataset
    if not idlist:
        idlist = dataset['patient'].unique()

    trainingmask = torch.zeros((batchsize, datasetlen,dimsize))


    for patient in idlist:
        if verbose: print('patient num:',patient)

        patientid = patient
        patient_df = get_patient(dataset,patient)[1]
        patient_df = patient_df.dropna()
        patient_df_sorted = patient_df.sort_values(by='visit')

        if verbose:
            print('patient_df_sorted_beforecleave',patient_df_sorted)

        patient_df_sorted = cleavebaseline(patient_df_sorted,baseline=0.1)

        if verbose:
            print('aftercleave',patient_df_sorted)

        x,y,timesog = turntodata(patient_df_sorted,withtimes=True)     

        if verbose:
            print(type(x))
            print("xog shape: ",x.shape)


        
        xt = torch.tensor(np.expand_dims(x,axis=0),dtype=torch.float).to(device)
        

        if verbose:
            print("xt size",xt.size())
        if verbose:
            print("og x", x)
            print("x shape",x.shape[0])

        if x.shape[0] < datasetlen:
            # if 16 - x.shape[0] < 4:
            #     padding = (0, 0, 4, 16 - x.shape[0] - 4) # Add 1 element to each side (left, right, top, bottom)
            
            padding = (0, 0, toplen, datasetlen - x.shape[0] - toplen) # Add  (left, right, top, bottom)

            # Pad the tensor with a constant value (default is 0)
            x_with_times = F.pad(xt, padding, mode='constant', value=0)
            # print(xt)

             # Set middle 4 timesteps to 1

        totalarray[totalcount] = x_with_times



        trainingmask[totalcount, toplen:toplen+ x.shape[0],:] = 1.0 #one's where we want it to count cuz this is multiplied to loss by time

        if totalcount == 0:
            print("x shape 0 ",x.shape[0])
            print('top len',toplen)
            print('1 len',x.shape[0] + toplen)
            print("training mask shape",trainingmask.shape)
            print('mask',trainingmask[0])
        totalcount+=1


    return totalarray, trainingmask

# LightningModule for training a RNNSequence module

class SequenceLearner(pl.LightningModule):
    def __init__(self, model, lr=0.005):
        super().__init__()
        self.model = model
        self.lr = lr


    # def training_step(self, batch, batch_idx):
    #     x, y = batch
    #     y_hat, _ = self.model.forward(x)
    #     y_hat = y_hat.view_as(y)
    #     loss = nn.MSELoss()(y_hat, y)
    #     self.log("train_loss", loss, prog_bar=True)
    #     return {"loss": loss} masked one

    #
    
    def training_step(self, batch, batch_idx):
        x, y, mask = batch
        y_hat, _ = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = masked_mse_loss(y_hat, y, mask)
        self.log("train_loss", loss, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat, _ = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = nn.MSELoss()(y_hat, y)

        self.log("val_loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        # Here we just reuse the validation_step for testing
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)
    
if __name__ == "__main__":
    namestring = args.namestring
    device = torch.device('cuda:' + str(0))

    inputsize = args.inputsize #these are not included in neuron count

    outputsize = args.outputsize #this is included in neurons 
    neurons = args.neurons

    wiring = AutoNCP(neurons, outputsize)  # 16 units, 1 motor neuron #need to refresh what these numbers are for but here is size
    ltc_model = LTC(inputsize, wiring, batch_first=True)#input, output dimensions? or is one o

    #save it here? do we need teh seauence learner class

    #this code block creates a visualization of the model
    # learn = SequenceLearner(ltc_model, lr=0.01)
    # trainer = pl.Trainer(
    # logger=pl.loggers.CSVLogger("log"),
    # max_epochs=400,
    # gradient_clip_val=1,  # Clip gradient to stabilize training
    # )

    # sns.set_style("white")
    # plt.figure(figsize=(6, 4))
    # legend_handles = wiring.draw_graph(draw_labels=True,  neuron_colors={"command": "tab:cyan"})
    # plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(1, 1))
    # sns.despine(left=True, bottom=True)
    # plt.tight_layout()
    # plt.show()
    info = [inputsize,neurons,outputsize] #maybe add a flag for padded or not?
    if args.verbose:
        print("Name of model:",args.namestring)
        print("intput size:",inputsize)
        print(info)

    modelpath = '../models/'


    np.save(modelpath+namestring+"_info",info)
    if save:
        torch.save(ltc_model.state_dict(), modelpath+namestring+"_ltc.pth")



    #now split the dataset and save it
    datapath = "../data/"

    dataset = pd.read_csv(datapath + "IGPS_formatted_dataOCT.csv")

    x_train, x_test = train_test_split(dataset['patient'].unique(),test_size=0.3,random_state=42)
    x_train,x_test = remove_value(x_train,x_test)

    trainingdataset= dataset[dataset['patient'].isin(x_train)]
    
    testingdataset= dataset[dataset['patient'].isin(x_test)]

    print("training people", trainingdataset['patient'].unique())
    print("trainingdatasetvlen",trainingdataset.shape)
    print("testing people", testingdataset['patient'].unique())
    print("testing len",testingdataset.shape)

    scaledtrainingdataset = trainingdataset.copy()
    scaledtesting = testingdataset.copy()
    columnstoscale = ['iop','sbp','dbp','rnfl_avg']
    trainingscaler = StandardScaler() # i dont think i want this here
    scaledtrainingdataset[columnstoscale]  = trainingscaler.fit_transform(trainingdataset[columnstoscale])
    scaledtesting[columnstoscale] = trainingscaler.transform(testingdataset[columnstoscale])

    print("oriignal dataset\n",trainingdataset.head())
    print("scaled dataset\n",scaledtrainingdataset.head())
    print("---")
    print("oriignal testing\n",testingdataset.head())
    print("scaled testing\n",scaledtesting.head())

    padtrial, padmask = padd_data(scaledtrainingdataset,verbose=0)
    padvaltest, padvalmask = padd_data(scaledtesting,verbose=0)

    print(padtrial[0,:,0])
    # print('value counts',np.max(scaledtrainingdataset['patient'].value_counts()))
    # print(padtrial.shape)
    # print(scaledtesting.shape)

    print('mask trial',padmask[0])
    print(padmask.shape)


    #save stuff
    torch.save(padtrial,datapath+namestring+"_traininginput.pt")
    torch.save(padmask,datapath+namestring+"_trainingmask.pt")

    torch.save(padvaltest,datapath+namestring+"_testinginput.pt")
    torch.save(padvalmask,datapath+namestring+"_testingmask.pt")

    print('valmask shape',padvalmask.shape)
    print('val shape',padvaltest.shape)




