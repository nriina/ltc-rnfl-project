#this is code to create a new latent nODE model and save it to the path

import argparse
import torch.nn as nn
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from helperfunctions import remove_value


# Initialize parser
parser = argparse.ArgumentParser(description="model params")

# Add optional arguments with defaults
parser.add_argument("--namestring", default="namestring", help="Your name (default: namestring)")
parser.add_argument("--verbose", action="store_true", help="Print extra information")
parser.add_argument("--latent_dim", default=4,help="nODE latent dim")
parser.add_argument("--nhidden", default=16,help='number of hidden untils for both latent ODE, decoder')
parser.add_argument("--rnn_nhidden", default=16,help="number of hidden units in encoder")
parser.add_argument("--obs_dim", default=4,help='obsurvation dimension')
parser.add_argument("--continuestatus", action="store_true", help="there exists a pretrained instance")
parser.add_argument("--iter", default=0,help="nODE latent dim")
# Parse the arguments
args = parser.parse_args()

class RecognitionRNN(nn.Module):

    def __init__(self, latent_dim=4, obs_dim=2, nhidden=25, nbatch=1):
        super(RecognitionRNN, self).__init__()
        self.nhidden = nhidden
        self.nbatch = nbatch
        self.i2h = nn.Linear(obs_dim + nhidden, nhidden)
        self.h2o = nn.Linear(nhidden, latent_dim * 2)

    def forward(self, x, h):
        combined = torch.cat((x, h), dim=1)
        h = torch.tanh(self.i2h(combined))
        out = self.h2o(h)
        return out, h

    def initHidden(self):
        return torch.zeros(self.nbatch, self.nhidden)

class Decoder(nn.Module):

    def __init__(self, latent_dim=4, obs_dim=2, nhidden=20):
        super(Decoder, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(latent_dim, nhidden)
        self.fc2 = nn.Linear(nhidden, obs_dim)

    def forward(self, z):
        out = self.fc1(z)
        out = self.relu(out)
        out = self.fc2(out)
        return out

class LatentODEfunc(nn.Module):

    def __init__(self, latent_dim=4, nhidden=20):
        super(LatentODEfunc, self).__init__()
        self.elu = nn.ELU(inplace=True)
        self.fc1 = nn.Linear(latent_dim, nhidden)
        self.fc2 = nn.Linear(nhidden, nhidden)
        self.fc3 = nn.Linear(nhidden, latent_dim)
        self.nfe = 0

    def forward(self, t, x):
        self.nfe += 1
        out = self.fc1(x)
        out = self.elu(out)
        out = self.fc2(out)
        out = self.elu(out)
        out = self.fc3(out)
        return out
    
if __name__ == "__main__":
    namestring = args.namestring
    device = torch.device('cuda:' + str(0))

    latent_dim = args.latent_dim
    nhidden = args.nhidden
    rnn_nhidden = args.rnn_nhidden
    obs_dim = args.obs_dim


    func = LatentODEfunc(latent_dim, nhidden).to(device)
    rec = RecognitionRNN(latent_dim, obs_dim, rnn_nhidden, 1).to(device)
    dec = Decoder(latent_dim, obs_dim, nhidden).to(device)
    params = (list(func.parameters()) + list(dec.parameters()) + list(rec.parameters()))

    if args.verbose:
        print("Name of model:",args.namestring)
        print("observation dim:",obs_dim)
        # print(rec)
        # print(func)
        # print(dec)
        info = [latent_dim,nhidden,rnn_nhidden,obs_dim]
        print(info)

    modelpath = '../models/'
    torch.save(func.state_dict(),modelpath+'nODEfunc_'+ namestring)
    torch.save(rec.state_dict(),modelpath+'node_rec_'+ namestring)
    torch.save(dec.state_dict(),modelpath+'node_dec_'+ namestring)
    np.save(modelpath+namestring+"info",info)



    #now split the dataset and save it
    datapath = "../data/"
    dataset = pd.read_csv(datapath + "IGPS_formatted_dataOCT.csv")

    x_train, x_test = train_test_split(dataset['patient'].unique(),test_size=0.3,random_state=42)
    x_train,x_test = remove_value(x_train,x_test)

    with open(datapath+'xtrain_'+namestring+'.npy', 'wb') as f:
        np.save(f, x_train)
    with open(datapath+'xtest_'+namestring+'.npy', 'wb') as f:
        np.save(f, x_test)
        

