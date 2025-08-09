import argparse
import torch.nn as nn
import torch
import numpy as np
# from helperfunctions import RunningAverageMeter, remove_value
import helperfunctions
from createmodel_nODE import LatentODEfunc, RecognitionRNN, Decoder
import pandas as pd
from sklearn.model_selection import train_test_split
adjoint = True
if adjoint:
    from torchdiffeq import odeint_adjoint as odeint
else:
    from torchdiffeq import odeint
from sklearn.preprocessing import StandardScaler
import time

parser = argparse.ArgumentParser(description="model params 3")
parser.add_argument("--namestring", default="namestring", help="Your name (default: namestring)")
parser.add_argument("--verbose", action="store_true", help="Print extra information")
parser.add_argument("--continuestatus", action="store_true", help="there exists a pretrained instance")
parser.add_argument("--iter", default=0,help="nODE latent dim")

args = parser.parse_args()

#load model from namestring
#load info and put it into the correct spots 
namestring = args.namestring
print("Loading model: ",namestring)

modelpath = "../models/"
device = torch.device('cuda:' + str(0))


modelinfo = np.load(modelpath+namestring+"info"+'.npy') 
latent_dim = modelinfo[0]
nhidden = modelinfo[1]
rnn_nhidden = modelinfo[2]
obs_dim = modelinfo[3]

modellogpath = '../models/logs/'

func = LatentODEfunc(latent_dim, nhidden).to(device) 
rec = RecognitionRNN(latent_dim, obs_dim, rnn_nhidden, 1).to(device)
dec = Decoder(latent_dim, obs_dim, nhidden).to(device)

iter = args.iter

if args.continuestatus:
    print('continuing')

    funcstate = torch.load(modelpath+'nODEfunc_'+ namestring)
    recstate = torch.load(modelpath+'node_rec_'+ namestring)
    decstate = torch.load(modelpath+'node_dec_'+ namestring)

    saveinfo = np.load(modellogpath + 'loginfo_'+ 'iter_' + str(iter) + '_' + namestring + '.npy')
    loss_bin = np.load(modellogpath + 'trainingloss_'+ 'iter_' + str(iter) + '_' + namestring + '.npy').tolist()
    valbin = np.load(modellogpath + 'valloss_'+ 'iter_' + str(iter) + '_' + namestring + '.npy').tolist()
    start = int(saveinfo[0])
    # print('start',start)


    funcstate = torch.load(modelpath+'nODEfunc_'+ namestring + '_' + str(iter))
    recstate = torch.load(modelpath+'node_rec_'+ namestring + '_' + str(iter))
    decstate = torch.load(modelpath+'node_dec_'+ namestring + '_' + str(iter))

    loss_meter = helperfunctions.RunningAverageMeter()
    val_loss_meter = helperfunctions.RunningAverageMeter()
    loss_meter.setavg(saveinfo[1])
    val_loss_meter.setavg(saveinfo[2])


else:

    funcstate = torch.load(modelpath+'nODEfunc_'+ namestring)
    recstate = torch.load(modelpath+'node_rec_'+ namestring)
    decstate = torch.load(modelpath+'node_dec_'+ namestring)
    start = 0
    loss_bin = []
    valbin = []
    loss_meter = helperfunctions.RunningAverageMeter()
    val_loss_meter = helperfunctions.RunningAverageMeter()

func.load_state_dict(funcstate)
rec.load_state_dict(recstate)
dec.load_state_dict(decstate)

params = (list(func.parameters()) + list(dec.parameters()) + list(rec.parameters()))
optimizer = torch.optim.Adam(params, lr=0.0001)

if args.verbose:
    print(namestring)
    print(func)
    print(modelinfo)

print("Model is loaded")

print("loading training data")
datapath = "../data/"
dataset = pd.read_csv(datapath + "IGPS_formatted_dataOCT.csv")
# xtrain = np.load(datapath+'xtrain_'+namestring+'.npy') #these only have the patient id's
# xtest = np.load(datapath+'xtest_'+namestring+'.npy') #only has patient id

#now trying with the tensorflow saved versions of the padded files
xtrain = torch.load(datapath+'fullpaddedxtrain.pt')
xtest = torch.load(datapath+'fullpaddedxtest.pt')

xtraintrimmed = xtrain[:, :, :-2]
timecol = xtrain[:, :, -1]
namecol = xtrain[:, :, -2]


# Remove last column (keep first 5 features)
# x_trimmed = x[:, :, :-1]  # shape (1, n, 5)

# Get last column, reshape to (1, n)
# last_col = x[:, :, -1]    # shape (1, n)

print('xtraintrimeed shape',xtraintrimmed.shape)  # torch.Size([1, 10, 5])
print('timecall shape',timecol[0])   # torch.Size([1, 10])
print('lastcol shape',namecol[0].unique())   # torch.Size([1, 10])


if args.verbose:
    # print("mean rnfl:",dataset['rnfl_avg'].mean()," +/-", dataset['rnfl_avg'].std())
    print(dataset.head())
    print(xtrain.shape)
    print(xtest.shape)

print("data loaded")


'''
print training params

then get into the loops
things to implement:
track progress
early stopping
periodic log saving
keep stuff for graph so you can see how the training looks as you train
maybe make a folder for each namestring

maybe load in old training graph data? definitely save everything

'''
early_stopping = True
validate = True
print_interval = 2
validation_interval = 2
save_interval = 3
noise_std = .03



# verbose = args.verbose
verbose = False
num_iterations = 10
epochs = 1 #how many times do I train on each patient, eventually to change so that I can do 1 patient but different starting points







print("Starting training")
for itr in range(start, start+num_iterations):
    starttime = time.time()
    if verbose: print('iteration',itr)
    
    for epoch in range(epochs):
        for patient in xtrain:
            if verbose: print(patient)
            optimizer.zero_grad()

            patientid = patient
            patient_df = helperfunctions.get_patient(dataset,patient)[1]
            patient_df = patient_df.dropna()
            patient_df_sorted = patient_df.sort_values(by='visit')
            patient_df_sorted = helperfunctions.cleavebaseline(patient_df_sorted,baseline=0.1)


            xog,y,timesog = helperfunctions.turntodata(patient_df_sorted)
            if verbose:
              print("xog shape: ",xog.shape)
            trainingscaler = StandardScaler()
            x = trainingscaler.fit_transform(xog)
            if verbose:
              print("x shape: ",x.shape)
            # xvals = np.linspace(0,6,300)
            # numpoints
            xvals = timesog
            # y_interp = x
            if verbose:
              print("x input shape: ",x.shape)


            xt = torch.tensor(np.expand_dims(x,axis=0),dtype=torch.float).to(device)
            timest = torch.tensor(xvals,dtype=torch.float).to(device)
            if verbose: print("xt shape: ",xt.shape)


            samp_trajs = xt[:,:,:]
            samp_ts = timest[:]
            if verbose: 
                print('samp trajs: ',samp_trajs.shape)
            h = rec.initHidden().to(device)
            # print('h',np.shape(h))
            for t in reversed(range(samp_trajs[0:2].size(1))): #add in a parameter so you can just do a start and end maybe
                obs = samp_trajs[:, t, :]
                out, h = rec.forward(obs, h)
            qz0_mean, qz0_logvar = out[:, :latent_dim], out[:, latent_dim:]
            epsilon = torch.randn(qz0_mean.size()).to(device)
            z0 = epsilon * torch.exp(.5 * qz0_logvar) + qz0_mean

            # forward in time and solve ode for reconstructions
            pred_z = odeint(func, z0, samp_ts).permute(1, 0, 2)
            pred_x = dec(pred_z)

            # compute loss
            noise_std_ = torch.zeros(pred_x.size()).to(device) + noise_std
            noise_logvar = 2. * torch.log(noise_std_).to(device)
            logpx = helperfunctions.log_normal_pdf(
                samp_trajs, pred_x, noise_logvar).sum(-1).sum(-1)
            pz0_mean = pz0_logvar = torch.zeros(z0.size()).to(device)
            analytic_kl = helperfunctions.normal_kl(qz0_mean, qz0_logvar,
                                    pz0_mean, pz0_logvar).sum(-1)
            loss = torch.mean(-logpx + analytic_kl, dim=0)
            loss.backward()
            optimizer.step()
            loss_meter.update(loss.item())
            # timedif = time.time()-starttime

    if not itr % print_interval:
        # print('Iter: {}, running avg elbo: {:.4f}'.format(itr, -loss_meter.avg))
        print("Training epoch took",time.time()-starttime,"seconds")
        loss_bin.append(-loss_meter.avg)


    if validate:
        # print("validating :)")
        with torch.no_grad():
            validation_predictions = [] #hold all the 1 or 0 for all patients
            val_all_patients = []
            for patient in xtest:
                patientid = patient

                # patientid = patient
                patient_df = helperfunctions.get_patient(dataset,patient)[1]
                patient_df = patient_df.dropna()
                patient_df_sorted = patient_df.sort_values(by='visit')
                patient_df_sorted = helperfunctions.cleavebaseline(patient_df_sorted,baseline=0.1)

                xog,y,timesog = helperfunctions.turntodata(patient_df_sorted)
                trainingscaler = StandardScaler()
                x = trainingscaler.fit_transform(xog)
                # xvals = np.linspace(0,6,300)
                xvals = timesog
                # yinterp = np.interp(xvals,timesog,x[:,:])
                yinterp = x
                xt = torch.tensor(np.expand_dims(yinterp,axis=0),dtype=torch.float).to(device)
                # xt = xt.unsqueeze(-1)
                timest = torch.tensor(xvals,dtype=torch.float).to(device)


                samp_trajs = xt[:,:,:]
                samp_ts = timest[:]

                h = rec.initHidden().to(device)
                # for t in reversed(range(samp_trajs.size(1))):
                for t in [0]:
                    obs = samp_trajs[:, t, :]
                    out, h = rec.forward(obs, h)

                qz0_mean, qz0_logvar = out[:, :latent_dim], out[:, latent_dim:]
                epsilon = torch.randn(qz0_mean.size()).to(device)
                z0 = epsilon * torch.exp(.5 * qz0_logvar) + qz0_mean

                # forward in time and solve ode for reconstructions
                pred_z = odeint(func, z0, samp_ts).permute(1, 0, 2)
                pred_x = dec(pred_z)

                noise_std_ = torch.zeros(pred_x.size()).to(device) + noise_std
                noise_logvar = 2. * torch.log(noise_std_).to(device)
                logpx = helperfunctions.log_normal_pdf(
                    samp_trajs, pred_x, noise_logvar).sum(-1).sum(-1)
                pz0_mean = pz0_logvar = torch.zeros(z0.size()).to(device)
                analytic_kl = helperfunctions.normal_kl(qz0_mean, qz0_logvar,
                                        pz0_mean, pz0_logvar).sum(-1)
                loss = torch.mean(-logpx + analytic_kl, dim=0)
                val_loss_meter.update(loss.item())


            if not itr % print_interval:
                valbin.append(-val_loss_meter.avg)


                print('training loss',str(itr),':',-loss_meter.avg)
                print('testing loss',str(itr),':',-val_loss_meter.avg)
                print("That epoch took ",time.time()- starttime," seconds")

    if not itr % save_interval:
        if itr > start:
            saveinfo = [itr, loss_meter.avg, val_loss_meter.avg]
            savetrainingloss = loss_bin
            savetestingloss = valbin

            np.save(modellogpath + 'loginfo_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',saveinfo)
            np.save(modellogpath + 'trainingloss_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',savetrainingloss)
            np.save(modellogpath + 'valloss_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',savetestingloss)
            torch.save(func.state_dict(),modelpath+'nODEfunc_'+ namestring + '_' + str(itr))
            torch.save(rec.state_dict(),modelpath+'node_rec_'+ namestring + '_' + str(itr))
            torch.save(dec.state_dict(),modelpath+'node_dec_'+ namestring + '_' + str(itr))




# modelname = 'node_rnnoct_full'
# torch.save(func.state_dict(),modelname)

# end = time.time()
# print("Total time: ",end-start)

# torch.save(func.state_dict(),'node_rnnoct_func_'+ namestring)
# torch.save(rec.state_dict(),'node_rnn_rec_'+ namestring)
# torch.save(dec.state_dict(),'node_rnnoct_dec_'+ namestring)