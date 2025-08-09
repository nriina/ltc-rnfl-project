'''

This is a file to train an ltc on minerva



8/9

picking this up, seems like create model is done but going to try and start this file 
made it so i can make a big dataset of different lengths

1. load in the correct model - done
2. training loop 1x through - done
3. Save model/checkpoint - done
4. Load model from checkpoint and continue training - done
- add all things into terminal parameters.. so that we can run mass tests with terminal commands
 - a way to change the sequence len
5. code for testing - consider different file
6. early stopping
7. mass training script
'''

import argparse
import torch.nn as nn
import torch
import numpy as np
# from helperfunctions import RunningAverageMeter, remove_value
import helperfunctions



from createmodel_LTC import SequenceLearner

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import time

from ncps.wirings import AutoNCP 
from ncps.torch import LTC
import pytorch_lightning as pl
import torch.utils.data as data

import matplotlib.pyplot as plt
import seaborn as sns


def modify_sequence_length(data, target_length=1):
   """
   Modify dataset to only keep first N timesteps after padding.
   
   Args:
       data: Tensor of shape (batch, timestep, features) with zero padding at start
       target_length: Number of timesteps to keep after padding (1, 2, 3, etc.)
   
   Returns:
       Modified tensor with same shape but only target_length timesteps after padding
   """
   batch_size, max_timesteps, features = data.shape
   modified_data = torch.zeros_like(data)
   
   for batch_idx in range(batch_size):
       # Find where actual data starts (first non-zero timestep)
       sequence = data[batch_idx]  # (timestep, features)
       
       # Check each timestep - if any feature is non-zero, it's not padding
       non_zero_mask = (sequence != 0).any(dim=1)  # (timestep,)
       
       if non_zero_mask.any():
           # Find first non-zero timestep
           first_real_timestep = torch.where(non_zero_mask)[0][0].item()
           
           # Calculate how many timesteps we can actually use
           available_timesteps = max_timesteps - first_real_timestep
           actual_length = min(target_length, available_timesteps)
           
           # Copy the specified number of timesteps
           end_idx = first_real_timestep + actual_length
           modified_data[batch_idx, first_real_timestep:end_idx] = data[batch_idx, first_real_timestep:end_idx]
   
   return modified_data

# def create_mixed_sequence_dataset(data, sequence_lengths, labels=None):
#    """
#    Create a larger dataset with multiple copies using different sequence lengths.
   
#    Args:
#        data: Tensor of shape (batch, timestep, features) with zero padding at start
#        sequence_lengths: List of sequence lengths to create (e.g., [1, 3, 5])
#        labels: Optional labels tensor to replicate along with data
   
#    Returns:
#        Tuple of (combined_data, combined_labels) where each is concatenated
#    """
#    combined_data_list = []
#    combined_labels_list = []
   
#    for seq_len in sequence_lengths:
#        # Create modified version with this sequence length
#        modified_data = modify_sequence_length(data, target_length=seq_len)
#        combined_data_list.append(modified_data)
       
#        # If labels provided, replicate them
#        if labels is not None:
#            combined_labels_list.append(labels)
   
#    # Concatenate all versions along batch dimension
#    combined_data = torch.cat(combined_data_list, dim=0)
   
#    if labels is not None:
#        combined_labels = torch.cat(combined_labels_list, dim=0)
#        return combined_data, combined_labels
#    else:
#        return combined_data

def create_mixed_sequence_dataset(data, sequence_lengths, labels=None, mask=None):
   """
   Create a larger dataset with multiple copies using different sequence lengths.
   
   Args:
       data: Tensor of shape (batch, timestep, features) with zero padding at start
       sequence_lengths: List of sequence lengths to create (e.g., [1, 3, 5])
       labels: Optional labels tensor to replicate along with data
       mask: Optional mask tensor to replicate along with data
   
   Returns:
       Tuple of (combined_data, combined_labels, combined_mask) or subset based on inputs
   """
   combined_data_list = []
   combined_labels_list = []
   combined_mask_list = []
   
   for seq_len in sequence_lengths:
       # Create modified version with this sequence length
       modified_data = modify_sequence_length(data, target_length=seq_len)
       combined_data_list.append(modified_data)
       
       # If labels provided, replicate them
       if labels is not None:
           combined_labels_list.append(labels)
           
       # If mask provided, replicate it
       if mask is not None:
           combined_mask_list.append(mask)
   
   # Concatenate all versions along batch dimension
   combined_data = torch.cat(combined_data_list, dim=0)
   
   results = [combined_data]
   
   if labels is not None:
       combined_labels = torch.cat(combined_labels_list, dim=0)
       results.append(combined_labels)
   
   if mask is not None:
       combined_mask = torch.cat(combined_mask_list, dim=0)
       results.append(combined_mask)
   
   # Return tuple of what was provided
   if len(results) == 1:
       return results[0]
   else:
       return tuple(results)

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


modelinfo = np.load(modelpath+namestring+"_info"+'.npy') 

inputsize = modelinfo[0]
neurons = modelinfo[1]
outputsize = modelinfo[2]

modellogpath = '../models/logs/'

iter = args.iter

if args.continuestatus:
    print('continuing')

    wiring = AutoNCP(neurons, outputsize)  # 16 units, 1 motor neuron #need to refresh what these numbers are for but here is size
    ltc_model = LTC(inputsize, wiring, batch_first=True)#input, output dimensions? or is one o
    # iter = 10
    ltc_model.load_state_dict(torch.load(modelpath+namestring+"_ltc.pth"))
    ltc_model.load_state_dict(torch.load(modelpath+'LTC_'+ namestring + '_' + str(iter)+ '.pth'))
    # modelpath+'LTC_'+ namestring + '_' + str(iter)+ '.pth'

    start = 0
    loss_bin = []
    valbin = []

    loss_meter = helperfunctions.RunningAverageMeter()
    val_loss_meter = helperfunctions.RunningAverageMeter()

    seq_len = np.load(modellogpath + 'seqlens'+ 'iter_' + str(iter) + '_' + namestring + '.npy')



else:
    print("untrained model")
    wiring = AutoNCP(neurons, outputsize)  # 16 units, 1 motor neuron #need to refresh what these numbers are for but here is size
    ltc_model = LTC(inputsize, wiring, batch_first=True)#input, output dimensions? or is one o
    
    ltc_model.load_state_dict(torch.load(modelpath+namestring+"_ltc.pth"))
    # ltc_model.load_state_dict(torch.load(modelpath+'LTC_'+ namestring + '_' + str(iter)+ '.pth'))
    # modelpath+'LTC_'+ namestring + '_' + str(num_iterations)+ '.pth

    start = 0
    loss_bin = []
    valbin = []

    loss_meter = helperfunctions.RunningAverageMeter()
    val_loss_meter = helperfunctions.RunningAverageMeter()

# func.load_state_dict(funcstate)
# rec.load_state_dict(recstate)
# dec.load_state_dict(decstate)
# if visualize:
#     sns.set_style("white")
#     plt.figure(figsize=(6, 4))
#     legend_handles = wiring.draw_graph(draw_labels=True,  neuron_colors={"command": "tab:cyan"})
#     plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(1, 1))
#     sns.despine(left=True, bottom=True)
#     plt.tight_layout()
#     plt.show()

# if args.verbose:
if 1:
    print(namestring)
    print('inputsize',inputsize)
    print(modelinfo)

print("Model is loaded")

print("loading training data")
datapath = "../data/"
dataset = pd.read_csv(datapath + "IGPS_formatted_dataOCT.csv")
# xtrain = np.load(datapath+'xtrain_'+namestring+'.npy') #these only have the patient id's
# xtest = np.load(datapath+'xtest_'+namestring+'.npy') #only has patient id

    #save stuff
xinput = torch.load(datapath+namestring+"_traininginput.pt")
x_inputmask = torch.load(datapath+namestring+"_trainingmask.pt")

xtestinput = torch.load(datapath+namestring+"_testinginput.pt")
xtest_inputmask = torch.load(datapath+namestring+"_testingmask.pt")


# outputtensor = xinput[:,:,3]
validateoutput = xtestinput[:,:,3]
#validate doesnt need a mask because its not getting trained right... thick about this


#make it so the input is 0'd out after a number of timesteps

training_timesteps = 3 #an an int from 1-full len of dataset

print("first one ex",xinput[0,:,:2])
# xinput = modify_sequence_length(xinput,training_timesteps)
xtestinput = modify_sequence_length(xtestinput,training_timesteps)
seq_lens = [1,1,1,2,3,4,30]
xinput,x_inputmask = create_mixed_sequence_dataset(xinput,seq_lens,mask=x_inputmask)
outputtensor = xinput[:,:,3]
print("second one ex",xinput[0,:,:2])
print("second val",outputtensor[0])


print('train input shape',xinput.shape)
print('train output shape',outputtensor.shape)
print('train input mask shape',x_inputmask.shape)

dataloader = data.DataLoader(
    data.TensorDataset(xinput, outputtensor, x_inputmask), batch_size=1, shuffle=True, num_workers=4
)

print('test input shape',xtestinput.shape)
print('validate output shape',validateoutput.shape)
print('test input mask shape',xtest_inputmask.shape)
validateloader = data.DataLoader(
    data.TensorDataset(xtestinput, validateoutput), batch_size=1, shuffle=True, num_workers=4
)

if args.verbose:
    # print("mean rnfl:",dataset['rnfl_avg'].mean()," +/-", dataset['rnfl_avg'].std())
    print(dataset.head())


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
num_iterations = 3
learning_rate = 0.001
epochs = 1 #how many times do I train on each patient, eventually to change so that I can do 1 patient but different starting points

trainer = pl.Trainer(
    logger=pl.loggers.CSVLogger("log"),
    max_epochs=num_iterations,
    gradient_clip_val=1,  # Clip gradient to stabilize training
)

patient_number = np.random.randint(30)
with torch.no_grad():
  prediction = ltc_model(xtestinput)[0].numpy()

plt.figure(figsize=(6, 4))
plt.plot(xtestinput[patient_number, :,3], label="Target input",)
plt.plot(validateoutput[patient_number, :], label="Target output")
# plt.plot(validateoutput[patient_number, :], label="NCP output")
plt.plot(prediction[patient_number, :, 0], label="NCP output")
# plt.ylim((-1, 1))
plt.title("Before training")
plt.legend(loc="upper right")
print(patient_number)
plt.show()

print("Starting training")
learn = SequenceLearner(ltc_model, lr=learning_rate)

#training
trainer.fit(learn, dataloader)

#validation
results = trainer.test(learn, validateloader)

#Visualize ig


sns.set()
with torch.no_grad():
  prediction = ltc_model(xtestinput)[0].numpy()


plt.figure(figsize=(6, 4))
plt.plot(xtestinput[patient_number, :,3], label="Target input",)
plt.plot(validateoutput[patient_number, :], label="Target output")
# plt.plot(validateoutput[patient_number, :], label="NCP output")
plt.plot(prediction[patient_number, :, 0], label="NCP output")
# plt.ylim((-1, 1))
plt.title("After training")
plt.legend(loc="upper right")
print(patient_number)
plt.show()

newnum = int(iter) + num_iterations
np.save(modellogpath + 'seqlens'+ 'iter_' + str(newnum) + '_' + namestring + '.npy',seq_lens)
torch.save(ltc_model.state_dict(),modelpath+'LTC_'+ namestring + '_' + str(newnum)+ '.pth')



# for itr in range(start, start+num_iterations):
#     starttime = time.time()
#     if verbose: print('iteration',itr)

    
#     for epoch in range(epochs):
#         for patient in xtrain:
#             if verbose: print(patient)
#             optimizer.zero_grad()

#             patientid = patient
#             patient_df = helperfunctions.get_patient(dataset,patient)[1]
#             patient_df = patient_df.dropna()
#             patient_df_sorted = patient_df.sort_values(by='visit')
#             patient_df_sorted = helperfunctions.cleavebaseline(patient_df_sorted,baseline=0.1)


#             xog,y,timesog = helperfunctions.turntodata(patient_df_sorted)
#             if verbose:
#               print("xog shape: ",xog.shape)
#             trainingscaler = StandardScaler()
#             x = trainingscaler.fit_transform(xog)
#             if verbose:
#               print("x shape: ",x.shape)
#             # xvals = np.linspace(0,6,300)
#             # numpoints
#             xvals = timesog
#             # y_interp = x
#             if verbose:
#               print("x input shape: ",x.shape)


#             xt = torch.tensor(np.expand_dims(x,axis=0),dtype=torch.float).to(device)
#             timest = torch.tensor(xvals,dtype=torch.float).to(device)
#             if verbose: print("xt shape: ",xt.shape)


#             samp_trajs = xt[:,:,:]
#             samp_ts = timest[:]
#             if verbose: 
#                 print('samp trajs: ',samp_trajs.shape)
#             h = rec.initHidden().to(device)
#             # print('h',np.shape(h))
#             for t in reversed(range(samp_trajs[0:2].size(1))): #add in a parameter so you can just do a start and end maybe
#                 obs = samp_trajs[:, t, :]
#                 out, h = rec.forward(obs, h)
#             qz0_mean, qz0_logvar = out[:, :latent_dim], out[:, latent_dim:]
#             epsilon = torch.randn(qz0_mean.size()).to(device)
#             z0 = epsilon * torch.exp(.5 * qz0_logvar) + qz0_mean

#             # forward in time and solve ode for reconstructions
#             pred_z = odeint(func, z0, samp_ts).permute(1, 0, 2)
#             pred_x = dec(pred_z)

#             # compute loss
#             noise_std_ = torch.zeros(pred_x.size()).to(device) + noise_std
#             noise_logvar = 2. * torch.log(noise_std_).to(device)
#             logpx = helperfunctions.log_normal_pdf(
#                 samp_trajs, pred_x, noise_logvar).sum(-1).sum(-1)
#             pz0_mean = pz0_logvar = torch.zeros(z0.size()).to(device)
#             analytic_kl = helperfunctions.normal_kl(qz0_mean, qz0_logvar,
#                                     pz0_mean, pz0_logvar).sum(-1)
#             loss = torch.mean(-logpx + analytic_kl, dim=0)
#             loss.backward()
#             optimizer.step()
#             loss_meter.update(loss.item())
#             # timedif = time.time()-starttime

#     if not itr % print_interval:
#         # print('Iter: {}, running avg elbo: {:.4f}'.format(itr, -loss_meter.avg))
#         print("Training epoch took",time.time()-starttime,"seconds")
#         loss_bin.append(-loss_meter.avg)


#     if validate:
#         # print("validating :)")
#         with torch.no_grad():
#             validation_predictions = [] #hold all the 1 or 0 for all patients
#             val_all_patients = []
#             for patient in xtest:
#                 patientid = patient

#                 # patientid = patient
#                 patient_df = helperfunctions.get_patient(dataset,patient)[1]
#                 patient_df = patient_df.dropna()
#                 patient_df_sorted = patient_df.sort_values(by='visit')
#                 patient_df_sorted = helperfunctions.cleavebaseline(patient_df_sorted,baseline=0.1)

#                 xog,y,timesog = helperfunctions.turntodata(patient_df_sorted)
#                 trainingscaler = StandardScaler()
#                 x = trainingscaler.fit_transform(xog)
#                 # xvals = np.linspace(0,6,300)
#                 xvals = timesog
#                 # yinterp = np.interp(xvals,timesog,x[:,:])
#                 yinterp = x
#                 xt = torch.tensor(np.expand_dims(yinterp,axis=0),dtype=torch.float).to(device)
#                 # xt = xt.unsqueeze(-1)
#                 timest = torch.tensor(xvals,dtype=torch.float).to(device)


#                 samp_trajs = xt[:,:,:]
#                 samp_ts = timest[:]

#                 h = rec.initHidden().to(device)
#                 # for t in reversed(range(samp_trajs.size(1))):
#                 for t in [0]:
#                     obs = samp_trajs[:, t, :]
#                     out, h = rec.forward(obs, h)

#                 qz0_mean, qz0_logvar = out[:, :latent_dim], out[:, latent_dim:]
#                 epsilon = torch.randn(qz0_mean.size()).to(device)
#                 z0 = epsilon * torch.exp(.5 * qz0_logvar) + qz0_mean

#                 # forward in time and solve ode for reconstructions
#                 pred_z = odeint(func, z0, samp_ts).permute(1, 0, 2)
#                 pred_x = dec(pred_z)

#                 noise_std_ = torch.zeros(pred_x.size()).to(device) + noise_std
#                 noise_logvar = 2. * torch.log(noise_std_).to(device)
#                 logpx = helperfunctions.log_normal_pdf(
#                     samp_trajs, pred_x, noise_logvar).sum(-1).sum(-1)
#                 pz0_mean = pz0_logvar = torch.zeros(z0.size()).to(device)
#                 analytic_kl = helperfunctions.normal_kl(qz0_mean, qz0_logvar,
#                                         pz0_mean, pz0_logvar).sum(-1)
#                 loss = torch.mean(-logpx + analytic_kl, dim=0)
#                 val_loss_meter.update(loss.item())


#             if not itr % print_interval:
#                 valbin.append(-val_loss_meter.avg)


#                 print('training loss',str(itr),':',-loss_meter.avg)
#                 print('testing loss',str(itr),':',-val_loss_meter.avg)
#                 print("That epoch took ",time.time()- starttime," seconds")

#     if not itr % save_interval:
#         if itr > start:
#             saveinfo = [itr, loss_meter.avg, val_loss_meter.avg]
#             savetrainingloss = loss_bin
#             savetestingloss = valbin

#             np.save(modellogpath + 'loginfo_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',saveinfo)
#             np.save(modellogpath + 'trainingloss_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',savetrainingloss)
#             np.save(modellogpath + 'valloss_'+ 'iter_' + str(itr) + '_' + namestring + '.npy',savetestingloss)
#             torch.save(func.state_dict(),modelpath+'nODEfunc_'+ namestring + '_' + str(itr))
#             torch.save(rec.state_dict(),modelpath+'node_rec_'+ namestring + '_' + str(itr))
#             torch.save(dec.state_dict(),modelpath+'node_dec_'+ namestring + '_' + str(itr))




# modelname = 'node_rnnoct_full'
# torch.save(func.state_dict(),modelname)

# end = time.time()
# print("Total time: ",end-start)

# torch.save(func.state_dict(),'node_rnnoct_func_'+ namestring)
# torch.save(rec.state_dict(),'node_rnn_rec_'+ namestring)
# torch.save(dec.state_dict(),'node_rnnoct_dec_'+ namestring)