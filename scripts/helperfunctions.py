import numpy as np
import torch

def get_patient(dataset,patient_num=None):
    if patient_num == None:
        patientnum = np.random.choice(dataset['patient'].unique())
        return patientnum,dataset.loc[(dataset['patient'] == patientnum)]
    else:
        # patientnum
        return patient_num,dataset.loc[(dataset['patient'] == patient_num)]
    
def cleavebaseline(patient_df_sorted,baseline=None,verbose=0):
  if 0.1 and 0.2 in patient_df_sorted['visit'].to_numpy():
    # baseline = 0.1
    if baseline == None:
      baseline = np.random.choice([0.1,0.2])

    if baseline == None:
      #drop row
      rowtodrop = patient_df_sorted.loc[patient_df_sorted['visit'] == baseline]
      patient_df_sorted = patient_df_sorted.drop(index = rowtodrop.index)
    else:
      if baseline == 0.1:
        if 0.1 in patient_df_sorted['visit'].unique():
          rowtodrop = patient_df_sorted.loc[patient_df_sorted['visit'] == 0.2] #only has 0.2 so just keep it as is
        else:
           return patient_df_sorted
      else:
        rowtodrop = patient_df_sorted.loc[patient_df_sorted['visit'] == 0.1]

      patient_df_sorted = patient_df_sorted.drop(index = rowtodrop.index)

    return patient_df_sorted
  else:
    if verbose: print("0.1 and 0.2 are not both included in the visit column")
    # return 
    # return 0
  return patient_df_sorted


def turntodata(patient_df_sorted=None,withtimes=0): #only use x for right now, probably dont need to use in the final rendition
    if withtimes:
       return patient_df_sorted[['visit','iop','sbp','dbp','rnfl_avg']].to_numpy(),patient_df_sorted['rnfl_avg'].to_numpy(),patient_df_sorted['visit'].to_numpy()
       
    else:
      return patient_df_sorted[['visit','iop','sbp','dbp','rnfl_avg']].to_numpy(),patient_df_sorted['rnfl_avg'].to_numpy(),patient_df_sorted['visit'].to_numpy()


def remove_value(arr1, arr2, value=577): #takes training and testing list of patient indexes
    # Check if value is in first array
    mask1 = arr1 != value
    if not mask1.all():  # If we found the value
        return arr1[mask1], arr2
    # If not in first array, check second array
    mask2 = arr2 != value
    return arr1, arr2[mask2]

def loss_per_year(targets,preds,times):
  absolute_val_loss = []
  if len(targets) == len(preds):
    return abs(targets - preds),times
  else:
    print("Error targets and preds are not the same length")

class RunningAverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, momentum=0.99):
        self.momentum = momentum
        self.reset()

    def reset(self):
        self.val = None
        self.avg = 0
    def setavg(self,newavg):
       self.avg = newavg

    def update(self, val):
        if self.val is None:
            self.avg = val
        else:
            self.avg = self.avg * self.momentum + val * (1 - self.momentum)
        self.val = val


def log_normal_pdf(x, mean, logvar):
    const = torch.from_numpy(np.array([2. * np.pi])).float().to(x.device)
    const = torch.log(const)
    return -.5 * (const + logvar + (x - mean) ** 2. / torch.exp(logvar))


def normal_kl(mu1, lv1, mu2, lv2):
    v1 = torch.exp(lv1)
    v2 = torch.exp(lv2)
    lstd1 = lv1 / 2.
    lstd2 = lv2 / 2.

    kl = lstd2 - lstd1 + ((v1 + (mu1 - mu2) ** 2.) / (2. * v2)) - .5
    return kl


def masked_mse_loss(output, target, mask):
    # output, target: [batch, time, features]
    # mask: [batch, time]
    
    loss_raw = (output - target) ** 2  # shape: [B, T, F]
    loss_per_timestep = loss_raw.mean(dim=-1)  # [B, T], mean over features
    masked_loss = (loss_per_timestep * mask).sum() / mask.sum()
    return masked_loss

# # LightningModule for training a RNNSequence module
# class SequenceLearner(pl.LightningModule):
#     def __init__(self, model, lr=0.005):
#         super().__init__()
#         self.model = model
#         self.lr = lr

#     # def training_step(self, batch, batch_idx):
#     #     x, y = batch
#     #     y_hat, _ = self.model.forward(x)
#     #     y_hat = y_hat.view_as(y)
#     #     loss = nn.MSELoss()(y_hat, y)
#     #     self.log("train_loss", loss, prog_bar=True)
#     #     return {"loss": loss}

    
#     def training_step(self, batch, batch_idx):
#         x, y, mask = batch
#         y_hat, _ = self.model.forward(x)
#         y_hat = y_hat.view_as(y)
#         loss = masked_mse_loss(y_hat, y, mask)
#         self.log("train_loss", loss, prog_bar=True)
#         return {"loss": loss}
    
    

