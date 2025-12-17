from architecture import *
from utils import *
import torch
import scipy.io as scio
import time
import wandb
import random
import os
import numpy as np
from tqdm import tqdm
from torch.autograd import Variable
import torchvision.transforms as transforms
import datetime
from option import opt
import torch.nn.functional as F


os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
if not torch.cuda.is_available():
    raise Exception('NO GPU!')

date_time = str(datetime.datetime.now())
date_time = time2file_name(date_time)

# init mask
mask3d_batch_train, input_mask_train = init_mask(opt.mask_path, opt.input_mask, opt.batch_size)
mask3d_batch_test, input_mask_test = init_mask(opt.mask_path, opt.input_mask, 1)

# dataset
train_set = LoadTraining(opt.train_path)
test_data = LoadTest(opt.test_path)

# saving path
result_path = opt.outf + date_time + '/result/'
model_path = opt.outf + date_time + '/model/'
if not os.path.exists(result_path):
    os.makedirs(result_path)
if not os.path.exists(model_path):
    os.makedirs(model_path)

# model
if opt.method == 'hdnet':
    model, FDL_loss =  model_generator(opt.method, opt.pretrained_model_path).cuda()
else:
    model = model_generator(opt.method, opt.pretrained_model_path).cuda()


# optimizing
optimizer = torch.optim.Adam(model.parameters(), lr=opt.learning_rate, betas=(0.9, 0.999))
if opt.scheduler=='MultiStepLR':
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=opt.milestones, gamma=opt.gamma)
elif opt.scheduler=='CosineAnnealingLR':
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.max_epoch, eta_min=1e-6)
mse = torch.nn.MSELoss().cuda()


def train(epoch, logger):
    epoch_loss = 0
    begin = time.time()
    batch_num =  batch_num = int(np.floor(opt.epoch_sam_num / opt.batch_size))
    for i in tqdm(range(batch_num)):
        gt_batch = shuffle_crop(train_set, opt.batch_size)
        gt = Variable(gt_batch).cuda().float()
        input_meas = init_meas(gt, mask3d_batch_train, opt.input_setting)
        
        optimizer.zero_grad()

        if opt.method in ['cst_s', 'cst_m', 'cst_l']:
            model_out, diff_pred = model(input_meas, input_mask_train)
            model_out = torch.clamp(model_out, 0, 1)
            loss = torch.sqrt(mse(model_out, gt))
            diff_gt = torch.mean(torch.abs(model_out.detach() - gt),dim=1, keepdim=True)  # [b,1,h,w]
            loss_sparsity = F.mse_loss(diff_gt, diff_pred)
            loss = loss + 2 * loss_sparsity
        else:
            model_out = model(input_meas, input_mask_train)
            model_out = torch.clamp(model_out, 0, 1)
            loss = torch.sqrt(mse(model_out, gt))

        if opt.method == 'hdnet':
            fdl_loss = FDL_loss(model_out, gt)
            loss = loss + 0.7 * fdl_loss
        epoch_loss += loss.data
        loss.backward()
        optimizer.step()
    end = time.time()
    logger.info("===> Epoch {} Complete: Avg. Loss: {:.6f} time: {:.2f}".
                format(epoch, epoch_loss / batch_num, (end - begin)))

    return 0

def test(epoch, logger):
    psnr_list, ssim_list = [], []
    truth_list = []
    pred_list = []
    for test_gt in test_data:
        gt = Variable(torch.from_numpy(test_gt)).cuda().float()
        gt = gt.permute(2, 0, 1)
        input = gt.unsqueeze(0)
        input_meas = init_meas(input, mask3d_batch_test, opt.input_setting).float()
        model.eval()
        begin = time.time()
        with torch.no_grad():
            if opt.method in ['cst_s', 'cst_m', 'cst_l']:
                model_out, _ = model(input_meas, input_mask_test)
            else:
                model_out = model(input_meas, input_mask_test)
            model_out = torch.clamp(model_out, 0, 1)
            psnr_val = torch_psnr(model_out.squeeze(0), input.squeeze(0))
            ssim_val = torch_ssim(model_out.squeeze(0), input.squeeze(0))
            psnr_list.append(psnr_val.detach().cpu().numpy())
            ssim_list.append(ssim_val.detach().cpu().numpy())
            pred_list.append(model_out)
            truth_list.append(input)        
        end = time.time()
    pred = torch.cat(pred_list, dim=0)
    truth = torch.cat(truth_list, dim=0)
    pred = np.transpose(pred.detach().cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    truth = np.transpose(truth.cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    psnr_mean = np.mean(np.asarray(psnr_list))
    ssim_mean = np.mean(np.asarray(ssim_list))
    logger.info('===> Epoch {}: testing psnr = {:.2f}, ssim = {:.3f}, time: {:.2f}'
                .format(epoch, psnr_mean, ssim_mean,(end - begin)))
    model.train()
    return pred, truth, psnr_list, ssim_list, psnr_mean, ssim_mean

def main():
    logger = gen_log(model_path)
    logger.info(opt)
    psnr_max = 0
    for epoch in range(1, opt.max_epoch + 1):
        train(epoch, logger)
        (pred, truth, psnr_all, ssim_all, psnr_mean, ssim_mean) = test(epoch, logger)
        scheduler.step()
        if psnr_mean > psnr_max:
            psnr_max = psnr_mean
            if psnr_mean > 21:
                name = result_path + '/' + 'Test_{}_{:.2f}_{:.3f}'.format(epoch, psnr_max, ssim_mean) + '.mat'
                scio.savemat(name, {'truth': truth, 'pred': pred, 'psnr_list': psnr_all, 'ssim_list': ssim_all})
                checkpoint(model, epoch, model_path, logger)

if __name__ == '__main__':
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    main()