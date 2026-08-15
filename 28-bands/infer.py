
import torch
import time
from utils import * 
from option import opt
from model.MSM_20 import MSM
from model.MST import MST
from model.CST import CST
from model.MST_plus_plus import MST_Plus_Plus
from model.Lambda_net import Lambda_Net
from model.SCI_SSM import SCI_SSM

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Intialize mask
mask3d_batch, input_mask = init_mask(opt.mask_path, opt.input_mask, 10)


def test(model):
    test_data = LoadTest(opt.test_path)

    test_gt = test_data.cuda().float()
    input_meas = init_meas(test_gt, mask3d_batch, opt.input_setting)
    model.eval()
    psnr_list, ssim_list, sam_list = [], [], []
    with torch.no_grad():
        model_out = model(input_meas, input_mask)

    
    for k in range(test_gt.shape[0]):
        psnr_val = torch_psnr(model_out[k, :, :, :], test_gt[k, :, :, :])
        ssim_val = torch_ssim(model_out[k, :, :, :], test_gt[k, :, :, :])
        sam_val = torch_sam(model_out[k, :, :, :].permute(1, 2, 0).cpu().numpy(), test_gt[k, :, :, :].permute(1, 2, 0).cpu().numpy())
        psnr_list.append(psnr_val.detach().cpu().numpy())
        ssim_list.append(ssim_val.detach().cpu().numpy())
        sam_list.append(sam_val)
        print(f"Scene {k + 1}: PSNR = {psnr_val:.4f}, SSIM = {ssim_val:.4f}, SAM = {sam_val:.4f}")
    pred = np.transpose(model_out.detach().cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    truth = np.transpose(test_gt.cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    psnr_mean = np.mean(np.asarray(psnr_list))
    ssim_mean = np.mean(np.asarray(ssim_list))
    sam_mean = np.mean(np.asarray(sam_list))
    print('===> testing psnr = {:.2f}, ssim = {:.3f}, sam = {:.3f}'
                .format(psnr_mean, ssim_mean,sam_mean))
    return pred, truth


if __name__ == '__main__':
    model = SCI_SSM(input_dim=28, hidden_dim=28, stage=2, num_blocks=[3, 4, 4]).cuda()


    checkpoint = torch.load('/home/wanglishun/shizheyu/Final_Version/checkpoint/model_epoch_433.pth')



    model.load_state_dict(checkpoint)

    test(model)









