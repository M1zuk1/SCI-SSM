
import os
import torch
import time
from utils import * 
from fvcore.nn import FlopCountAnalysis

from option import opt
from architecture.SCI_SSM import SCI_SSM

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
if torch.cuda.is_available():
	device = torch.device("cuda")
else:
	device = torch.device("cpu")
input = torch.randn(1, 28, 256, 256).cuda()

model = SCI_SSM(input_dim=28, hidden_dim=28, stage=2, num_blocks=[1, 1, 1]).to(device) 



flops = FlopCountAnalysis(model, input).total()
flops = flops/10**9
print("{:>16s} : {:<.4f} [G]".format("FLOPs", flops))

num_parameters = sum(map(lambda x: x.numel(), model.parameters()))
num_parameters = num_parameters / 10 ** 6
print("{:>16s} : {:<.4f} [M]".format("#Params", num_parameters))