import os
import torch
import time
from utils import *
from fvcore.nn import FlopCountAnalysis

from architecture.SCI_SSM import SCI_SSM


input = torch.randn(1, 83, 256, 256).cuda()


model = SCI_SSM(input_dim=83, hidden_dim=84, stage=2, num_blocks=[1, 1, 1]).cuda()

flops = FlopCountAnalysis(model, input).total()
flops = flops/(1000*1000*1000)
print("{:>16s} : {:<.4f} [G]".format("FLOPs", flops))

num_parameters = sum(map(lambda x: x.numel(), model.parameters()))
num_parameters = num_parameters / (1000*1000)
print("{:>16s} : {:<.4f} [M]".format("#Params", num_parameters))