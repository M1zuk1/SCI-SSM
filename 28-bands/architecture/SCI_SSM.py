import torch
from torch import einsum
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import _calculate_fan_in_and_fan_out

import math
import warnings
from einops import rearrange
from mamba_ssm import Mamba
from .ss2d import SS2D
from .csms6s import CrossScan_1, CrossScan_2, CrossScan_3, CrossScan_4
from .csms6s import CrossMerge_1, CrossMerge_2, CrossMerge_3, CrossMerge_4

##########################################################################
## Init weights
def _no_grad_trunc_normal(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal(tensor, mean, std, a, b)


##########################################################################
## Layer norm
class LayerNorm(nn.Module):
    def __init__(self, dim, fn):
        super(LayerNorm, self).__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x).permute(0, 3, 1, 2)
        return self.fn(x, *args, **kwargs)
    
##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class GatedFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2, bias=False):
        super(GatedFeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = x.chunk(2, dim=1)
        x1 = self.dwconv(x1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x
    

##########################################################################
## Group-wise Hybrid Spatial Block
class GHSB(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=3, expand=2, bias=False):
        super(GHSB, self).__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.mamba_list = nn.ModuleList()
        self.group_num = 4
        hidden_dim = dim // self.group_num
        for i in range(self.group_num):
            self.mamba_list.append(
                SS2D(
                    d_model=hidden_dim,
                    d_state=d_state,
                    ssm_ratio=expand,
                    d_conv=d_conv
                )
            )
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
        self.skip_scanle = nn.Parameter(torch.ones(1))

    def forward(self, x):
        scan_list = [CrossScan_1, CrossScan_2, CrossScan_3, CrossScan_4]
        merge_list = [CrossMerge_1, CrossMerge_2, CrossMerge_3, CrossMerge_4]

        x = self.conv(self.dwconv(x))

        input = rearrange(x, 'b c h w -> b h w c')

        input_list = torch.chunk(input, chunks=self.group_num, dim=-1)

        out_list = []

        ssb_in = input_list[0]

        ssb_out = self.mamba_list[0](ssb_in, CrossScan=scan_list[0], CrossMerge=merge_list[0])

        out_list.append(ssb_out)

        for i in range(1, self.group_num):
            ssb_in = input_list[i]
            ssb_out = self.mamba_list[i](ssb_in+ssb_out, CrossScan=scan_list[i], CrossMerge=merge_list[i])
            out_list.append(ssb_out)

        output = torch.cat(out_list, dim=-1)

        output = rearrange(output, 'b h w c -> b c h w')

        output = self.out_conv(output)

        return output
    
##########################################################################
## Bi-directional Patch Spectral Block
class BPSB(nn.Module):
    def __init__(self, dim, patch_size=[4, 4], d_state=32, d_conv=4, expand=2, bias=False, bimamba=True):
        super(BPSB, self).__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.patch_size = patch_size
        self.spectral_mamba = Mamba(d_model=patch_size[0]*patch_size[1], d_state=d_state, d_conv=d_conv, expand=expand, bimamba=bimamba)

        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
        self.skip_scanle = nn.Parameter(torch.ones(1))

    def forward(self, x):
        '''
        x: [b, c, h, w]
        return: [b, c, h, w]
        '''
        b, c, h, w = x.shape

        x = self.conv(self.dwconv(x))

        input = rearrange(x, 'b c (h1 h2) (w1 w2) -> b (c h1 w1) (h2 w2)', h2=self.patch_size[0], w2=self.patch_size[1])
        
        output = self.spectral_mamba(input)
        
        output = rearrange(output, 'b (c h1 w1) (h2 w2) -> b c (h1 h2) (w1 w2)', h1=h//self.patch_size[0], w1=w//self.patch_size[1], h2=self.patch_size[0], w2=self.patch_size[1])

        output = self.out_conv(output)

        return output


##########################################################################
## Spatial-Spectral Aggregation Block
class SSAB(nn.Module):
    def __init__(self, dim, num_blocks=2, patch_size=[4, 4]):
        super(SSAB, self).__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                LayerNorm(dim, GHSB(dim=dim)),
                LayerNorm(dim, BPSB(dim=dim, patch_size=patch_size)),
                LayerNorm(dim, GatedFeedForward(dim=dim))
            ]))

    def forward(self, x):
        '''
        x: [b, c, h, w]
        return: [b, c, h, w]
        '''
        for (ghsb, bpsb, ff) in self.blocks:
        # for (ssb1, ssb2) in self.blocks:
            x = ghsb(x) + x
            x = bpsb(x) + x
            x = ff(x) + x

        return x
    

##########################################################################
class SCI_SSM(nn.Module):
    def __init__(self, input_dim, hidden_dim, stage=3, num_blocks=[2, 2, 2], patch_size=[8, 8]):
        super(SCI_SSM, self).__init__()
        self.hidden_dim = hidden_dim
        self.stage = stage
        self.input_dim = input_dim

        # Initial Input 
        self.initial_input = nn.Conv2d(input_dim*2, input_dim, 1, padding=0, bias=True)

        # Input projection
        self.embedding = nn.Conv2d(input_dim, hidden_dim, 3, 1, 1, bias=False)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_stage = hidden_dim
        for i in range(stage):
            self.encoder_layers.append(nn.ModuleList([
                SSAB(dim=dim_stage, num_blocks=num_blocks[i], patch_size=patch_size),
                nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False)
            ]))
            dim_stage *= 2
        # Bottleneck
        self.bottleneck = SSAB(dim=dim_stage, num_blocks=num_blocks[-1], patch_size=patch_size)

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            self.decoder_layers.append(nn.ModuleList([
                 nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                 nn.Conv2d(dim_stage, dim_stage // 2, 1, 1, bias=False),
                 SSAB(dim=dim_stage // 2, num_blocks=num_blocks[stage - 1 - i], patch_size=patch_size)
            ]))
            dim_stage //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.hidden_dim, self.input_dim, 3, 1, 1, bias=False)

        # activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, mask=None):
        '''
        x: [b, c, h, w]
        return out: [b, c, h, w]
        '''
        if mask == None:
            mask = torch.zeros((1, 28, 256, 256)).cuda()


        x = self.initial_input(torch.cat([x, mask], dim=1))

        # Embedding
        fea = self.lrelu(self.embedding(x))

        # Encoder
        fea_encoder = []
        for(SSAB, FeaDownSample) in self.encoder_layers:
            fea = SSAB(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)

        # Decoder
        for i, (FeaUpSample, Fution, SSAB) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.stage-1-i]], dim=1))
            fea = SSAB(fea)

        # Mapping
        out = self.mapping(fea) + x

        return out
    