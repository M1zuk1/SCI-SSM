import torch
from .SCI_SSM import SCI_SSM


def model_generator(method, pretrained_model_path=None):
    if method == 'sci_ssm_s':
        model = SCI_SSM(input_dim=83, hidden_dim=84, stage=2, num_blocks=[1, 1, 1]).cuda()
    elif method == 'sci_ssm_m':
        model = SCI_SSM(input_dim=83, hidden_dim=84, stage=2, num_blocks=[3, 3, 3]).cuda()
    elif method == 'sci_ssm_l':
        model = SCI_SSM(input_dim=83, hidden_dim=84, stage=2, num_blocks=[4, 4, 4]).cuda()
    else:
        print(f'Method {method} is not defined !!!!')
    if pretrained_model_path is not None:
        print(f'load model from {pretrained_model_path}')
        checkpoint = torch.load(pretrained_model_path)
        model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint.items()},
                              strict=True)
    return model