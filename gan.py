import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from collections import OrderedDict
from sync_batchnorm import SynchronizedBatchNorm2d

BatchNorm = SynchronizedBatchNorm2d

# generator

class NetG(nn.Module):
    def __init__(self, ngf=64, nz=100):
        super(NetG, self).__init__()
        self.ngf = ngf
        self.fc = nn.Linear(nz, ngf*8*4*4)

        self.g_block0 = G_Block(ngf * 8, ngf * 8, predict_mask=False)#4x4
        self.up_block0 = UpBlock()
        self.g_block1 = G_Block(ngf * 8, ngf * 8, predict_mask=False)#8x8
        self.up_block1 = UpBlock()
        self.g_block2 = G_Block(ngf * 8, ngf * 8, predict_mask=False)#16x16
        self.up_block2 = UpBlock()
        self.g_block3 = G_Block(ngf * 8, ngf * 8, predict_mask=False)#32x32
        self.up_block3 = UpBlock()
        self.g_block4 = G_Block(ngf * 8, ngf * 4, predict_mask=False)#64x64
        self.up_block4 = UpBlock()
        self.g_block5 = G_Block(ngf * 4, ngf * 2, predict_mask=False)#128x128
        self.up_block5 = UpBlock()
        self.g_block6 = G_Block(ngf * 2, ngf * 1, predict_mask=False)#256x256

        self.conv_img = nn.Sequential(
            BatchNorm(ngf),
            nn.LeakyReLU(0.2,inplace=True),
            nn.Conv2d(ngf, 3, 3, 1, 1),
            nn.Tanh()
        )
        self.conv_mask = nn.Sequential(
            nn.Conv2d(8 * ngf, 100, 3, 1, 1),
            BatchNorm(100),
            nn.ReLU(),
            nn.Conv2d(100, 1, 1, 1, 0)
        )        

    def forward(self, x, c):
        out = self.fc(x)
        out = out.view(x.size(0), 8 * self.ngf, 4, 4)

        out, stage_mask_4 = self.g_block0(out, c)
        out = self.up_block0(out)

        out, stage_mask_8 = self.g_block1(out, c)
        out = self.up_block1(out)

        out, stage_mask_16 = self.g_block2(out, c)
        out = self.up_block2(out)
        
        out, stage_mask_32 = self.g_block3(out, c)
        out = self.up_block3(out)
        
        out, stage_mask_64 = self.g_block4(out, c)
        out = self.up_block4(out)
        
        out, stage_mask_128 = self.g_block5(out, c)
        out = self.up_block5(out)
        
        out, stage_mask_256 = self.g_block6(out, c)
        out = self.conv_img(out)
        
        return out, [stage_mask_4, stage_mask_8, stage_mask_16, stage_mask_32,
                     stage_mask_64, stage_mask_128, stage_mask_256]
    
class UpBlock(nn.Module):
    def __init__(self, scale_factor=2):
        super(UpBlock, self).__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        out = F.interpolate(x, scale_factor=self.scale_factor) 
        return out
    
class G_Block(nn.Module):
    def __init__(self, in_ch, out_ch, num_w=256, predict_mask=True):
        super(G_Block, self).__init__()

        self.learnable_sc = in_ch != out_ch 
        self.predict_mask = predict_mask
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)     # ostaje ista velicina
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)    # ostaje ista velicina
        self.affine0 = affine(in_ch)
        self.affine1 = affine(out_ch)
        self.fea_l = nn.Linear(in_ch,256)
        self.fea_ll = nn.Linear(out_ch,256)
        self.gamma = nn.Parameter(torch.zeros(1))
        if self.learnable_sc:
            self.c_sc = nn.Conv2d(in_ch,out_ch, 1, stride=1, padding=0)     # ostaje ista velicina
        if self.predict_mask:
            self.conv_mask = nn.Sequential(
                nn.Conv2d(in_ch, 100, 3, 1, 1),
                BatchNorm(100),
                nn.ReLU(),
                nn.Conv2d(100, 1, 1, 1, 0)
            )

    def forward(self, x, y=None):
        if self.predict_mask:
            hh, ww = x.size(2), x.size(3)
            stage_mask = self.conv_mask(x)
            fusion_mask = torch.sigmoid(stage_mask)
        else:
            fusion_mask = None

        out = self.shortcut(x) + self.gamma * self.residual(x, y, fusion_mask)
        return out, fusion_mask

    def shortcut(self, x):
        if self.learnable_sc:
            x = self.c_sc(x)        # ostaje ista velicina
        return x
    
    def residual(self, x, y=None, fusion_mask=None):
        h = self.affine0(x, y, fusion_mask)
        h = nn.ReLU(inplace=True)(h)
        h = self.c1(h)      # ostaje ista velicina

        h = self.affine1(h, y, fusion_mask)
        h = nn.ReLU(inplace=True)(h)
        return self.c2(h)       # ostaje ista velicina
    
class affine(nn.Module):
    def __init__(self, num_features):
        super(affine, self).__init__()
        self.batch_norm2d = BatchNorm(num_features, affine=False)
        self.fc_gamma = nn.Sequential(OrderedDict([
            ('linear1',nn.Linear(256, 256)),
            ('relu1',nn.ReLU(inplace=True)),
            ('linear2',nn.Linear(256, num_features)),
            ]))
        self.fc_beta = nn.Sequential(OrderedDict([
            ('linear1',nn.Linear(256, 256)),
            ('relu1',nn.ReLU(inplace=True)),
            ('linear2',nn.Linear(256, num_features)),
            ]))
        self._initialize()

    def _initialize(self):
        nn.init.zeros_(self.fc_gamma.linear2.weight.data)
        nn.init.ones_(self.fc_gamma.linear2.bias.data)
        nn.init.zeros_(self.fc_beta.linear2.weight.data)
        nn.init.zeros_(self.fc_beta.linear2.bias.data)

    def forward(self, x, y=None, fusion_mask=None):
        x = self.batch_norm2d(x)
        weight = self.fc_gamma(y)
        bias = self.fc_beta(y)

        if weight.dim() == 1:
            weight = weight.unsqueeze(0)
        if bias.dim() == 1:
            bias = bias.unsqueeze(0)

        weight = weight.unsqueeze(-1).unsqueeze(-1).expand(x.size())
        bias = bias.unsqueeze(-1).unsqueeze(-1).expand(x.size())
        if fusion_mask != None:
            weight = weight * fusion_mask + 1
            bias = bias * fusion_mask
        return weight * x + bias
    
# discriminator

class NetD(nn.Module):
    def __init__(self, ndf):
        super(NetD, self).__init__()
        self.conv_img = nn.Conv2d(3, ndf, 3, 1, 1)#128 ostaje ista velicina
        self.block0 = resD(ndf * 1, ndf * 2)#64
        self.block1 = resD(ndf * 2, ndf * 4)#32
        self.block2 = resD(ndf * 4, ndf * 8)#16
        self.block3 = resD(ndf * 8, ndf * 16)#8
        self.block4 = resD(ndf * 16, ndf * 16)#4
        self.block5 = resD(ndf * 16, ndf * 16)#4
        self.COND_DNET = D_GET_LOGITS(ndf)

    def forward(self,x):
        # size: 256 
        out = self.conv_img(x) # 256
        out = self.block0(out) # 128
        out = self.block1(out) # 64 
        out = self.block2(out) # 32
        out = self.block3(out) # 16
        out = self.block4(out) # 8
        out = self.block5(out) # 4

        return out
    
class resD(nn.Module):
    def __init__(self, fin, fout, downsample=True):
        super().__init__() 
        self.downsample = downsample
        self.learned_shortcut = (fin != fout)
        self.conv_r = nn.Sequential(
            nn.Conv2d(fin, fout, 4, 2, 1, bias=False),  # upola smanji velicinu
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(fout, fout, 3, 1, 1, bias=False), # ostaje ista velicina
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.conv_s = nn.Conv2d(fin,fout, 1, stride=1, padding=0)   # ostaje ista velicina
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, c=None):   # upola smanji velicinu
        return self.shortcut(x)+self.gamma*self.residual(x)

    def shortcut(self, x):  # upola smanji velicinu
        if self.learned_shortcut:
            x = self.conv_s(x)
        if self.downsample:
            return F.avg_pool2d(x, 2)
        return x

    def residual(self, x):  # upola smanji velicinu
        return self.conv_r(x)

class D_GET_LOGITS(nn.Module):
    def __init__(self, ndf):
        super(D_GET_LOGITS, self).__init__()
        self.df_dim = ndf
        self.joint_conv = nn.Sequential(
            nn.Conv2d(ndf*16 + 256, ndf * 2, 3, 1, 1, bias=False), # ostaje ista velicina
            nn.LeakyReLU(0.2,inplace=True),
            nn.Conv2d(ndf*2, 1, 4, 1, 0, bias=False), # smanji velicinu za 3
        )

    def forward(self, out, y): # out je fake_features (4x4), y je sent_emb
        y = y.view(-1, 256, 1, 1)
        y = y.repeat(1, 1, 4, 4)
        h_c_code = torch.cat((out, y), 1)   # (256 + ndf*16) x 4 x 4 
        out = self.joint_conv(h_c_code)
        return out    # 1x1

# from prettytable import PrettyTable

# def count_parameters(model):
#     table = PrettyTable(["Modules", "Parameters"])
#     total_params = 0
#     for name, parameter in model.named_parameters():
#         if not parameter.requires_grad:
#             continue
#         params = parameter.numel()
#         table.add_row([name, params])
#         total_params += params
#     print(table)
#     print(f"Total Trainable Params: {total_params}")
#     return total_params

# from damsm import RNN_ENCODER,CustomLSTM
# from pathlib import Path
# import dataset
# from dataset import CUBDataset, COCODataset
# import matplotlib.pyplot as plt

# # PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'birds' / 'text_encoder200.pth'
# PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'DAMSMencoder' / 'text_encoder100.pth'
# BATCH_SIZE = 100 
# NUM_BATCHES = 10

# def normalize_img(img):
#     for k in range(3):
#         min = np.min(img[k])
#         max = np.max(img[k])
#         img[k] = (img[k] - min) / (max - min)
#     img = np.transpose(img,(1,2,0))
#     return img


# if __name__ == "__main__":
#     print("hello")

#     # netG = NetG()
#     netD = NetD(64)
#     count_parameters(netD)

#     # 7DF :                 params=28699291      trainable=28699291     28.7M
#     # 4DF_3SS :             params=29506894      trainable=29506894     29.5M
#     # 4SS_3DF :             params=30544095      trainable=30544095     30.5M
#     # 7SS :                 params=31351698      trainable=31351698     31.4M    
