from __future__ import print_function

import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from pathlib import Path

from damsm import RNN_ENCODER
from gan import NetG,NetD
import dataset
from dataset import CUBDataset, COCODataset, ImageNetDataset

# PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'birds' / 'text_encoder200.pth'
# SAVE_DIR_NAME = "out_cub4"    # <---
# CONFIG = "cub4_mask7M0F"      # <--- promijeniti i gan.py

# PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'DAMSMencoder' / 'text_encoder100.pth'
# SAVE_DIR_NAME = "out_coco4"     # <---
# CONFIG = "coco4_mask7M0F"      # <--- promijeniti i gan.py 

PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'DAMSMencoder' / 'text_encoder100.pth'
SAVE_DIR_NAME = "out_imagenet4"     # <---
CONFIG = "imagenet4_mask7M0F"      # <--- promijeniti i gan.py

CONTINUE_TRAINING = False        # <---
LOG_FILE = f"{CONFIG}.txt"



def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1: 
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        nn.init.constant_(m.bias.data, 0)        
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def train_gan(dataloader,netG,netD,text_encoder,optimizerG,optimizerD,num_epochs,batch_size,device,cuda_enabled):
    dataset.log(LOG_FILE, "Starting Training Loop...")
    real_label = 1.
    fake_label = 0.     
    for epoch in range(num_epochs):
        torch.cuda.empty_cache()        
        for i, data in enumerate(dataloader, 0):

            real_imgs, wrong_imgs, captions, caption_lens, real_imgs_names = dataset.prepare_data(data, cuda_enabled)     
            hidden = text_encoder.init_hidden(batch_size)

            words_embs, sent_emb = text_encoder(captions, caption_lens, hidden)
            words_embs, sent_emb = words_embs.detach(), sent_emb.detach()          

            words_embs = words_embs.transpose(0, 2)
            words_embs = words_embs.transpose(1, 2)
            sent_emb = words_embs[0]

            imgs = real_imgs[0].to(device)
            real_features = netD(imgs)           
            output = netD.COND_DNET(real_features, sent_emb)
            errD_real = torch.nn.ReLU()(1.0 - output).mean()
            D_x = output.mean().item()
 
            output = netD.COND_DNET(real_features[:(batch_size - 1)], sent_emb[1:batch_size])
            errD_mismatch = torch.nn.ReLU()(1.0 + output).mean()
            
            noise = torch.randn(batch_size, 100)
            noise=noise.to(device)
            
            fake, _ = netG(noise,sent_emb)  
            
            fake_features = netD(fake.detach()) 

            errD_fake = netD.COND_DNET(fake_features,sent_emb)
            errD_fake = torch.nn.ReLU()(1.0 + errD_fake).mean()          
            D_G_z = fake_features.mean().item()

            errD = errD_real + (errD_fake + errD_mismatch)/2.0
            optimizerD.zero_grad()
            optimizerG.zero_grad()
            errD.backward()
            optimizerD.step()            

            interpolated = (imgs.data).requires_grad_()
            sent_inter = (sent_emb.data).requires_grad_()
            features = netD(interpolated)
            out = netD.COND_DNET(features,sent_inter)
            ones = torch.ones(out.size())
            if cuda_enabled:
                ones = ones.cuda()
            grads = torch.autograd.grad(outputs=out,
                                    inputs=(interpolated,sent_inter),
                                    grad_outputs=ones,
                                    retain_graph=True,
                                    create_graph=True,
                                    only_inputs=True)
            grad0 = grads[0].view(grads[0].size(0), -1)
            grad1 = grads[1].view(grads[1].size(0), -1)
            grad = torch.cat((grad0,grad1),dim=1)                        
            grad_l2norm = torch.sqrt(torch.sum(grad ** 2, dim=1))
            d_loss_gp = torch.mean((grad_l2norm) ** 6)
            d_loss = 2.0 * d_loss_gp
            optimizerD.zero_grad()
            optimizerG.zero_grad()
            d_loss.backward()
            optimizerD.step()
            
            features = netD(fake)
            output = netD.COND_DNET(features,sent_emb)
            errG = - output.mean()
            optimizerG.zero_grad()
            optimizerD.zero_grad()
            errG.backward()
            optimizerG.step()            

            if i % 200 == 0:
                s = '[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z_int)): %.4f' \
                    % (epoch, num_epochs, i, len(dataloader), errD.item(), errG.item(), D_x, D_G_z)
                dataset.log(LOG_FILE, s)

        if epoch % 2 != 0:
             continue 
        with torch.no_grad():
            fake, [sm_4s,sm_8s,sm_16s,sm_32s,sm_64s,sm_128s,sm_256s] = netG(noise, sent_emb)
        for j in range(10):
            img = fake.detach().cpu().numpy()[j]
            for k in range(3):
                min = np.min(img[k])
                max = np.max(img[k])
                img[k] = (img[k] - min) / (max - min)
            img = np.transpose(img,(1,2,0))
            plt.imsave(f"workspace/{SAVE_DIR_NAME}/ssgan_{epoch}_{j}.jpg", img)
            torch.save(netG.state_dict(), f"models/{CONFIG}_generator")
            torch.save(netD.state_dict(), f"models/{CONFIG}_discriminator")
            torch.save(optimizerG.state_dict(), f"models/{CONFIG}_generator_optimizer")
            torch.save(optimizerD.state_dict(), f"models/{CONFIG}_discriminator_optimizer")            


if __name__ == "__main__":

    image_size = 256
    batch_size = 32
    workers = 1
    ngpu = 1
    nt = 256 
    ndf = 64
    num_epochs=502

    device = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")    
    cuda_enabled = (device.type == 'cuda' and ngpu >= 1)       

    seed = 100
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda_enabled:
        torch.cuda.manual_seed_all(seed)    

    cudnn.benchmark = True

    image_transform = transforms.Compose([
        transforms.Resize(int(image_size)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip()
        ])    

    ds = ImageNetDataset(transform=image_transform, log_file=LOG_FILE)

    dataloader = torch.utils.data.DataLoader(ds, batch_size=batch_size, drop_last=True, shuffle=False, num_workers=int(workers))   

    # init generator
    netG = NetG().to(device)
    if CONTINUE_TRAINING:
        netG.load_state_dict(torch.load(f"models/{CONFIG}_generator"))
    print(netG)

    # init discriminator
    netD = NetD(ndf).to(device)
    if CONTINUE_TRAINING:
        netD.load_state_dict(torch.load(f"models/{CONFIG}_discriminator"))    
    print(netD)        
   
    dataset.log(LOG_FILE, f"ds.num_words={ds.num_words}, nt={nt}")

    text_encoder = RNN_ENCODER(ds.num_words, nhidden=nt)  
    text_encoder.load_state_dict(torch.load(PRETRAINED_ENCODER_PATH, map_location=lambda storage, loc: storage)) 
    if cuda_enabled:
        text_encoder.cuda()
    # ne trenira se jer je pretrained
    for p in text_encoder.parameters():
        p.requires_grad = False
    text_encoder.eval()       

    optimizerG = torch.optim.Adam(netG.parameters(), lr=0.0001, betas=(0.0, 0.9))
    if CONTINUE_TRAINING:
        optimizerG.load_state_dict(torch.load(f"models/{CONFIG}_generator_optimizer"))    
        
    optimizerD = torch.optim.Adam(netD.parameters(), lr=0.0004, betas=(0.0, 0.9))  
    if CONTINUE_TRAINING:
        optimizerD.load_state_dict(torch.load(f"models/{CONFIG}_discriminator_optimizer"))    

    train_gan(dataloader,netG,netD,text_encoder,optimizerG,optimizerD,num_epochs,batch_size,device,cuda_enabled)
