from __future__ import print_function

from damsm import RNN_ENCODER
import random
import numpy as np

import matplotlib.pyplot as plt
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from pathlib import Path

from gan import NetG
import dataset
from dataset import CUBDataset, COCODataset, ImageNetDataset

# PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'birds' / 'text_encoder200.pth'
PRETRAINED_ENCODER_PATH = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'DAMSMencoder' / 'text_encoder100.pth'

SAVE_DIR_NAME = "out_imagenet1"
GENERATOR_PATH = "models/imagenet1_mask_7F0M_generator"

# NUM_IMAGES = 1000
BATCH_SIZE = 100
NUM_BATCHES = 100  

def normalize_img(img):
    for k in range(3):
        min = np.min(img[k])
        max = np.max(img[k])
        img[k] = (img[k] - min) / (max - min)
    img = np.transpose(img,(1,2,0))
    return img

LOG_FILE = f"generate_images_{SAVE_DIR_NAME}.txt"

def init_log_file():
    open(LOG_FILE, 'w').close()

def log(str):
    with open(LOG_FILE, 'a') as f:
        f.write(f"{str}\n")
        f.close()

if __name__ == "__main__":
    image_size = 256
    ngpu = 1
    workers = 1    
    nt = 256 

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

    ds = ImageNetDataset(transform=image_transform)

    # za cub4
    # za FID staviti shuffle False, a za inception staviti True
    # za ostale datasetove staviti True i za FID i za inception
    dataloader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, drop_last=True, shuffle=True, num_workers=int(workers))   
    netG = NetG().to(device)
    print(netG)

    text_encoder = RNN_ENCODER(ds.num_words, nhidden=nt)  
    text_encoder.load_state_dict(torch.load(PRETRAINED_ENCODER_PATH, map_location=lambda storage, loc: storage)) 
    if cuda_enabled:
        text_encoder.cuda()
    for p in text_encoder.parameters():
        p.requires_grad = False
    text_encoder.eval()           

    netG = NetG().to(device)
    netG.load_state_dict(torch.load(GENERATOR_PATH))     

    generated_images = 0
    batch = 0

    for i, data in enumerate(dataloader, 0):
        real_imgs, wrong_imgs, captions, caption_lens, real_imgs_names = dataset.prepare_data(data, cuda_enabled)     
        hidden = text_encoder.init_hidden(BATCH_SIZE)
        
        # log(len(real_imgs))
        # log(real_imgs[0].shape)

        # words_embs: batch_size x nef x seq_len
        # sent_emb: batch_size x nef
        words_embs, sent_emb = text_encoder(captions, caption_lens, hidden)
        words_embs, sent_emb = words_embs.detach(), sent_emb.detach()   

        # za imagenet staviti prvi wordembs
        words_embs = words_embs.transpose(0, 2)
        words_embs = words_embs.transpose(1, 2)
        sent_emb = words_embs[0]             

        noise = torch.randn(BATCH_SIZE, 100)
        noise = noise.to(device) 

        with torch.no_grad():
            fake, _ = netG(noise, sent_emb)
        for j in range(len(fake)):
            fake_img = fake.detach().cpu().numpy()[j]
            fake_img = normalize_img(fake_img)
            real_img = real_imgs[0].detach().cpu().numpy()[j]
            real_img = normalize_img(real_img)
            plt.imsave(f"workspace/eval/{SAVE_DIR_NAME}/fake/fake_b{batch}_img{j}.jpg", fake_img)
            plt.imsave(f"workspace/eval/{SAVE_DIR_NAME}/real/real_b{batch}_img{j}.jpg", real_img)    

        batch += 1
        if batch >= NUM_BATCHES:
            break            



