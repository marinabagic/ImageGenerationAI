import os
import numpy as np
import pandas as pd
import random
import torch
import torch.nn.parallel
import torch.utils.data
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path
import matplotlib.pyplot as plt
from random import randrange
from PIL import Image
import pickle
from nltk.tokenize import RegexpTokenizer
from collections import defaultdict
from torch.autograd import Variable

CUB_CAPTIONS_DIR = Path(__file__).parent / 'datasets' / 'birds' / 'text' / 'text'
CUB_CAPTIONS_PKL_SAVE_PATH = Path(__file__).parent / 'datasets' / 'birds' / 'captions.pickle'
CUB_LABELS_FILE = Path(__file__).parent / 'datasets' / 'CUB_200_2011' / 'CUB_200_2011' / 'images.txt'   
CUB_BOUNDING_BOXES_FILE = Path(__file__).parent / 'datasets' / 'CUB_200_2011' / 'CUB_200_2011' / 'bounding_boxes.txt'
CUB_IMAGES_DIR = Path(__file__).parent / 'datasets' / 'CUB_200_2011' / 'CUB_200_2011' / 'images'
CUB_BRANCH_NUM = 1
CUB_MAX_CAPTIONS_PER_IMAGE = 10

COCO_CAPTIONS_PKL_SAVE_PATH = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'captions_DAMSM.pickle'    
COCO_TRAIN_LABELS_FILE = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'train' / 'filenames.pickle'    
COCO_TEST_LABELS_FILE = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'test' / 'filenames.pickle'    
COCO_IMAGES_DIR = Path(__file__).parent / 'datasets' / 'coco_new' / 'coco' / 'images' / 'train2014'     
COCO_BRANCH_NUM = 1
COCO_MAX_CAPTIONS_PER_IMAGE = 5

IMAGENET_FILENAMES_FILE = Path(__file__).parent / 'datasets' / 'imagenet' / 'new_images.txt'
IMAGENET_IMAGES_DIR = Path(__file__).parent / 'datasets' / 'imagenet' / 'train'     # datasets/imagenet/train (/n12304913/, ...)
IMAGENET_CAPTIONS_FILE = Path(__file__).parent / 'datasets' / 'imagenet' / 'new_synset_mapping.txt'     # synsets
IMAGENET_CAPTIONS_PKL_SAVE_PATH = Path(__file__).parent / 'datasets' / 'birds' / 'captions.pickle'
IMAGENET_BRANCH_NUM = 1    
IMAGENET_MIN_WORDS_PER_SENTENCE = 18

MIN_WORDS_PER_SENTENCE = 18
BASE_IMAGE_SIZE = 256

def init_log_file(log_file):
    open(log_file, 'w').close()

def log(log_file, str):
    with open(log_file, 'a') as f:
        f.write(f"{str}\n")
        f.close()

def prepare_data(data, cuda_enabled):
    real_imgs, wrong_imgs, caps, cap_len, real_imgs_names = data

    sorted_cap_lens, sorted_cap_indices = torch.sort(cap_len, 0, True)

    real_imgs_sorted = []
    for i in range(len(real_imgs)):
        real_imgs[i] = real_imgs[i][sorted_cap_indices]
        var = Variable(real_imgs[i])
        if cuda_enabled:
            var = var.cuda()
        real_imgs_sorted.append(var)

    wrong_imgs_sorted = []
    for i in range(len(wrong_imgs)):
        wrong_imgs[i] = wrong_imgs[i][sorted_cap_indices]
        var = Variable(wrong_imgs[i])
        if cuda_enabled:
            var = var.cuda()        
        wrong_imgs_sorted.append(var)        

    caps = caps[sorted_cap_indices].squeeze()
    # class_ids = class_ids[sorted_cap_indices].numpy()
    real_imgs_names_sorted = [real_imgs_names[i] for i in sorted_cap_indices.numpy()] 
    caps = Variable(caps)
    sorted_cap_lens = Variable(sorted_cap_lens)    
    if cuda_enabled:
        caps = caps.cuda()
        sorted_cap_lens = sorted_cap_lens.cuda()
    # log(f"cuda enabled = {cuda_enabled}")

    return [real_imgs, wrong_imgs_sorted, caps, sorted_cap_lens, real_imgs_names_sorted]            

def prepare_data_damsm(data, cuda_enabled):
    real_imgs, _, caps, sorted_cap_lens, real_imgs_names_sorted = prepare_data(data, cuda_enabled)
    return real_imgs, caps, sorted_cap_lens, None, real_imgs_names_sorted

def save_image(image, name):
    for k in range(3):
        min = np.min(image[k])
        max = np.max(image[k])
        image[k] = (image[k] - min) / (max - min)        
    plt.imsave(f"./{name}.jpg", np.transpose(image,(1,2,0)))    

def crop_image(img, bounding_box):
    width, height = img.size
    r = int(np.maximum(bounding_box[2], bounding_box[3]) * 0.75)
    center_x = int((2 * bounding_box[0] + bounding_box[2]) / 2)
    center_y = int((2 * bounding_box[1] + bounding_box[3]) / 2)
    y1 = np.maximum(0, center_y - r)
    y2 = np.minimum(height, center_y + r)
    x1 = np.maximum(0, center_x - r)
    x2 = np.minimum(width, center_x + r)
    img = img.crop([x1, y1, x2, y2])
    return img
	
class CUBDataset(Dataset):
    def __init__(self, img_dir=CUB_IMAGES_DIR, 
                        labels_file=CUB_LABELS_FILE, 
                        captions_dir=CUB_CAPTIONS_DIR, 
                        base_image_size=BASE_IMAGE_SIZE,
                        captions_pkl_path=CUB_CAPTIONS_PKL_SAVE_PATH,
                        bounding_boxes_path=None,
                        transform=None, 
                        target_transform=None,
                        log_file="cub_log.txt"):
        init_log_file(log_file)
        self.log_file = log_file
        self.img_labels = pd.read_csv(labels_file, sep=' ')
        self.captions_dir = captions_dir
        self.img_dir = img_dir
        self.captions_pkl_path = captions_pkl_path
        self.bounding_boxes_path = bounding_boxes_path
        self.transform = transform
        self.target_transform = target_transform
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        self.image_size = []
        for i in range(CUB_BRANCH_NUM):
            self.image_size.append(base_image_size)
            base_image_size *= 2
        self.captions,self.idx_to_word,self.word_to_idx,self.num_words = self.load_text_data()            

    def __len__(self):
        return len(self.img_labels)
    
    def load_captions(self):
        final_captions = []
        for i in range(len(self.img_labels)):
            img_name = self.img_labels.iloc[i, 1]
            captions_file_name = img_name.replace(r'.jpg', '.txt')
            captions_path = os.path.join(self.captions_dir, captions_file_name)
            with open(captions_path) as file:
                captions = [line.rstrip() for line in file]
            captions = captions[:CUB_MAX_CAPTIONS_PER_IMAGE]
            for c in captions:
                c = c.replace("\ufffd\ufffd", " ")
                tokenizer = RegexpTokenizer(r'\w+')
                tokens = tokenizer.tokenize(c.lower())     
                tokens_new = []
                for t in tokens:
                    t = t.encode('ascii', 'ignore').decode('ascii')
                    if len(t) > 0:
                        tokens_new.append(t)
                final_captions.append(tokens_new)                           
        return final_captions
    
    def build_dictionary(self, captions):
        word_counts = defaultdict(float)
        for sent in captions:
            for word in sent:
                word_counts[word] += 1

        vocab = [w for w in word_counts if word_counts[w] >= 0]
        idx_to_word = {}
        idx_to_word[0] = '<end>'
        word_to_idx = {}
        word_to_idx['<end>'] = 0
        ix = 1
        for w in vocab:
            word_to_idx[w] = ix
            idx_to_word[ix] = w
            ix += 1

        captions_new = []
        for t in captions:
            rev = []
            for w in t:
                if w in word_to_idx:
                    rev.append(word_to_idx[w])
            captions_new.append(rev)
        return [captions_new, idx_to_word, word_to_idx, len(idx_to_word)]
    
    def load_text_data(self):
        path = self.captions_pkl_path
        # path = CUB_CAPTIONS_PKL_SAVE_PATH       
        if not os.path.isfile(path):
            captions = self.load_captions()    
            captions,idx_to_word,word_to_idx,num_words = self.build_dictionary(captions)
            with open(path, 'wb') as f:
                pickle.dump([captions, idx_to_word, word_to_idx, num_words], f, protocol=2)
                log(self.log_file, f"saved captions pickle to {path}")
        else:
            with open(path, 'rb') as f:
                pkl = pickle.load(f)
                captions,idx_to_word,word_to_idx,num_words = pkl[0],pkl[1],pkl[2],pkl[3]
                del pkl
                log(self.log_file, f"loaded captions pickle from {path}")
        return captions,idx_to_word,word_to_idx,num_words
    
    def get_caption(self, sent_ix):
        sent_caption = np.asarray(self.captions[sent_ix]).astype('int64')
        if (sent_caption == 0).sum() > 0:
            print('ERROR: do not need END (0) token', sent_caption)
        num_words = len(sent_caption)
        x = np.zeros((MIN_WORDS_PER_SENTENCE, 1), dtype='int64')
        x_len = num_words
        if num_words <= MIN_WORDS_PER_SENTENCE:
            x[:num_words, 0] = sent_caption
        else:
            ix = list(np.arange(num_words))
            np.random.shuffle(ix)
            ix = ix[:MIN_WORDS_PER_SENTENCE]
            ix = np.sort(ix)
            x[:, 0] = sent_caption[ix]
            x_len = MIN_WORDS_PER_SENTENCE
        return x, x_len    

    def get_images(self, img_name):
        img_path = os.path.join(self.img_dir, img_name).replace("\\","/")        
        img = Image.open(img_path).convert('RGB')  
        if self.bounding_boxes_path is not None:
            bounding_box = self.bounding_boxes[img_name[:-4]]
            img = crop_image(img, bounding_box)
        if self.transform is not None:
            img = self.transform(img)
        ret = []
        ret.append(self.norm(img))
        return ret

    def __getitem__(self, idx):
        real_img_name = self.img_labels.iloc[idx, 1]
        rand_idx = randrange(len(self.img_labels))
        while rand_idx == idx:
            rand_idx = randrange(len(self.img_labels)) 
        wrong_img_name = self.img_labels.iloc[rand_idx, 1]	            

        real_image = self.get_images(real_img_name)
        wrong_image = self.get_images(wrong_img_name)

        sent_ix = random.randint(0, CUB_MAX_CAPTIONS_PER_IMAGE)
        new_sent_ix = idx * CUB_MAX_CAPTIONS_PER_IMAGE + sent_ix
        caps, cap_len = self.get_caption(new_sent_ix)

        return real_image, wrong_image, caps, cap_len, real_img_name
	
	
class COCODataset(Dataset):
    def __init__(self, img_dir=COCO_IMAGES_DIR, 
                        labels_file=COCO_TRAIN_LABELS_FILE, 
                        captions_dir=None, 
                        base_image_size=BASE_IMAGE_SIZE,
                        captions_pkl_path=COCO_CAPTIONS_PKL_SAVE_PATH,
                        bounding_boxes_path=None,
                        transform=None, 
                        target_transform=None,
                        log_file="coco_log.txt"):
        init_log_file(log_file)
        self.log_file = log_file
        self.labels_file = labels_file
        self.captions_dir = captions_dir
        self.img_dir = img_dir
        self.captions_pkl_path = captions_pkl_path
        self.bounding_boxes_path = bounding_boxes_path
        self.transform = transform
        self.target_transform = target_transform
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        self.image_size = []
        for i in range(CUB_BRANCH_NUM):
            self.image_size.append(base_image_size)
            base_image_size *= 2
        self.filenames,self.captions,self.idx_to_word,self.word_to_idx,self.num_words = self.load_text_data()         

    def __len__(self):
        return len(self.filenames)
    
    def load_filenames(self, filepath):
        if os.path.isfile(filepath):
            with open(filepath, 'rb') as f:
                filenames = pickle.load(f)
            log(self.log_file, 'Load filenames from: %s (%d)' % (filepath, len(filenames)))
        else:
            filenames = []
        return filenames    
    
    def load_captions(self):
        final_captions = []
        for i in range(len(self.filenames)):
            img_name = self.filenames[i]
            captions_file_name = img_name.replace(r'.jpg', '.txt')
            captions_path = os.path.join(self.captions_dir, captions_file_name)
            with open(captions_path) as file:
                captions = [line.rstrip() for line in file]
            captions = captions[:COCO_MAX_CAPTIONS_PER_IMAGE]
            for c in captions:
                c = c.replace("\ufffd\ufffd", " ")
                tokenizer = RegexpTokenizer(r'\w+')
                tokens = tokenizer.tokenize(c.lower())     
                tokens_new = []
                for t in tokens:
                    t = t.encode('ascii', 'ignore').decode('ascii')
                    if len(t) > 0:
                        tokens_new.append(t)
                final_captions.append(tokens_new)                           
        return final_captions
    
    def build_dictionary(self, captions):
        word_counts = defaultdict(float)
        for sent in captions:
            for word in sent:
                word_counts[word] += 1

        vocab = [w for w in word_counts if word_counts[w] >= 0]
        idx_to_word = {}
        idx_to_word[0] = '<end>'
        word_to_idx = {}
        word_to_idx['<end>'] = 0
        ix = 1
        for w in vocab:
            word_to_idx[w] = ix
            idx_to_word[ix] = w
            ix += 1

        captions_new = []
        for t in captions:
            rev = []
            for w in t:
                if w in word_to_idx:
                    rev.append(word_to_idx[w])
            captions_new.append(rev)
        return [captions_new, idx_to_word, word_to_idx, len(idx_to_word)]
    
    def load_text_data(self, split='train'):
        filenames = self.load_filenames(self.labels_file)
        captions_path = self.captions_pkl_path
        if not os.path.isfile(captions_path):
            train_captions = self.load_captions()

            train_captions, test_captions, ixtoword, wordtoix, n_words = \
                self.build_dictionary(train_captions, test_captions)
            with open(captions_path, 'wb') as f:
                pickle.dump([train_captions, test_captions,
                             ixtoword, wordtoix], f, protocol=2)
                print('Save to: ', captions_path)
        else:
            with open(captions_path, 'rb') as f:
                x = pickle.load(f)
                train_captions, test_captions = x[0], x[1]
                ixtoword, wordtoix = x[2], x[3]
                del x
                n_words = len(ixtoword)
                log(self.log_file, f"Load from: {captions_path}")
        if split == 'train':
            captions = train_captions
        else:  
            captions = test_captions
        return filenames, captions, ixtoword, wordtoix, n_words    
    
    def get_caption(self, sent_ix):
        sent_caption = np.asarray(self.captions[sent_ix]).astype('int64')
        if (sent_caption == 0).sum() > 0:
            print('ERROR: do not need END (0) token', sent_caption)
        num_words = len(sent_caption)
        x = np.zeros((MIN_WORDS_PER_SENTENCE, 1), dtype='int64')
        x_len = num_words
        if num_words <= MIN_WORDS_PER_SENTENCE:
            x[:num_words, 0] = sent_caption
        else:
            ix = list(np.arange(num_words))
            np.random.shuffle(ix)
            ix = ix[:MIN_WORDS_PER_SENTENCE]
            ix = np.sort(ix)
            x[:, 0] = sent_caption[ix]
            x_len = MIN_WORDS_PER_SENTENCE
        return x, x_len    

    def get_images(self, img_name):
        img_path = os.path.join(self.img_dir, img_name).replace("\\","/")        
        img_path += ".jpg"
        img = Image.open(img_path).convert('RGB')  
        if self.bounding_boxes_path is not None:
            bounding_box = self.bounding_boxes[img_name[:-4]]
            img = crop_image(img, bounding_box)
        if self.transform is not None:
            img = self.transform(img)
        ret = []
        ret.append(self.norm(img))
        return ret

    def __getitem__(self, idx):
        real_img_name = self.filenames[idx]         
        real_image = self.get_images(real_img_name)
        wrong_image = real_image
        sent_ix = random.randint(0, COCO_MAX_CAPTIONS_PER_IMAGE)
        new_sent_ix = idx * COCO_MAX_CAPTIONS_PER_IMAGE + sent_ix
        caps, cap_len = self.get_caption(new_sent_ix)

        return real_image, wrong_image, caps, cap_len, real_img_name


class ImageNetDataset(Dataset):
    def __init__(self, img_dir=IMAGENET_IMAGES_DIR, 
                        filenames_file=IMAGENET_FILENAMES_FILE,
                        captions_file=IMAGENET_CAPTIONS_FILE,
                        base_image_size=BASE_IMAGE_SIZE,
                        captions_pkl_path=IMAGENET_CAPTIONS_PKL_SAVE_PATH,
                        transform=None, 
                        target_transform=None,
                        log_file="imagenet_log.txt"):
        init_log_file(log_file)
        self.log_file = log_file
        self.captions_file = captions_file
        self.dirs_to_captions = pd.read_csv(captions_file, sep='=')
        self.filenames_file = filenames_file
        self.filenames = pd.read_csv(filenames_file, sep=' ')
        self.img_dir = img_dir
        self.captions_pkl_path = captions_pkl_path
        self.transform = transform
        self.target_transform = target_transform
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        self.image_size = []
        for i in range(IMAGENET_BRANCH_NUM):
            self.image_size.append(base_image_size)
            base_image_size *= 2
        self.caption_groups,self.idx_to_word,self.word_to_idx,self.num_words = self.load_text_data()        

    def __len__(self):
        return len(self.dirs_to_captions) * 1300  
    
    def load_captions(self):
        captions_grouped = dict()
        for i in range(len(self.dirs_to_captions)):
            dir_name = self.dirs_to_captions.iloc[i, 0]
            captions = self.dirs_to_captions.iloc[i, 1].split(", ")
            final_captions = []
            for c in captions:
                c = c.replace("\ufffd\ufffd", " ")
                tokenizer = RegexpTokenizer(r'\w+')
                tokens = tokenizer.tokenize(c.lower())     
                tokens_new = []
                for t in tokens:
                    t = t.encode('ascii', 'ignore').decode('ascii')
                    if len(t) > 0:
                        tokens_new.append(t)
                final_captions.append(tokens_new)                           
            captions_grouped[dir_name] = final_captions
        return captions_grouped
    
    def build_dictionary(self, caption_groups):
        word_counts = defaultdict(float)
        for captions in caption_groups:
            for sent in captions:
                for word in sent:
                    word_counts[word] += 1

        vocab = [w for w in word_counts if word_counts[w] >= 0]
        idx_to_word = {}
        idx_to_word[0] = '<end>'
        word_to_idx = {}
        word_to_idx['<end>'] = 0
        ix = 1
        for w in vocab:
            word_to_idx[w] = ix
            idx_to_word[ix] = w
            ix += 1

        caption_groups_new = []
        for captions in caption_groups:
            captions_new = []
            for t in captions:
                rev = []
                for w in t:
                    if w in word_to_idx:
                        rev.append(word_to_idx[w])
                captions_new.append(rev)
            caption_groups_new.append(captions_new)
        return [caption_groups_new, idx_to_word, word_to_idx, len(idx_to_word)]
    
    def replace_words_with_idxs(self, caption_groups, word_to_idx):
        caption_groups_new = dict()
        for dir,captions in caption_groups.items():
            captions_new = []
            for t in captions:
                rev = []
                for w in t:
                    if w in word_to_idx:
                        rev.append(word_to_idx[w])
                captions_new.append(rev)  
            caption_groups_new[dir] = captions_new
        return caption_groups_new

    def load_text_data(self):
        path = self.captions_pkl_path
        path = COCO_CAPTIONS_PKL_SAVE_PATH
        if not os.path.isfile(path):
            # nece se izvoditi
            caption_groups = self.load_captions()    
            caption_groups,idx_to_word,word_to_idx,num_words = self.build_dictionary(caption_groups)
            with open(path, 'wb') as f:
                pickle.dump([caption_groups, idx_to_word, word_to_idx, num_words], f, protocol=2)
                log(self.log_file, f"saved captions pickle to {path}")
        else:
            with open(path, 'rb') as f:
                pkl = pickle.load(f)
                _, _, ixtoword, wordtoix = pkl[0],pkl[1],pkl[2],pkl[3]
                caption_groups = self.load_captions()   
                caption_groups = self.replace_words_with_idxs(caption_groups, wordtoix)
                del pkl
                n_words = len(ixtoword)                
                log(self.log_file, f"loaded captions pickle from {path}")
        return caption_groups,ixtoword,wordtoix,n_words

    def get_caption(self, img_dir):
        captions = self.caption_groups[img_dir]
        caption_idx = random.randint(0, len(captions)-1)
        sent_caption = np.asarray(captions[caption_idx]).astype('int64')
        if (sent_caption == 0).sum() > 0:
            print('ERROR: do not need END (0) token', sent_caption)
        num_words = len(sent_caption)
        x = np.zeros((IMAGENET_MIN_WORDS_PER_SENTENCE, 1), dtype='int64')
        x_len = num_words
        if num_words <= IMAGENET_MIN_WORDS_PER_SENTENCE:
            x[:num_words, 0] = sent_caption
        else:
            ix = list(np.arange(num_words))
            np.random.shuffle(ix)
            ix = ix[:IMAGENET_MIN_WORDS_PER_SENTENCE]
            ix = np.sort(ix)
            x[:, 0] = sent_caption[ix]
            x_len = IMAGENET_MIN_WORDS_PER_SENTENCE
        return x, x_len    

    def get_images(self, img_name):
        img_path = os.path.join(self.img_dir, img_name).replace("\\","/")        
        img = Image.open(img_path).convert('RGB')  
        if self.transform is not None:
            img = self.transform(img)
        ret = []
        ret.append(self.norm(img))
        return ret

    def __getitem__(self, idx):
        real_img_name = self.filenames.iloc[idx, 1]
        real_image = self.get_images(real_img_name)
        wrong_image = real_image 

        img_dir = real_img_name.split('/')[0]
        caps, cap_len = self.get_caption(img_dir)

        return real_image, wrong_image, caps, cap_len, real_img_name  
  

# if __name__ == "__main__":
#     print("hello")

#     image_transform = transforms.Compose([
#         transforms.Resize(int(BASE_IMAGE_SIZE * 76 / 64)),
#         transforms.RandomCrop(BASE_IMAGE_SIZE),
#         transforms.RandomHorizontalFlip()])    

#     dataset = CUBDataset(transform=image_transform, 
#                           base_image_size=BASE_IMAGE_SIZE,
#                           bounding_boxes_path=CUB_BOUNDING_BOXES_FILE,
#                           captions_dir=CUB_CAPTIONS_DIR,
#                           img_dir=CUB_IMAGES_DIR,
#                           labels_file=CUB_LABELS_FILE)

#     dataloader = torch.utils.data.DataLoader(
#         dataset, batch_size=2, drop_last=True,
#         shuffle=False, num_workers=int(1))

#     ret = next(iter(dataloader))
#     real_image, wrong_image, caps, cap_len, real_img_name = ret

#     print(f"real_image.shape = {real_image[0].shape}")
#     print(f"wrong_image.shape = {wrong_image[0].shape}")
#     print(f"caps.shape = {caps.shape}")
#     print(f"caps = {caps}")
#     print(f"cap_len.shape = {cap_len.shape}")
#     print(f"cap_len = {cap_len}")
#     print(f"real_img_name = {real_img_name}")

#     words_text = []
#     for c in caps:
#         s = ""
#         for w in c:
#             s += dataset.idx_to_word[w.item()]
#             s += " "
#         words_text.append(s)

#     # print(dataset.bounding_boxes)
    
    
