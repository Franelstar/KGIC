import os
import json
from os.path import join

import numpy as np
import scipy
from scipy import io
import scipy.misc
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import imageio
from gensim.models import Word2Vec
import pickle

import torch
from torch.utils.data import Dataset
from torchvision.datasets import VisionDataset
from torchvision.datasets.folder import default_loader
from torchvision.datasets.utils import download_url, list_dir, check_integrity, extract_archive, verify_str_arg

class CUB():
    def __init__(self, root, is_train=True, data_len=None, transform=None):
        self.model_emb = Word2Vec.load("../../Embedding/Node2vec/Node2vec_label_768/model_d1.model")
        images = pd.read_csv(os.path.join(root, 'images.txt'), sep=" ", header=None, names=["image_id", "image_path"])
        image_class_labels = pd.read_csv(os.path.join(root, 'image_class_labels.txt'), sep=" ", header=None, names=["image_id", "label_id"])
        train_test_split_ = pd.read_csv(os.path.join(root, 'train_test_split.txt'), sep=" ", header=None, names=["image_id", "is_training_image"])
        self.images = pd.concat([images, train_test_split_['is_training_image'], image_class_labels['label_id']], axis=1)

        self.root = root
        self.is_train = is_train
        self.transform = transform
        img_txt_file = open(os.path.join(self.root, 'images.txt'))
        label_txt_file = open(os.path.join(self.root, 'image_class_labels.txt'))
        train_val_file = open(os.path.join(self.root, 'train_test_split.txt'))
        img_name_list = []
        for line in img_txt_file:
            img_name_list.append(line[:-1].split(' ')[-1])
        label_list = []
        for line in label_txt_file:
            label_list.append(int(line[:-1].split(' ')[-1]) - 1)
        train_test_list = []
        for line in train_val_file:
            train_test_list.append(int(line[:-1].split(' ')[-1]))
        train_file_list = [x for i, x in zip(train_test_list, img_name_list) if i]
        test_file_list = [x for i, x in zip(train_test_list, img_name_list) if not i]
        if self.is_train:
            self.train_img = [imageio.imread(os.path.join(self.root, 'images', train_file)) for train_file in
                              train_file_list[:data_len]]
            self.train_label = [x for i, x in zip(train_test_list, label_list) if i][:data_len]
            self.train_imgname = [x for x in train_file_list[:data_len]]
        if not self.is_train:
            self.test_img = [imageio.imread(os.path.join(self.root, 'images', test_file)) for test_file in
                             test_file_list[:data_len]]
            self.test_label = [x for i, x in zip(train_test_list, label_list) if not i][:data_len]
            self.test_imgname = [x for x in test_file_list[:data_len]]
    def __getitem__(self, index):
        if self.is_train:
            img, target, imgname = self.train_img[index], self.train_label[index], self.train_imgname[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
            id_image = self.images[self.images['image_path'] == self.train_imgname[index]]['image_id'].values[0]
            emb = self.model_emb.wv.get_vector(f'image_{int(id_image)}')
            emb = np.array(emb.tolist())
        else:
            img, target, imgname = self.test_img[index], self.test_label[index], self.test_imgname[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
            emb = np.zeros(768)
        
        return img, emb, target

    def __len__(self):
        if self.is_train:
            return len(self.train_label)
        else:
            return len(self.test_label)


class GV_D1():
    def __init__(self, args, is_train=True, transform=None, split=0):
        self.model_emb = Word2Vec.load("../../Node2vec/Node2vec_label_768/model_d1.model")

        self.image_id, self.image_path, self.label_id  = load_vg_d1(args, is_train, split)

        self.transform = transform
        self.is_train = is_train

        self.num_class = 12

    def __getitem__(self, index):
        img = imageio.imread(os.path.join('../../', self.image_path[index]))
        if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
        img = Image.fromarray(img, mode='RGB')
        #   target = tf.keras.utils.to_categorical(self.label_id[index], self.num_class)
        target = self.label_id[index]
        
        if self.is_train:
            emb = self.model_emb.wv.get_vector(f'image_{int(self.image_id[index])}')
            emb = np.array(emb.tolist())
        else:
            emb = np.zeros(128)

        if self.transform is not None:
            img = self.transform(img)
        
        return img, emb, target

    def __len__(self):
        return len(self.image_id)


class GV_D2():
    def __init__(self, args, is_train=True, transform=None, split=0):
        self.model_emb = Word2Vec.load("../../Node2vec/Node2vec_label_768/model_d2.model")

        self.image_id, self.image_path, self.label_id  = load_vg_d1(args, is_train, split)

        self.transform = transform
        self.is_train = is_train

        self.num_class = 48

    def __getitem__(self, index):
        img = imageio.imread(os.path.join('../../', self.image_path[index]))
        if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
        img = Image.fromarray(img, mode='RGB')
        #target = tf.keras.utils.to_categorical(self.label_id[index], self.num_class)
        target = self.label_id[index]
        
        if self.is_train:
            emb = self.model_emb.wv.get_vector(f'image_{int(self.image_id[index])}')
            emb = np.array(emb.tolist())
        else:
            emb = np.zeros(128)

        if self.transform is not None:
            img = self.transform(img)

        return img, emb, target

    def __len__(self):
        return len(self.image_id)


class SunIndoor(Dataset):

    base_folder = '../../dataset/SUN/images'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data = pd.read_csv(os.path.join(dataset_path, 'dataframe_indoor.csv'))
        self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(dataset_path, f'split_{split}', f'model_node2vec_split_{split}.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_train]
        self.train_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(data[data.number == index_df].values.tolist()[0][0])) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_val]
        self.test_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target
        
        
class SunOutdoor(Dataset):

    base_folder = '../../dataset/SUN/images'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data = pd.read_csv(os.path.join(dataset_path, 'dataframe_outdoor.csv'))
        self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(dataset_path, f'split_{split}', f'model_node2vec_split_{split}.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_train]
        self.train_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(data[data.number == index_df].values.tolist()[0][0])) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_val]
        self.test_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target
        
        
class SunInOut(Dataset):

    base_folder = '../../dataset/SUN/images'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data = pd.read_csv(os.path.join(dataset_path, 'dataframe_indoor_outdoor.csv'))
        self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(dataset_path, f'split_{split}', f'model_node2vec_split_{split}.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_train]
        self.train_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(data[data.number == index_df].values.tolist()[0][0])) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, data[data.number == index_df].values.tolist()[0][1])) for index_df in self.indices_val]
        self.test_label = [data[data.number == index_df].values.tolist()[0][2] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target 
    

class COCO11(Dataset):
    
    #base_folder = '../../dataset/SUN/images'
    base_folder = '/shared_scratch/fmbiaya/dataset_concept/coco@11'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data_train = pd.read_csv(os.path.join(self.base_folder, 'attributes/train.csv'))
        data_test = pd.read_csv(os.path.join(self.base_folder, 'attributes/test.csv'))
        data = pd.concat([data_train, data_test], axis=0)
        self.indices_train = data_train['id'].values
        self.indices_val = data_test['id'].values
        #self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        #self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(self.base_folder, 'attributes/model.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, 'images/train', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_train]
        self.train_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(index_df)) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, 'images/test', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_val]
        self.test_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target
    

class COCO24(Dataset):
    
    #base_folder = '../../dataset/SUN/images'
    base_folder = '/shared_scratch/fmbiaya/dataset_concept/coco@24'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data_train = pd.read_csv(os.path.join(self.base_folder, 'attributes/train.csv'))
        data_test = pd.read_csv(os.path.join(self.base_folder, 'attributes/test.csv'))
        data = pd.concat([data_train, data_test], axis=0)
        self.indices_train = data_train['id'].values
        self.indices_val = data_test['id'].values
        #self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        #self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(self.base_folder, 'attributes/model.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, 'images/train', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_train]
        self.train_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(index_df)) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, 'images/test', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_val]
        self.test_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target
    

class COCO48(Dataset):
    
    #base_folder = '../../dataset/SUN/images'
    base_folder = '/shared_scratch/fmbiaya/dataset_concept/coco@48'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data_train = pd.read_csv(os.path.join(self.base_folder, 'attributes/train.csv'))
        data_test = pd.read_csv(os.path.join(self.base_folder, 'attributes/test.csv'))
        data = pd.concat([data_train, data_test], axis=0)
        self.indices_train = data_train['id'].values
        self.indices_val = data_test['id'].values
        #self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        #self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(self.base_folder, 'attributes/model.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, 'images/train', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_train]
        self.train_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(index_df)) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, 'images/test', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_val]
        self.test_label = [data[data.id == index_df]['class'].values[0] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target



class Synthetic(Dataset):
    
    #base_folder = '../../dataset/SUN/images'
    base_folder = '/shared_scratch/fmbiaya/dataset_concept/synthetic'

    def __init__(self, root, train=True, transform=None, split=None):
        dataset_path = os.path.join(root)
        self.root = root
        self.loader = default_loader
        self.train = train
        self.transform = transform
        self.split = split
        
        data_train = pd.read_csv(os.path.join(self.base_folder, 'attributes/train.csv'))
        data_test = pd.read_csv(os.path.join(self.base_folder, 'attributes/test.csv'))
        data = pd.concat([data_train, data_test], axis=0)
        self.indices_train = data_train['id'].values
        self.indices_val = data_test['id'].values
        #self.indices_train = np.load(os.path.join(dataset_path, f'split_{self.split}', 'train.npy'))
        #self.indices_val = np.load(os.path.join(dataset_path, f'split_{self.split}', 'test.npy'))
        model_emb = Word2Vec.load(os.path.join(self.base_folder, 'attributes/model.model'))
        
        self.train_img = [imageio.imread(os.path.join(self.base_folder, 'images/train', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_train]
        self.train_label = [data[data.id == index_df]['label'].values[0] for index_df in self.indices_train]
        self.train_embed = [model_emb.wv.get_vector('image_{}'.format(index_df)) for index_df in self.indices_train]
        self.test_img = [imageio.imread(os.path.join(self.base_folder, 'images/test', data[data.id == index_df]['path'].values[0])) for index_df in self.indices_val]
        self.test_label = [data[data.id == index_df]['label'].values[0] for index_df in self.indices_val]
        self.test_embed = [0 for index_df in self.indices_val]
        
        # index class names
        classes = np.unique(self.train_label)
        self.class_to_idx = {classes[i]: i for i in range(len(classes))}

    def __len__(self):
        if self.train:
            return len(self.indices_train)
        else:
            return len(self.indices_val)

    def __getitem__(self, index):
    
        if self.train:

            img, target, embed = self.train_img[index], self.class_to_idx[self.train_label[index]], self.train_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)
        else:
            img, target, embed = self.test_img[index], self.class_to_idx[self.test_label[index]], self.test_embed[index]
            if len(img.shape) == 2:
                img = np.stack([img] * 3, 2)
            img = Image.fromarray(img, mode='RGB')
            if self.transform is not None:
                img = self.transform(img)

        return img, embed, target


def load(args):
    images = pd.read_csv(CONFIGS[args.dataset]['dataset_dir'] + 'images.txt', sep=" ", header=None, names=["image_id", "image_path"])
    image_class_labels = pd.read_csv(CONFIGS[args.dataset]['dataset_dir'] + 'image_class_labels.txt', sep=" ", header=None, names=["image_id", "label_id"])
    train_test_split_ = pd.read_csv(CONFIGS[args.dataset]['dataset_dir'] + 'train_test_split.txt', sep=" ", header=None, names=["image_id", "is_training_image"])
    images = pd.concat([images, train_test_split_['is_training_image'], image_class_labels['label_id']], axis=1)

    images_train = images[images['is_training_image'] == 1].reset_index(drop=True)
    images_test = images[images['is_training_image'] == 0].reset_index(drop=True)

    return images_train, images_test


def load_vg_d1(args, is_train, split):
    data = pickle.load(open(os.path.join(args.data_root, 'attributes.pkl'), 'rb'))

    test = pickle.load(open(os.path.join(args.data_root, 'train_test.pkl'), 'rb'))

    image_id_train = [x for x in list(data.keys()) if x not in test[split]]
    image_id_test = [x for x in list(data.keys()) if x in test[split]]

    image_path_train = [data[x]['path'] for x in list(data.keys()) if x not in test[split]]
    image_path_test = [data[x]['path'] for x in list(data.keys()) if x in test[split]]

    label_id_train = [data[x]['label'] for x in list(data.keys()) if x not in test[split]]
    label_id_test = [data[x]['label'] for x in list(data.keys()) if x in test[split]]

    if is_train:
        return np.array(image_id_train), np.array(image_path_train), np.array(label_id_train)

    return np.array(image_id_test), np.array(image_path_test), np.array(label_id_test)