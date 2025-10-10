import logging
from PIL import Image
import os

import torch

from torchvision import transforms
from torch.utils.data import DataLoader, RandomSampler, DistributedSampler, SequentialSampler

from .dataset import CUB, GV_D1, GV_D2, SunIndoor, SunOutdoor, SunInOut, COCO11, COCO24, COCO48, Synthetic
from .autoaugment import AutoAugImageNetPolicy

logger = logging.getLogger(__name__)


def get_loader(args, split=None):
    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()

    train_transform=transforms.Compose([transforms.Resize((args.resize_size, args.resize_size),Image.BILINEAR),
                                transforms.RandomCrop((args.img_size, args.img_size)),
                                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4), # my add
                                transforms.RandomHorizontalFlip(),
                                
                                transforms.ToTensor(),
                                #transforms.Normalize([0.8416, 0.867, 0.8233], [0.2852, 0.246, 0.3262])])
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                                        ])
    test_transform=transforms.Compose([transforms.Resize((args.resize_size, args.resize_size), Image.BILINEAR),
                                transforms.CenterCrop((args.img_size, args.img_size)),
                                #transforms.Resize((args.img_size, args.img_size)),
                                transforms.ToTensor(),
                                #transforms.Normalize([0.8416, 0.867, 0.8233], [0.2852, 0.246, 0.3262])])
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        
    if args.dataset == 'CUB':
        trainset = CUB(root=args.data_root, is_train=True, transform=train_transform)
        testset = CUB(root=args.data_root, is_train=False, transform = test_transform)
    
    if args.dataset == 'VGD_1':
        trainset = GV_D1(args, is_train=True, transform=train_transform, split=split)
        testset = GV_D1(args, is_train=False, transform = test_transform, split=split)

    if args.dataset == 'VGD_2':
        trainset = GV_D2(args, is_train=True, transform=train_transform, split=split)
        testset = GV_D2(args, is_train=False, transform = test_transform, split=split)

    if args.dataset == 'SunIndoor':
        trainset = SunIndoor(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = SunIndoor(root=args.data_root, train=False, transform=test_transform, split=split)

    if args.dataset == 'SunOutdoor':
        trainset = SunOutdoor(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = SunOutdoor(root=args.data_root, train=False, transform=test_transform, split=split)

    if args.dataset == 'SunInOut':
        trainset = SunInOut(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = SunInOut(root=args.data_root, train=False, transform=test_transform, split=split)
    
    if args.dataset == 'coco11':
        trainset = COCO11(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = COCO11(root=args.data_root, train=False, transform=test_transform, split=split)
    if args.dataset == 'coco24':
        trainset = COCO24(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = COCO24(root=args.data_root, train=False, transform=test_transform, split=split)
    if args.dataset == 'coco48':
        trainset = COCO48(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = COCO48(root=args.data_root, train=False, transform=test_transform, split=split)
    if args.dataset == 'Synthetic':
        trainset = Synthetic(root=args.data_root, train=True, transform=train_transform, split=split)
        testset = Synthetic(root=args.data_root, train=False, transform=test_transform, split=split)

    if args.local_rank == 0:
        torch.distributed.barrier()

    train_sampler = RandomSampler(trainset) if args.local_rank == -1 else DistributedSampler(trainset)
    test_sampler = SequentialSampler(testset) if args.local_rank == -1 else DistributedSampler(testset)
    train_loader = DataLoader(trainset,
                              sampler=train_sampler,
                              batch_size=args.train_batch_size,
                              num_workers=4,
                              drop_last=True,
                              pin_memory=True)
    test_loader = DataLoader(testset,
                             sampler=test_sampler,
                             batch_size=args.eval_batch_size,
                             num_workers=4,
                             pin_memory=True) if testset is not None else None

    return train_loader, test_loader
