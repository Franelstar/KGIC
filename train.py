# coding=utf-8
from __future__ import absolute_import, division, print_function

import logging
import argparse
import os
import random
import numpy as np
import pandas as pd

from datetime import timedelta
import time

import torch
import torch.distributed as dist

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from apex import amp
from apex.parallel import DistributedDataParallel as DDP

from models.modeling import VisionTransformer, CONFIGS
from utils.scheduler import WarmupLinearSchedule, WarmupCosineSchedule
from utils.data_utils import get_loader
from utils.dist_util import get_world_size

from gensim.models import Word2Vec


logger = logging.getLogger(__name__)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def simple_accuracy(preds, labels):
    return (preds == labels).mean()


def save_model(args, model):
    model_to_save = model.module if hasattr(model, 'module') else model
    model_checkpoint = os.path.join(args.output_dir, "%s_checkpoint.bin" % args.name)
    torch.save(model_to_save.state_dict(), model_checkpoint)
    logger.info("Saved model checkpoint to [DIR: %s]", args.output_dir)

def reduce_mean(tensor, nprocs):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt

def setup(args):
    # Prepare model
    config = CONFIGS[args.model_type]
    config.num_token = args.num_token
    
    if args.dataset == "VGD_1":
        num_classes=12
    elif args.dataset == "VGD_2":
        num_classes=48
    elif args.dataset == "SunIndoor":
        num_classes=78
    elif args.dataset== "SunOutdoor":
        num_classes=93
    elif args.dataset == "SunInOut":
        num_classes = 171
    elif args.dataset == "CUB":
        num_classes=200
    elif args.dataset == "car":
        num_classes=196
    elif args.dataset == 'air':
        num_classes = 100
    elif args.dataset == "Synthetic":
        num_classes = 8
    elif args.dataset == "coco11":
        num_classes = 11
    elif args.dataset == "coco24":
        num_classes = 24
    elif args.dataset == "coco48":
        num_classes = 48

    args.num_classes = num_classes

    model = VisionTransformer(config, args.img_size, zero_head=True, num_classes=num_classes, vis=True, smoothing_value=args.smoothing_value)
    model.load_from(np.load(args.pretrained_dir))
    model.to(args.device)
    num_params = count_parameters(model)

    logger.info("{}".format(config))
    logger.info("Training parameters %s", args)
    logger.info("Total Parameter: \t%2.1fM" % num_params)
    print(num_params)
    return args, model


def count_parameters(model):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params/1000000


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def valid(args, model, writer, test_loader, global_step):
    # Validation!
    eval_losses = AverageMeter()

    logger.info("***** Running Validation *****")
    logger.info("  Num steps = %d", len(test_loader))
    logger.info("  Batch size = %d", args.eval_batch_size)

    model.eval()
    all_preds, all_label = [], []
    epoch_iterator = tqdm(test_loader,
                          desc="Validating... (loss=X.X)",
                          bar_format="{l_bar}{r_bar}",
                          dynamic_ncols=True,
                          disable=args.local_rank not in [-1, 0])
    loss_fct = torch.nn.CrossEntropyLoss()
    for step, batch in enumerate(epoch_iterator):
        batch = tuple(t.to(args.device) for t in batch)
        x, emb, y = batch
        with torch.no_grad():
            logits, _ = model(x)

            eval_loss = loss_fct(logits, y)
            eval_losses.update(eval_loss.item())

            preds = torch.argmax(logits, dim=-1)

        if len(all_preds) == 0:
            all_preds.append(preds.detach().cpu().numpy())
            all_label.append(y.detach().cpu().numpy())
        else:
            all_preds[0] = np.append(
                all_preds[0], preds.detach().cpu().numpy(), axis=0
            )
            all_label[0] = np.append(
                all_label[0], y.detach().cpu().numpy(), axis=0
            )
        epoch_iterator.set_description("Validating... (loss=%2.5f)" % eval_losses.val)

    all_preds, all_label = all_preds[0], all_label[0]
    accuracy = simple_accuracy(all_preds, all_label)

    logger.info("\n")
    logger.info("Validation Results")
    logger.info("Global Steps: %d" % global_step)
    logger.info("Valid Loss: %2.5f" % eval_losses.avg)
    logger.info("Valid Accuracy: %2.5f" % accuracy)

    writer.add_scalar("test/accuracy", scalar_value=accuracy, global_step=global_step)
    return accuracy


def similarity(ent1, ent2):
    return torch.exp(-((ent1 - ent2).pow(2).sum().sqrt()))
    #return torch.exp(-((ent1 - ent2).pow(2).sum().sqrt())**2)


class CrossEntropyLoss(torch.nn.Module):
    """
    This criterion (`CrossEntropyLoss`) combines `LogSoftMax` and `NLLLoss` in one single class.
    
    NOTE: Computes per-element losses for a mini-batch (instead of the average loss over the entire mini-batch).
    """
    log_softmax = torch.nn.LogSoftmax()

    def __init__(self, class_weights=None):
        super().__init__()
        #self.class_weights = torch.autograd.Variable(torch.FloatTensor(class_weights).cuda())

    def forward(self, logits, target, weights):
        log_probabilities = self.log_softmax(logits)
        # NLLLoss(x, class) = -weights[class] * x[class]

        class_weights = torch.autograd.Variable(torch.FloatTensor(weights).cuda())
        #print(class_weights.size())
        #print(class_weights.index_select(-1, target))

        #print(mopoi)


        return -class_weights.index_select(-1, target) * log_probabilities.index_select(-1, target).diag()
        #return log_probabilities.index_select(-1, target).diag()


def train(args, model, alpha=1.0, plis=None):
    """ Train the model """
    if args.local_rank in [-1, 0]:
        os.makedirs(args.output_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=os.path.join("logs", args.name))
        
    best_step=0

    args.train_batch_size = args.train_batch_size // args.gradient_accumulation_steps

    # Prepare dataset
    train_loader, test_loader = get_loader(args, plis)

    # Prepare optimizer and scheduler
     
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=args.learning_rate,
                                momentum=0.9,
                                weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    cri = CrossEntropyLoss()
    '''
    # for hybrid
    optimizer = torch.optim.SGD([{'params':model.transformer.parameters(),'lr':args.learning_rate},
                                 {'params':model.head.parameters(),'lr':args.learning_rate}],
                                lr=args.learning_rate,momentum=0.9,weight_decay=args.weight_decay)
    '''
    
    t_total = args.num_steps
    if args.decay_type == "cosine":
        scheduler = WarmupCosineSchedule(optimizer, warmup_steps=args.warmup_steps, t_total=t_total)
    else:
        scheduler = WarmupLinearSchedule(optimizer, warmup_steps=args.warmup_steps, t_total=t_total)

    if args.fp16:
        model, optimizer = amp.initialize(models=model,
                                          optimizers=optimizer,
                                          opt_level=args.fp16_opt_level)
        amp._amp_state.loss_scalers[0]._loss_scale = 2**20

    # Distributed training
    if args.local_rank != -1:
        model = DDP(model, message_size=250000000, gradient_predivide_factor=get_world_size())

    # Train!
    start_time = time.time()
    logger.info("***** Running training *****")
    logger.info("  Total optimization steps = %d", args.num_steps)
    logger.info("  Instantaneous batch size per GPU = %d", args.train_batch_size)
    logger.info("  Total train batch size (w. parallel, distributed & accumulation) = %d",
                args.train_batch_size * args.gradient_accumulation_steps * (
                    torch.distributed.get_world_size() if args.local_rank != -1 else 1))
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)

    model.zero_grad()
    set_seed(args)  # Added here for reproducibility (even between python 2 and 3)
    losses = AverageMeter()
    losses_CE = AverageMeter()
    losses_K = AverageMeter()
    global_step, best_acc = 0, 0

    if args.dataset == 'CUB':
        model_emb = Word2Vec.load("../../Embedding/Node2vec/Node2vec_label_768/model.model")
    elif args.dataset == 'VGD_1':
        model_emb = Word2Vec.load("../../Embedding/Node2vec/Node2vec_label_768/model_d1.model")
    elif args.dataset == 'VGD_2':
        model_emb = Word2Vec.load("../../Embedding/Node2vec/Node2vec_label_768/model_d2.model")
    elif args.dataset == 'SunIndoor':
        model_emb = Word2Vec.load(f"../../Embedding/dataset/SUN/indoor/split_{str(plis)}/model_node2vec_split_{str(plis)}.model")
    elif args.dataset == 'SunOutdoor':
        model_emb = Word2Vec.load(f"../../Embedding/dataset/SUN/outdoor/split_{str(plis)}/model_node2vec_split_{str(plis)}.model")
    elif args.dataset == 'SunInOut':
        model_emb = Word2Vec.load(f"../../Embedding/dataset/SUN/indoor_outdoor/split_{str(plis)}/model_node2vec_split_{str(plis)}.model")
    elif args.dataset == 'coco11':
        model_emb = Word2Vec.load("/shared_scratch/fmbiaya/dataset_concept/coco@11/attributes/model.model")
    elif args.dataset == 'coco24':
        model_emb = Word2Vec.load("/shared_scratch/fmbiaya/dataset_concept/coco@24/attributes/model.model")
    elif args.dataset == 'coco48':
        model_emb = Word2Vec.load("/shared_scratch/fmbiaya/dataset_concept/coco@48/attributes/model.model")
    elif args.dataset == 'Synthetic':
        model_emb = Word2Vec.load("/shared_scratch/fmbiaya/dataset_concept/synthetic/attributes/model.model")
    
    emb = []
    if args.dataset == 'CUB':
        for i in range(args.num_classes):
            emb.append(model_emb.wv.get_vector(f'label_{i+1}').tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)
    if args.dataset == 'VGD_1' or args.dataset == 'VGD_2':
        for i in range(args.num_classes):
            emb.append(model_emb.wv.get_vector(f'label_{i}').tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)
    if args.dataset == 'SunIndoor':
        dataframe = pd.read_csv('../../dataset/SunIndoor/dataframe_indoor.csv')
        labels = []
        for n in np.array(list(dataframe.label.unique())):
            labels.append([n])
        labels = list(dataframe.label.unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(i).tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)
    if args.dataset == 'SunOutdoor':
        dataframe = pd.read_csv('../../dataset/SunOutdoor/dataframe_outdoor.csv')
        labels = []
        for n in np.array(list(dataframe.label.unique())):
            labels.append([n])
        labels = list(dataframe.label.unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(i).tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)
    if args.dataset == 'SunInOut':
        dataframe = pd.read_csv('../../dataset/SunInOut/dataframe_indoor_outdoor.csv')
        labels = []
        for n in np.array(list(dataframe.label.unique())):
            labels.append([n])
        labels = list(dataframe.label.unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(i).tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)

    if args.dataset == 'coco11':
        dataframe = pd.read_csv('/shared_scratch/fmbiaya/dataset_concept/coco@11/attributes/train.csv')
        labels = list(dataframe['class'].unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(f"label_{i}").tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)
    
    if args.dataset == 'coco24':
        dataframe = pd.read_csv('/shared_scratch/fmbiaya/dataset_concept/coco@24/attributes/train.csv')
        labels = list(dataframe['class'].unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(f"label_{i}").tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)

    if args.dataset == 'coco48':
        dataframe = pd.read_csv('/shared_scratch/fmbiaya/dataset_concept/coco@48/attributes/train.csv')
        labels = list(dataframe['class'].unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(f"label_{i}").tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)

    if args.dataset == 'Synthetic':
        dataframe = pd.read_csv('/shared_scratch/fmbiaya/dataset_concept/synthetic/attributes/train.csv')
        labels = list(dataframe['label'].unique())

        for i in labels:
            emb.append(model_emb.wv.get_vector(f"label_{i}").tolist())
        emb_class = np.array(emb)
        emb_class = torch.from_numpy(emb_class)
        emb_class = emb_class.to(args.device)

    while True:
        model.train()
        epoch_iterator = tqdm(train_loader,
                              desc="Training (X / X Steps) (loss=X.X)",
                              bar_format="{l_bar}{r_bar}",
                              dynamic_ncols=True,
                              disable=args.local_rank not in [-1, 0])
        all_preds, all_label = [], []
        criterion_mse = torch.nn.MSELoss(reduction='none')
        for step, batch in enumerate(epoch_iterator):
            batch = tuple(t.to(args.device) for t in batch)
            x, embed, y = batch
            
            emb_class = emb_class.to(args.device, dtype=x.dtype)

            logits, _ = model(x)

            loss_CE = criterion(logits.view(-1, args.num_classes), y.view(-1))

            ####################################
            # Knowledge Loss
            output = torch.softmax(logits, dim=0)
            one_hot = torch.nn.functional.one_hot(y, num_classes=args.num_classes).float()

            loss_mse = criterion_mse(output, one_hot)
            
            knowledge_loss = torch.zeros(logits.size()).to(args.device, dtype=x.dtype)
            #one_hot = targets.cpu()
            
            for i in range(logits.size(0)): # 8
                k = y[i] # True Label for ith image
                for j in range(args.num_classes): # 200
                    if k == j:
                        knowledge_loss[i][j] = 1 - similarity(embed[i], emb_class[k])
                    else:
                        knowledge_loss[i][j] = similarity(emb_class[j], emb_class[k])
            
            knowledge_loss = knowledge_loss.mul(loss_mse)
            loss_K = alpha * knowledge_loss.mean(axis=1).mean()
                
            ####################################

            loss = loss_CE + loss_K

            ####################################
            
            preds = torch.argmax(logits, dim=-1)

            if len(all_preds) == 0:
                all_preds.append(preds.detach().cpu().numpy())
                all_label.append(y.detach().cpu().numpy())
            else:
                all_preds[0] = np.append(
                    all_preds[0], preds.detach().cpu().numpy(), axis=0
                )
                all_label[0] = np.append(
                    all_label[0], y.detach().cpu().numpy(), axis=0
                )

            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps
            if args.fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()

            if (step + 1) % args.gradient_accumulation_steps == 0:
                losses.update(loss.item()*args.gradient_accumulation_steps)
                losses_CE.update(loss_CE.item()*args.gradient_accumulation_steps)
                losses_K.update(loss_K.item()*args.gradient_accumulation_steps)
                if args.fp16:
                    torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), args.max_grad_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                epoch_iterator.set_description(
                    "Training (%d / %d Steps) (loss_CE=%2.5f) (loss_K=%2.5f)" % (global_step, t_total, losses_CE.val, losses_K.val)
                )
                if args.local_rank in [-1, 0]:
                    writer.add_scalar("train/loss", scalar_value=losses.val, global_step=global_step)
                    writer.add_scalar("train/lr", scalar_value=scheduler.get_lr()[0], global_step=global_step)
                if global_step % args.eval_every == 0 and args.local_rank in [-1, 0]:
                    accuracy = valid(args, model, writer, test_loader, global_step)
                    if best_acc < accuracy:
                        save_model(args, model)
                        best_acc = accuracy
                        best_step = global_step
                    logger.info("best accuracy so far: %f" % best_acc)
                    logger.info("best accuracy in step: %f" % best_step)
                    model.train()

                if global_step % t_total == 0:
                    break
        all_preds, all_label = all_preds[0], all_label[0]
        accuracy = simple_accuracy(all_preds, all_label)
        accuracy = torch.tensor(accuracy).to(args.device)
        dist.barrier()
        train_accuracy = reduce_mean(accuracy, args.nprocs)
        train_accuracy = train_accuracy.detach().cpu().numpy()
        logger.info("train accuracy so far: %f" % train_accuracy)
        logger.info("best valid accuracy in step: %f" % best_step)
        losses.reset()
        if global_step % t_total == 0:
            break

    if args.local_rank in [-1, 0]:
        writer.close()
    end_time = time.time()
    logger.info("Best Accuracy: \t%f" % best_acc)
    logger.info("Total Training Time: \t%f" % ((end_time - start_time) / 3600))
    logger.info("End Training!")

    return best_acc, (end_time - start_time) / 3600


def main():
    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument("--name", required=True,
                        help="Name of this run. Used for monitoring.")
    parser.add_argument("--dataset", choices=["VGD_1", "VGD_2", "SunIndoor","SunOutdoor", "CUB", "SunInOut", "coco48", "coco24", "Synthetic", "coco11"], default="CUB",
                        help="Which downstream task.")
    parser.add_argument("--model_type", choices=["ViT-B_16", "ViT-B_32", "ViT-L_16",
                                                 "ViT-L_32", "ViT-H_14", "R50-ViT-B_16"],
                        default="ViT-B_16",
                        help="Which variant to use.")
    parser.add_argument("--pretrained_dir", type=str, default="checkpoint/ViT-B_16.npz",
                        help="Where to search for pretrained ViT models.")
    parser.add_argument("--output_dir", default="output", type=str,
                        help="The output directory where checkpoints will be written.")

    parser.add_argument("--img_size", default=448, type=int,
                        help="Resolution size")
    parser.add_argument("--resize_size", default=600, type=int,
                        help="Resolution size")
    parser.add_argument("--train_batch_size", default=16, type=int,
                        help="Total batch size for training.")
    parser.add_argument("--eval_batch_size", default=16, type=int,
                        help="Total batch size for eval.")
    parser.add_argument("--num_token", default=12, type=int,
                        help="the number of selected token in each layer, 12 for soy.loc, cotton and cub, 24 for dog.")
    parser.add_argument("--eval_every", default=500, type=int,
                        help="Run prediction on validation set every so many steps."
                             "Will always run one evaluation at the end of training.")

    parser.add_argument("--learning_rate", default=3e-2, type=float,
                        help="The initial learning rate for SGD.")
    parser.add_argument("--weight_decay", default=0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--num_steps", default=10000, type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--decay_type", choices=["cosine", "linear"], default="cosine",
                        help="How to decay the learning rate.")
    parser.add_argument("--warmup_steps", default=500, type=int,
                        help="Step of training to perform learning rate warmup for.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")

    parser.add_argument("--local-rank", type=int, default=-1,
                        help="local_rank for distributed training on gpus")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument('--fp16', action='store_true',
                        help="Whether to use 16-bit float precision instead of 32-bit")
    parser.add_argument('--fp16_opt_level', type=str, default='O2',
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
                             "See details at https://nvidia.github.io/apex/amp.html")
    parser.add_argument('--loss_scale', type=float, default=0,
                        help="Loss scaling to improve fp16 numeric stability. Only used when fp16 set to True.\n"
                             "0 (default value): dynamic loss scaling.\n"
                             "Positive power of 2: static loss scaling value.\n")
    parser.add_argument('--data_root', type=str, default='/shared_scratch/fmbiaya/dataset')
    parser.add_argument('--smoothing_value', type=float, default=0.0,
                        help="Label smoothing value\n")
    
    args = parser.parse_args()
    #args.data_root = '{}/{}'.format(args.data_root, args.dataset)
    if args.dataset == 'VGD_1' or args.dataset == 'VGD_2':
        args.data_root = '{}/VG/{}'.format(args.data_root, args.dataset)
    else:
        args.data_root = '{}/{}'.format(args.data_root, args.dataset)

    # Setup CUDA, GPU & distributed training
    if args.local_rank == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args.n_gpu = torch.cuda.device_count()
        torch.distributed.init_process_group(backend='nccl',
                                             timeout=timedelta(minutes=60))
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend='nccl',
                                             timeout=timedelta(minutes=60))
        args.n_gpu = 1
    args.device = device
    args.nprocs = torch.cuda.device_count()

    # Setup logging
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S',
                        level=logging.INFO if args.local_rank in [-1, 0] else logging.WARN)
    logger.warning("Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s" %
                   (args.local_rank, args.device, args.n_gpu, bool(args.local_rank != -1), args.fp16))

    # Set seed
    set_seed(args)

    # Model & Tokenizer Setup
    #args, model = setup(args)

    # Training
    #train(args, model)

    if args.dataset == 'CUB':
        result = []

        args, model = setup(args)
        # Training
        r, _ = train(args, model, alpha=1.0)
        print(r)
        """
        # Model & Tokenizer Setup
        args, model = setup(args)
        # Training
        r, _ = train(args, model)"""
    else:
        result = {'0.0' : [], '0.1': [], '0.5': [], '1.0': [], '1.5': [], '2.0': [], '2.5': [], '3.0': [], '3.5': [], '4.0': []}
        for i in range(1, 2):
            for j in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
                # Model & Tokenizer Setup
                args, model = setup(args)
                # Training
                best_acc, _ = train(args, model, alpha=j, plis=i)
                result[str(j)].append(best_acc)
                print()
                print()
                print('-----------------------------------------------------------------------------------')
                print(result)
                print('-----------------------------------------------------------------------------------')
                print()
                print()
        print('-----------------------------------------------------------------------------------')
        print(result)
        print('-----------------------------------------------------------------------------------')


if __name__ == "__main__":
    main()
