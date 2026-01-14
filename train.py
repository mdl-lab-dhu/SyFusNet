import numpy as np
from torch.utils.data import DataLoader
import argparse
import os
from collections import OrderedDict
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm
import random
import cv2
from visdom import Visdom
import time

from dataloader.plgcDataset import HsiRGBDataset
from utils.losses import *
from utils.metrics import *
from utils.utils import set_seed, save_predict_map, cal_test_metrics, cal_seg_metric
from framework.model_v2 import MyModel

criterion = {
        'dice_loss': BinaryDiceLoss(),
        'hd_loss': HDLoss(),
        'lovasz_softmax': LovaszSoftmax(),
        'sobel_loss': SobelLoss()
    }


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='results/res_SyFusNet/plgc/model-v2-6')
    parser.add_argument('--epochs', default=100, type=int, metavar='N')
    parser.add_argument('--batch_size', default=8, type=int, metavar='N')
    parser.add_argument('--num_workers', default=1, type=int, metavar='N')

    # training
    parser.add_argument('--model', default='MyModel')
    parser.add_argument('--w1', default=2, type=int, help='For fusion')
    parser.add_argument('--w2', default=1, type=int, help='For hsi')
    parser.add_argument('--w3', default=1.5, type=int, help='For rgb')
    parser.add_argument('--lr', '--learning_rate', default=3e-4, type=float, help='initial learning rate')
    parser.add_argument('--milestones', default='10,20,30', type=str)
    parser.add_argument('--gamma', default=0.5, type=float)
    parser.add_argument('--early_stopping_patience', default=5, type=int, metavar='N')
    parser.add_argument('--resume', default=False, type=bool)
    parser.add_argument('--checkpoint_path', default='results/res_SyFusNet/plgc/fusion_attention/tgrs-hsi/model.pkl')

    # dataset
    parser.add_argument('--hsi_train', default=r'E:\Assignment\Datasets\PLGC\train\hyper\images')
    parser.add_argument('--hsi_val', default=r'E:\Assignment\Datasets\PLGC\val\hyper\images')
    parser.add_argument('--hsi_test', default=r'E:\Assignment\Datasets\PLGC\test\hyper\images')
    parser.add_argument('--mask_train', default=r'E:\Assignment\Datasets\PLGC\train\hyper\masks')
    parser.add_argument('--mask_val', default=r'E:\Assignment\Datasets\PLGC\val\hyper\masks')
    parser.add_argument('--mask_test', default=r'E:\Assignment\Datasets\PLGC\test\hyper\masks')
    parser.add_argument('--rgb_train', default=r'E:\Assignment\Datasets\PLGC\train\digi\images')
    parser.add_argument('--rgb_val', default=r'E:\Assignment\Datasets\PLGC\val\digi\images')
    parser.add_argument('--rgb_test', default=r'E:\Assignment\Datasets\PLGC\test\digi\images')
    parser.add_argument('--rgb_aligned', default=r'E:\Assignment\Datasets\PLGC\color_stitch')
    parser.add_argument('--filename_root', default=r'dataloader\plgc_txt')

    config = parser.parse_args()
    return config


def main(config, train_ids, val_ids):
    os.makedirs('%s' % config['name'], exist_ok=True)
    with open('%s/config.yml' % config['name'], 'w') as f:
        yaml.dump(config, f)
    cudnn.benchmark = True
    window = Visdom()
    windows = ['loss', 'Hsi loss', 'Rgb loss', 'Hsi dice', 'Rgb dice', 'Fuse dice']
    for i in range(len(windows)):
        win = windows[i]
        window.line([[0., 0.]], [0.], win=win, opts=dict(title=win, legend=['train', 'val']))

    # create model
    model = MyModel(1, 3, 16, 2, True, num_groups=config["batch_size"]).cuda()
    if config['resume']:
        checkpoint = torch.load(config['checkpoint_path'])
        model.load_state_dict(checkpoint)

    # define optimizer & scheduler
    params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(params, lr=config['lr'])
    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')], gamma=config['gamma'])

    # load data
    train_dataset = HsiRGBDataset(img_ids=train_ids, hsi_dir=config['hsi_train'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_train'])
    val_dataset = HsiRGBDataset(img_ids=val_ids, hsi_dir=config['hsi_val'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_val'])
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"], drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], drop_last=False)

    # train model
    best_dice, early_stop_cnt = 0, 0
    for epoch in range(config['epochs'] + 1):
        train_log = train(train_loader, epoch, model, optimizer, config["w1"], config["w2"], config["w3"])
        val_log = validate(val_loader, epoch, model, config["w1"], config["w2"], config["w3"])
        scheduler.step()

        if val_log['fuse_dice'] > best_dice:
            best_dice = val_log['fuse_dice']
            early_stop_cnt = 0
            tqdm.write("save model ...\n")
            torch.save(model.state_dict(), '%s/model.pkl' % config['name'])
            torch.save(model, '%s/best_model.pth' % config['name'])
        else:
            early_stop_cnt += 1
            if config['early_stopping_patience'] >= 0 and early_stop_cnt >= config['early_stopping_patience']:
                print(f"Early stopping triggered after epoch {epoch}.")
                break


def train(train_loader, epoch, model, optimizer, w1, w2, w3):
    train_loss = AverageMeter()
    hsi_loss, rgb_loss, fuse_loss = AverageMeter(), AverageMeter(), AverageMeter()
    hsi_dice, rgb_dice, fuse_dice = AverageMeter(), AverageMeter(), AverageMeter()

    model.train()
    tbar = tqdm(total=len(train_loader), ncols=100, position=0, leave=True)
    for i, (hsi, rgb, label, edges, fname) in enumerate(train_loader):
        hsi, rgb, label, edges = hsi.cuda(), rgb.cuda(), label.cuda(), edges.cuda()  # hsi: [B,1,C,H,W]   rgb: [B,C,H,W]   label: [B,H,W]
        o1, o2, o3 = model(hsi, rgb)  # [B,2,H,W] * 3
        hsi_ls = criterion['hd_loss'](o1, label)
        rgb_ls = criterion['dice_loss'](o2, label) + criterion['sobel_loss'](o2, edges)
        fuse_ls = criterion['dice_loss'](o3, label)
        loss = w1 * fuse_ls + w2 * hsi_ls + w3 * rgb_ls
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss.update(loss.item(), label.shape[0])
        hsi_loss.update(hsi_ls.item(), label.shape[0])
        rgb_loss.update(rgb_ls.item(), label.shape[0])
        fuse_loss.update(fuse_ls.item(), label.shape[0])
        cal_seg_metric(o1, label, hsi_dice)
        cal_seg_metric(o2, label, rgb_dice)
        cal_seg_metric(o3, label, fuse_dice)

        descrip = 'T ({}) | loss {:.4f} |'.format(epoch, train_loss.average())
        tbar.set_description(descrip)
        tbar.update()
    tbar.close()
    return OrderedDict([('loss', train_loss.average()),
                        ('hsi_loss', hsi_loss.average()),
                        ('rgb_loss', rgb_loss.average()),
                        ('hsi_dice', hsi_dice.average()),
                        ('rgb_dice', rgb_dice.average()),
                        ('fuse_dice', fuse_dice.average())
                        ])


def validate(val_loader, epoch, model, w1, w2, w3):
    val_loss = AverageMeter()
    hsi_loss, rgb_loss, fuse_loss = AverageMeter(), AverageMeter(), AverageMeter()
    hsi_dice, rgb_dice, fuse_dice = AverageMeter(), AverageMeter(), AverageMeter()

    model.eval()
    with torch.no_grad():
        tbar = tqdm(total=len(val_loader), ncols=100, position=0, leave=True)
        for i, (hsi, rgb, label, edges, fname) in enumerate(val_loader):
            hsi, rgb, label, edges = hsi.cuda(), rgb.cuda(), label.cuda(), edges.cuda()  # hsi: [B,1,C,H,W]   rgb: [B,C,H,W]   label: [B,H,W]

            o1, o2, o3 = model(hsi, rgb)  # [B,2,H,W] * 3
            hsi_ls = criterion['hd_loss'](o1, label)
            rgb_ls = criterion['dice_loss'](o2, label) + criterion['sobel_loss'](o2, edges)
            fuse_ls = criterion['dice_loss'](o3, label)
            loss = w1 * fuse_ls + w2 * hsi_ls + w3 * rgb_ls

            val_loss.update(loss.item(), label.shape[0])
            hsi_loss.update(hsi_ls.item(), label.shape[0])
            rgb_loss.update(rgb_ls.item(), label.shape[0])
            fuse_loss.update(fuse_ls.item(), label.shape[0])
            cal_seg_metric(o1, label, hsi_dice)
            cal_seg_metric(o2, label, rgb_dice)
            cal_seg_metric(o3, label, fuse_dice)

            descrip = 'EVAL ({}) | loss {:.4f} |'.format(epoch, val_loss.average())
            tbar.set_description(descrip)
            tbar.update()

    tbar.close()
    return OrderedDict([('loss', val_loss.average()),
                        ('hsi_loss', hsi_loss.average()),
                        ('rgb_loss', rgb_loss.average()),
                        ('hsi_dice', hsi_dice.average()),
                        ('rgb_dice', rgb_dice.average()),
                        ('fuse_dice', fuse_dice.average())
                        ])


def test_model(config, test_ids):
    # load data
    test_dataset = HsiRGBDataset(img_ids=test_ids, hsi_dir=config['hsi_test'], rgb_dir=config["rgb_aligned"], mask_dir=config['mask_test'])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"], drop_last=True)

    # load model
    model = torch.load('%s/best_model.pth' % config['name'])

    # test model on test set
    test_loss = AverageMeter()
    labels, outs = [], []
    model.eval()
    with torch.no_grad():
        tbar = tqdm(total=len(test_loader), ncols=100, position=0, leave=True)
        for i, (hsi, rgb, label, edges, fname) in enumerate(test_loader):
            hsi, rgb, label, edges = hsi.cuda(), rgb.cuda(), label.cuda(), edges.cuda()  # hsi: [B,1,C,H,W]   rgb: [B,C,H,W]   label: [B,H,W]
            o1, o2, o3 = model(hsi, rgb)
            hsi_ls = criterion['hd_loss'](o1, label)
            rgb_ls = criterion['dice_loss'](o2, label) + criterion['sobel_loss'](o2, label)
            fuse_ls = criterion['dice_loss'](o3, label)
            loss = 2 * fuse_ls + 1 * hsi_ls + 1.5 * rgb_ls
            test_loss.update(loss.item(), label.shape[0])
            # save_predict_map(o3, label, fname, folder='{}/predict_map'.format(config['name']))
            outs.extend(o3.cpu().detach().numpy())
            labels.extend(label.cpu().detach().numpy())

            tbar.set_description('TEST | loss {:.4f} |'.format(test_loss.average()))
            tbar.update()
        tbar.close()
    cal_test_metrics(np.array(outs), np.array(labels))


if __name__ == '__main__':
    set_seed(2024)
    config = vars(parse_args())

    data_ids = {"train": [], "val": [], "test": []}
    for item in ["train", "val", "test"]:
        path = os.path.join(config["filename_root"], item + ".txt")
        with open(path, 'r', encoding='UTF-8') as f:
            data_ids[item] = f.readlines()
        f.close()
    print(len(data_ids["train"]), "train images:", data_ids["train"])
    print(len(data_ids["val"]), "val images:", data_ids["val"])
    print(len(data_ids["test"]), "test images:", data_ids["test"])

    # main(config, train_ids=[p.split('.')[0] for p in data_ids["train"]], val_ids=[p.split('.')[0] for p in data_ids["val"]])

    test_model(config, test_ids=[p.split('.')[0] for p in data_ids["test"]])
