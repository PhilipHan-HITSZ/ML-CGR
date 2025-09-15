import argparse
import math
import os
import random
import shutil
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import load_seg
import logging
import FocalDiceLoss
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.autograd import Variable
from torch.autograd import grad
import segmentation_models_pytorch as smp
import GSLFuisionModel

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default = 30

                    , type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=20, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('-p', '--print-freq', default=20, type=int,
                    metavar='N', help='print frequency for train (default: 20)')
parser.add_argument('-p-val', '--print-freq-val', default=5, type=int,
                    metavar='N', help='print frequency for val (default: 20)')
parser.add_argument('--resume', default='None',
                    type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--seed', default=0, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--input-shape', default=(15, 15),
                    help='size of the input image patch')
parser.add_argument('--aug', default=False,
                    help='use augment or not for inputs')
parser.add_argument('--need-val', default=True,
                    help='use validation or not during training')
# used for adam optimization
parser.add_argument('--use-adam', default=True,
                    help='use adam for training')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                    metavar='LR', help='initial learning rate of adam', dest='lr')
# used for sgd
parser.add_argument('--lr-sgd', '--learning-rate-sgd', default=0.001, type=float,
                    metavar='LR', help='initial learning rate of sgd', dest='lr')
parser.add_argument('--schedule', default=[100, 150], nargs='*', type=int,
                    help='learning rate schedule (when to drop lr by 10x)')
parser.add_argument('--cos', default=False,
                    help='use cosine lr schedule')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum of SGD solver')
parser.add_argument('--wd', '--weight-decay', default=0, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')

parser.add_argument('--learner_layers', default=2, type=int,
                    help='Number of learner layers')
parser.add_argument('--gcn_layers', default=3, type=int,
                    help='Number of GCN layers')
parser.add_argument('--k', default=128, type=int,
                    help='Value of k')
parser.add_argument('--nonlinear_idx', default=0, type=int,
                    help='Nonlinear index')
parser.add_argument('--dropedge', default=0.2, type=float,
                    help='Dropedge rate')
parser.add_argument('--sparse', action='store_true',
                    help='Enable sparse mode')
parser.add_argument('--activation', default='relu', type=str,
                    help='Activation function')
parser.add_argument('--hidden_dim', default=256, type=int,
                    help='Hidden dimension')
parser.add_argument('--emb_dim', default=64, type=int,
                    help='Embedding dimension')
parser.add_argument('--proj_dim', default=128, type=int,
                    help='Projection dimension')
parser.add_argument('--dropout', default=0.1, type=float,
                    help='Dropout rate')
parser.add_argument('--alpha', default=0.5, type=float,
                    help='Alpha value')

best_acc1 = 0


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    main_worker(args.gpu, args)


def main_worker(gpu, args):
    global best_acc1
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    # create model
    print("=> creating model")


    model = GSLFuisionModel.InfoMGF_Segmentor(
        args=args,
        num_classes=8,
        img_size=256,
        region_size=16
    )

    print(model)

    torch.cuda.set_device(args.gpu)
    model.cuda(args.gpu)

    # define the optimizer
    criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    dicefocal = FocalDiceLoss.FocalDiceLoss()

    if args.use_adam:
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), args.lr_sgd,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max= args.epochs, eta_min=0.0001)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))


    # Data loading code
    # 文件夹路径
    folderA = 'E:\\Dataset\\whu-opt-sar\\optical256'
    folderB = 'E:\\Dataset\\whu-opt-sar\\sar256'
    folderC = 'E:\\Dataset\\whu-opt-sar\\label256'

    # 定义变换

    # 创建数据集
    dataset = load_seg.CustomDataset4(folderA, folderB, folderC)

    # 计算训练集和测试集的大小
    train_size = int(0.6 * len(dataset))
    test_size = len(dataset) - train_size

    # 使用random_split分割数据集
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    logger = get_logger('./workdir/exp.log')
    logger.info('start training!')
    for epoch in range(args.start_epoch, args.epochs):
        if not args.use_adam:
            adjust_learning_rate(optimizer, epoch, args)
        # print(optimizer.state_dict()['param_groups'][0]['lr'])

        # train for one epoch
        train(train_loader, model, scheduler, criterion, dicefocal, optimizer, epoch, args)
        if args.need_val:
            # evaluate on validation set
            acc1 = validate(val_loader, model, criterion, args)

            # remember best acc@1 and save checkpoint
            is_best = acc1 > best_acc1
            best_acc1 = max(acc1, best_acc1)
            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
                'optimizer': optimizer.state_dict(),
            }, 1,
                # filename= 'D:/My_Codes/Py_models/chapter2_0506/' +
                #           target + '/' + doing_method + '/model_best.pth.tar'.format(
                #     epoch))
                filename= './workdir/method_results.pth.tar'.format(
                    epoch))
    print(best_acc1)
    logger.info('total_epochs={:.3f}'.format(args.epochs))
    logger.info('batch_size={:.3f}'.format(args.batch_size))
    logger.info('lr={:.3f}'.format(args.lr))
    logger.info('best acc={:.3f}'.format(best_acc1))

def calculate_metrics(preds, labels, num_classes):
    """
    计算语义分割的各种评估指标：mIoU, Pixel Accuracy, Mean Pixel Accuracy, Frequency Weighted IoU
    :param preds: 模型预测结果，形状为 (batch_size, height, width)
    :param labels: 标签，形状为 (batch_size, height, width)
    :param num_classes: 类别数
    :return: mIoU, PA, mPA, FWIoU
    """
    # 初始化指标
    ious = []
    class_accuracies = []
    total_correct = 0
    total_pixels = labels.numel()  # 使用标签的总像素数
    freq_weighted_iou = 0

    for i in range(num_classes):
        # True Positives (TP), False Positives (FP), False Negatives (FN)
        true_positive = ((preds == i) & (labels == i)).sum().item()
        false_positive = ((preds == i) & (labels != i)).sum().item()
        false_negative = ((preds != i) & (labels == i)).sum().item()

        # Intersection and Union for IoU
        intersection = true_positive
        union = true_positive + false_positive + false_negative
        if union > 0:  # 避免除以0
            iou = intersection / union
            ious.append(iou)
        else:
            ious.append(0)

        # 类别准确率
        total_class_pixels = (labels == i).sum().item()
        if total_class_pixels > 0:
            class_accuracy = true_positive / total_class_pixels
            class_accuracies.append(class_accuracy)

            # 加权交并比
            freq_weighted_iou += total_class_pixels * iou
        else:
            class_accuracies.append(0)

        # 总体正确像素数计算
        total_correct += true_positive

    # 平均IoU (mIoU)，排除无效类别
    mIoU = np.mean([iou for iou in ious if iou > 0])

    # 总体像素准确率 (PA)
    PA = total_correct / total_pixels

    # 平均像素准确率 (mPA)，排除无效类别
    valid_class_accuracies = [acc for acc in class_accuracies if acc > 0]
    if valid_class_accuracies:
        mPA = np.mean(valid_class_accuracies)
    else:
        mPA = 0  # 如果没有有效类别，mPA 为 0

    # 加权IoU (FWIoU)
    FWIoU = freq_weighted_iou / total_pixels

    return mIoU, mPA

def train(train_loader, model, scheduler, criterion,dicefocal, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    mIOU = AverageMeter('mIOU', ':6.4f')
    mAcc = AverageMeter('mAcc', ':6.4f')
    LR = AverageMeter('learning rate', ':6.4f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time,losses, mIOU , mAcc, LR, data_time],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    # 存储每轮的训练损失、验证损失和MIoU
    train_miou = []
    train_mPA = []

    end = time.time()

    for i, (imageA, imageB, target) in enumerate(train_loader):

        data_time.update(time.time() - end)  # measure data loading time
        if args.gpu is not None:
            imageA = imageA.cuda(args.gpu, non_blocking=True)
            imageB = imageB.cuda(args.gpu, non_blocking=True)
        if torch.cuda.is_available():
            # target = target.cuda(args.gpu, non_blocking=True)
            target = Variable(target.type(torch.LongTensor)).cuda(args.gpu, non_blocking=True)

        out, info_loss = model(imageA,imageB)

        loss = 1 * criterion(out, target)+  1.0 * dicefocal(out,target) + 0.5 * info_loss

        output = torch.argmax(out, dim=1)
        mean_iou, accuracy = calculate_metrics(output, target, num_classes=8)
        train_miou.append(mean_iou)
        train_mPA.append(accuracy)

        losses.update(loss.item(), imageA.size(0))
        mIOU.update(mean_iou,imageA.size(0))
        mAcc.update(accuracy, imageA.size(0))

        optimizer.zero_grad()
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # max_norm为裁剪阈值
        optimizer.step()

        lr = optimizer.param_groups[0]['lr']
        LR.update(lr,imageA.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
    #
        if i % args.print_freq == 0:
            progress.display(i)

    # scheduler.step()


def validate(val_loader, model, criterion, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    mIOU = AverageMeter('mIOU', ':6.2f')
    mAcc = AverageMeter('mAcc', ':6.2f')

    progress = ProgressMeter(
        len(val_loader),
        [batch_time, mIOU,mAcc, losses],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()


    with torch.no_grad():
        end = time.time()
        for i, (imageA,imageB,target) in enumerate(val_loader):
            if args.gpu is not None:
                imageA = imageA.cuda(args.gpu, non_blocking=True)
                imageB = imageB.cuda(args.gpu, non_blocking=True)
            if torch.cuda.is_available():
                target = Variable(target.type(torch.LongTensor)).cuda(args.gpu, non_blocking=True)

            out, _ = model(imageA, imageB)
            loss = 1 * criterion(out, target)

            output = torch.argmax(out, dim=1)
            mean_iou, accuracy = calculate_metrics(output, target, num_classes=8)

            losses.update(loss.item(), imageA.size(0))
            mIOU.update(mean_iou, imageA.size(0))
            mAcc.update(accuracy, imageA.size(0))
        #
            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq_val == 0:
                progress.display(i)
        #
        # # TODO: this should also be done with the ProgressMeter
        print(' * mIOU@ {mIOU:.3f} mAcc@ {mAcc:.3f}'.format(mIOU=mIOU.avg, mAcc=mAcc.avg))

    return mAcc.avg


def save_checkpoint(state, is_best, filename):
    if is_best:
        torch.save(state, filename)


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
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

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate based on schedule"""
    lr = args.lr
    if args.cos:  # cosine lr schedule
        lr *= 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    else:  # stepwise lr schedule
        for milestone in args.schedule:
            lr *= 0.1 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()


