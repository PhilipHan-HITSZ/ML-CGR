import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet50


class PyramidFeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=True):
        super().__init__()

        # 选择基础骨干网络
        if backbone == 'resnet50':
            resnet = resnet50(pretrained=pretrained)
        else:
            resnet = resnet18(pretrained=pretrained)

        # 定义金字塔层级的特征提取模块
        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        self.layer1 = resnet.layer1  # 1/4 特征图
        self.layer2 = resnet.layer2  # 1/8 特征图
        self.layer3 = resnet.layer3  # 1/16 特征图
        self.layer4 = resnet.layer4  # 1/32 特征图

        # 用于调整不同层级特征维度的1x1卷积
        self.adjust_channels = nn.ModuleList([
            nn.Conv2d(64, 256, kernel_size=1),  # 对应layer0的输出通道数
            nn.Conv2d(256, 256, kernel_size=1),  # 对应layer1的输出通道数
            nn.Conv2d(512, 256, kernel_size=1),  # 对应layer2的输出通道数
            nn.Conv2d(1024, 256, kernel_size=1),  # 对应layer3的输出通道数
            nn.Conv2d(2048, 256, kernel_size=1)  # 对应layer4的输出通道数 (resnet50)
        ])

        if backbone == 'resnet18':
            # 如果使用resnet18，需要调整通道数
            self.adjust_channels = nn.ModuleList([
                nn.Conv2d(64, 256, kernel_size=1),
                nn.Conv2d(64, 256, kernel_size=1),
                nn.Conv2d(128, 256, kernel_size=1),
                nn.Conv2d(256, 256, kernel_size=1),
                nn.Conv2d(512, 256, kernel_size=1)
            ])

    def forward(self, x):
        """
        返回包含多个尺度特征的列表，从低层级到高层级
        """
        # 提取不同层级的特征
        c1 = self.layer0(x)  # 1/4 特征图
        c2 = self.layer1(c1)  # 1/4 特征图
        c3 = self.layer2(c2)  # 1/8 特征图
        c4 = self.layer3(c3)  # 1/16 特征图
        c5 = self.layer4(c4)  # 1/32 特征图

        # 调整各层级特征的通道数
        p1 = self.adjust_channels[0](c1)
        p2 = self.adjust_channels[1](c2)
        p3 = self.adjust_channels[2](c3)
        p4 = self.adjust_channels[3](c4)
        p5 = self.adjust_channels[4](c5)

        # 返回金字塔层级的特征
        return [p1,p2,p3,p4,p5],[c1,c2,c3,c4,c5]