import os
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import torch.nn as nn
import dgl
from hierarchical_graph_learner import HierarchicalATTLearner
from GCL_extract import GCL
import pyramid_feature_extractor
import segmentation_models_pytorch as smp

class ImageFeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet50', pretrained=True):
        super().__init__()
        if backbone == 'resnet50':
            from torchvision.models import resnet50
            resnet = resnet50(pretrained=pretrained)
        else:
            from torchvision.models import resnet18
            resnet = resnet18(pretrained=pretrained)

        # 保留特征提取层（输出特征图尺寸为原图的1/32，256x256输入对应8x8特征图）
        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

    def forward(self, x):
        return self.features(x)


class RegionFeatureExtractor(nn.Module):
    def __init__(self, in_channels=2048):
        super().__init__()
        # 可选：添加额外的特征处理层
        self.processing = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU()
        )

    def forward(self, features):
        """
        将特征图直接转换为区域特征
        :param features: 骨干网络输出的特征图 (B, C, 8, 8)
        :return: 区域特征 (B, 64, C)
        """
        batch_size, channels, height, width = features.shape

        # 可选：应用额外的特征处理
        processed_features = self.processing(features)

        # 将每个特征图像素视为一个区域
        # 先将(C, 8, 8) reshape为(C, 64)，再转置为(64, C)
        region_features = processed_features.reshape(batch_size, channels, -1).permute(0, 2, 1)

        return region_features  # (B, 64, C)


class SameLevelPyramidFusion(nn.Module):
    def __init__(self, num_levels, in_dims_A, in_dims_B, out_dims=None):
        """
        同层级融合的金字塔特征融合模块（拼接后压缩方式）

        参数:
            num_levels: 金字塔层级数
            in_dims_A: 模态A各层级特征维度 [dA1, dA2, ..., dAn]
            in_dims_B: 模态B各层级特征维度 [dB1, dB2, ..., dBn]
            out_dims: 融合后各层级输出维度（默认与in_dims_A相同）
        """
        super(SameLevelPyramidFusion, self).__init__()
        self.num_levels = num_levels
        self.out_dims = out_dims if out_dims is not None else in_dims_A

        # 校验输入参数长度
        assert len(in_dims_A) == num_levels, "in_dims_A长度与层级数不匹配"
        assert len(in_dims_B) == num_levels, "in_dims_B长度与层级数不匹配"
        assert len(self.out_dims) == num_levels, "out_dims长度与层级数不匹配"

        # 拼接后压缩的融合卷积层
        # 先拼接(A+B)得到in_dims_A[i]+in_dims_B[i]通道，再压缩到out_dims[i]
        self.fusion_conv = nn.ModuleList()
        for i in range(num_levels):
            # 使用1x1卷积进行通道压缩，保持空间尺寸不变
            self.fusion_conv.append(nn.Sequential(
                nn.Conv2d(in_dims_A[i] + in_dims_B[i], out_dims[i], kernel_size=1),
                nn.BatchNorm2d(out_dims[i]),  # 增加批归一化稳定训练
                nn.ReLU(inplace=True)  # 增加激活函数引入非线性
            ))

    def forward(self, pyramid_A, pyramid_B):
        """
        输入:
            pyramid_A: 模态A的金字塔特征列表 [A1, A2, ..., An]
            pyramid_B: 模态B的金字塔特征列表 [B1, B2, ..., Bn]
        输出:
            fused_pyramid: 仅同层级融合的金字塔特征列表 [F1, F2, ..., Fn]
        """
        assert len(pyramid_A) == len(pyramid_B) == self.num_levels, "层级数量不匹配"
        fused_pyramid = []

        # 逐层级融合
        for i in range(self.num_levels):
            A = pyramid_A[i]  # [B, in_dims_A[i], H, W]
            B = pyramid_B[i]  # [B, in_dims_B[i], H, W]

            # 在通道维度拼接两个模态的特征
            concatenated = torch.cat([A, B], dim=1)  # [B, in_dims_A[i]+in_dims_B[i], H, W]

            # 压缩通道至目标维度，保持空间尺寸不变
            fused = self.fusion_conv[i](concatenated)  # [B, out_dims[i], H, W]

            fused_pyramid.append(fused)

        return fused_pyramid

class ImageMultiplexOptimizer(nn.Module):
    def __init__(self, args, feat_dim=256, num_regions=256):
        super().__init__()
        self.args = args
        self.num_views = 2
        self.num_regions = num_regions  # 固定为256

        self.view_learners = nn.ModuleList([
            HierarchicalATTLearner(
                nlayers=args.learner_layers,
                feature_dims=[256,256,256],
                k=args.k,
                i=args.nonlinear_idx,
                dropedge_rate=args.dropedge,
                sparse=args.sparse,
                act=args.activation
            ) for _ in range(self.num_views)
        ])

        self.fused_learner = HierarchicalATTLearner(
            nlayers=args.learner_layers,
            feature_dims=[256,256,256],
            k=args.k,
            i=args.nonlinear_idx,
            dropedge_rate=args.dropedge,
            sparse=args.sparse,
            act=args.activation
        )

        self.gcl = GCL(
            nlayers=args.gcn_layers,
            in_dim=feat_dim,
            hidden_dim=args.hidden_dim,
            emb_dim=args.emb_dim,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            sparse=args.sparse,
            num_g=self.num_views
        )

        self.pyramidfusion = SameLevelPyramidFusion(
            num_levels=5,
            in_dims_A=[64,64,128,256,512],
            in_dims_B=[64,64,128,256,512],
            out_dims= [64,64,128,256,512])

        self.adjust_channels = nn.ModuleList([
            nn.Conv2d(128, 256, kernel_size=1),
            nn.Conv2d(256, 256, kernel_size=1),
            nn.Conv2d(512, 256, kernel_size=1)
        ])


    def forward(self, features_list,features_list_o):
        optimized_adjs = []
        view_GDL = []
        fused_features = []

        # fused_features = self.pyramidfusion(features_list[0],features_list[1])
        fused_features_o = self.pyramidfusion(features_list_o[0], features_list_o[1])

        fused_features.append(self.adjust_channels[0](fused_features_o[-3]))
        fused_features.append(self.adjust_channels[1](fused_features_o[-2]))
        fused_features.append(self.adjust_channels[2](fused_features_o[-1]))

        fused_embeddings, level_sizes, level_offsets, merge_maps, computed_labels = self.fused_learner(fused_features,None)
        fused_adj, fused_dgl = self.fused_learner.batch_graph_process(fused_embeddings, level_sizes, level_offsets, merge_maps)

        for i in range(self.num_views):
            embeddings, level_sizes, level_offsets, merge_maps, _ = self.view_learners[i](features_list[i],computed_labels)
            optimized_adj, view_dgl = self.view_learners[i].batch_graph_process(embeddings, level_sizes, level_offsets, merge_maps)
            optimized_adj = torch.stack(optimized_adj)
            optimized_adjs.append(optimized_adj)
            view_GDL.append(view_dgl)

        view_embeddings = []
        for i in range(self.num_views):
            emb = self.gcl(view_GDL[i])
            emb = torch.stack(emb)
            view_embeddings.append(emb)

        fused_emb = self.gcl(fused_dgl)
        fused_emb = torch.stack(fused_emb)

        return view_embeddings, fused_emb, optimized_adjs, view_GDL, fused_features_o

# ===== 6. 分割解码器 =====
class MultiFeatureFusion(nn.Module):
    def __init__(self, feature1_channels=256, feature3_channels=320):
        super(MultiFeatureFusion, self).__init__()

        # 处理第三个特征：(B, 320, 64) → (B, 2048, 8, 8)
        # 先将64维reshape为8×8的空间维度，再用2D卷积调整通道
        self.feature3_process = nn.Sequential(
            # 1x1卷积升维：(B, 320, 8, 8) → (B, 1024, 8, 8)
            nn.Conv2d(feature3_channels, 1024, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            # 1x1卷积最终调整到目标通道：(B, 1024, 8, 8) → (B, 2048, 8, 8)
            nn.Conv2d(1024, feature1_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(feature1_channels),
            nn.ReLU(inplace=True)
        )

        # 特征融合模块（保持2D卷积，确保空间尺寸不变）
        self.fusion_local = nn.Sequential(
            nn.Conv2d(feature1_channels * 2, feature1_channels, kernel_size=1),
            nn.BatchNorm2d(feature1_channels),
            nn.ReLU(inplace=True),
        )

        self.fusion_global = nn.Sequential(
            nn.Conv2d(feature1_channels * 2, feature1_channels, kernel_size=1),
            nn.BatchNorm2d(feature1_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feature1, feature2, feature3):

        local_concat_features = torch.cat([feature1, feature2], dim=1)

        # 局部融合 → (B, 2048, 8, 8)
        fused_features_local = self.fusion_local(local_concat_features)

        # 拼接局部融合结果和feature3 → (B, 4096, 8, 8)
        global_fused_features = torch.cat([fused_features_local, feature3], dim=1)

        # 全局融合 → 输出尺寸：(B, 2048, 8, 8)（与原始输出一致）
        fused_features = self.fusion_global(global_fused_features)

        return fused_features

class SegmentationDecoder(nn.Module):
    """
    适配特定特征列表的UNet解码器，输出尺寸为256x256
    输入特征列表尺寸（按从浅到深排序）：
    [
        (5, 64, 64, 64),   # 特征1：批次5，通道64，尺寸64x64
        (5, 64, 64, 64),   # 特征2：批次5，通道64，尺寸64x64
        (5, 128, 32, 32),  # 特征3：批次5，通道128，尺寸32x32
        (5, 256, 16, 16),  # 特征4：批次5，通道256，尺寸16x16
        (5, 512, 8, 8)     # 特征5：批次5，通道512，尺寸8x8
    ]
    输出尺寸：(5, num_classes, 256, 256)
    """

    def __init__(self, num_classes=8):
        super().__init__()
        # 特征5→特征4方向解码（8x8→16x16）
        self.decoder_block1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),  # 256(上采样)+256(feat4)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # 特征4→特征3方向解码（16x16→32x32）
        self.decoder_block2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),  # 128(上采样)+128(feat3)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # 特征3→特征2方向解码（32x32→64x64）
        self.decoder_block3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),  # 64(上采样)+64(融合后的feat1&2)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 融合前两个64x64特征
        self.skip_fusion = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),  # 64(feat1)+64(feat2)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 额外上采样到128x128
        self.upsample_128 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # 最终上采样到256x256
        self.upsample_256 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1)  # 输出最终类别
        )

    def forward(self, features):
        # 解析输入特征
        feat1, feat2, feat3, feat4, feat5 = features

        # 第一层解码：8x8 → 16x16
        x = self.decoder_block1[:3](feat5)  # 上采样到16x16，256通道
        x = torch.cat([x, feat4], dim=1)  # 拼接特征4 → 512通道
        x = self.decoder_block1[3:](x)  # 卷积到256通道

        # 第二层解码：16x16 → 32x32
        x = self.decoder_block2[:3](x)  # 上采样到32x32，128通道
        x = torch.cat([x, feat3], dim=1)  # 拼接特征3 → 256通道
        x = self.decoder_block2[3:](x)  # 卷积到128通道

        # 第三层解码：32x32 → 64x64
        fused_skip = self.skip_fusion(torch.cat([feat1, feat2], dim=1))  # 融合浅层特征
        x = self.decoder_block3[:3](x)  # 上采样到64x64，64通道
        x = torch.cat([x, fused_skip], dim=1)  # 拼接融合特征 → 128通道
        x = self.decoder_block3[3:](x)  # 卷积到64通道

        # 上采样到128x128
        x = self.upsample_128(x)  # 64x64 → 128x128，32通道

        # 最终上采样到256x256并输出
        output = self.upsample_256(x)  # 128x128 → 256x256

        return output

class SMPBasedDecoder(nn.Module):
    def __init__(self, encoder_name="resnet18", encoder_weights="imagenet", in_channels=3, classes=8):
        super().__init__()

        self.model1 = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )

        self.decoder = self.model1.decoder
        self.segmentation_head = self.model1.segmentation_head

    def forward(self, x):
        # 构建模拟的编码器特征列表（仅包含最深层特征）
        # 因为原解码器只接收单层级特征作为输入
        # features = [x]  # smp解码器需要列表形式的输入

        # 解码器处理
        decoder_output = self.decoder(x)

        # 生成最终分割结果
        mask = self.segmentation_head(decoder_output)

        return mask


# ===== 7. 完整模型 =====
class InfoMGF_Segmentor(nn.Module):
    def __init__(self, args, num_classes=8, img_size=256, region_size=16):
        super().__init__()
        self.img_size = img_size
        self.region_size = region_size
        self.num_regions = (img_size // region_size) ** 2  # 256

        self.feature_extractor1 = pyramid_feature_extractor.PyramidFeatureExtractor()
        self.feature_extractor2 = pyramid_feature_extractor.PyramidFeatureExtractor()


        self.rpn1 = RegionFeatureExtractor()
        self.rpn2 = RegionFeatureExtractor()

        self.graph_optimizer = ImageMultiplexOptimizer(
            args=args,
            feat_dim=256,  # ResNet50输出通道
            num_regions=self.num_regions
        )

        self.multifeaturefusion = MultiFeatureFusion()

        self.decoder = SegmentationDecoder()

    def forward(self, img1, img2):
        # 1. 提取特征
        feat1,feat1_o = self.feature_extractor1(img1)
        feat2,feat2_o = self.feature_extractor2(img2)

        region_feat1 = feat1[2:]
        region_feat2 = feat2[2:]

        # 3. 图优化与融合
        batch_size = img1.shape[0]
        # 展平区域特征 (B*256, 2048)

        view_embeddings, fused_emb, optimized_adjs, view_GDL, fused_features = self.graph_optimizer([region_feat1,region_feat2],
                                                                                                    [feat1_o,feat2_o])

        # 5. 解码为分割图
        segmentation_mask = self.decoder(fused_features)  # (B, num_classes, 256, 256)

        # 计算图优化损失函数

        aug_dgl1 = self.augment_and_rebuild(view_GDL[0])
        aug_dgl2 = self.augment_and_rebuild(view_GDL[1])

        # 计算各视图的嵌入
        z1 = view_embeddings[0].view(batch_size, -1)
        z2 = view_embeddings[0].view(batch_size, -1)

        z1_aug= self.graph_optimizer.gcl(aug_dgl1).view(batch_size, -1) # (B, 4096)
        z2_aug = self.graph_optimizer.gcl(aug_dgl2).view(batch_size, -1) # (B, 4096)

        z_fused = fused_emb.view(batch_size, -1)

        # 计算对比损失（所有嵌入的节点数均为B*64）
        info_loss = self.graph_optimizer.gcl.cal_loss([z1, z2], [z1_aug, z2_aug], z_fused)


        return segmentation_mask, info_loss

    def _augment_graph(self, g, drop_rate=0.2):
        if isinstance(g, dgl.DGLGraph):
            edge_mask = torch.rand(g.num_edges()) > drop_rate
            edges = g.edges()
            new_edges = (edges[0][edge_mask], edges[1][edge_mask])
            new_g = dgl.graph(new_edges, num_nodes=g.num_nodes())
            new_g.edata['w'] = g.edata['w'][edge_mask]
            return new_g
        else:
            mask = torch.rand_like(g) > drop_rate
            return g * mask

    def augment_and_rebuild(self, g, drop_rate=0.2):
        """
        完整流程：增强DGL图并重新构建
        """
        # 1. 应用你的增强函数
        augmented_g = self._augment_graph(g, drop_rate)

        # 2. 提取增强后的图信息
        edges = augmented_g.edges()
        edge_weights = augmented_g.edata['w']
        node_features = g.ndata['feat']  # 使用原始节点特征

        # 3. 构建新的DGL图
        new_dgl_graph = dgl.graph(edges, num_nodes=g.num_nodes())

        # 4. 设置节点特征和边权重
        new_dgl_graph.ndata['feat'] = node_features
        new_dgl_graph.edata['w'] = edge_weights

        return new_dgl_graph


def check_infomgf_model_shapes(args, device='cpu'):
    model = InfoMGF_Segmentor(
        args=args,
        num_classes=21,
        img_size=256,
        region_size=16
    )
    model.to(device)
    model.eval()

    print("\n===== 模型整体架构 =====")
    print(model)

    # 测试输入：256x256图像
    batch_size = 5
    img1 = torch.randn(batch_size, 3, 256, 256).to(device)
    img2 = torch.randn(batch_size, 3, 256, 256).to(device)
    mask = torch.randn(batch_size, 3, 256, 256).to(device)

    output, info_loss = model(img1,img2)

    return output, info_loss


# 测试代码
if __name__ == "__main__":
    class Args:
        learner_layers = 2
        gcn_layers = 3
        k = 64
        nonlinear_idx = 0
        dropedge = 0.2
        sparse = False
        activation = 'relu'
        hidden_dim = 256
        emb_dim = 64
        proj_dim =32
        dropout = 0.3
        lr = 0.001
        weight_decay = 1e-5
        alpha = 0.5


    args = Args()
    device = 'cpu'
    output, info_loss = check_infomgf_model_shapes(args, device)

    print(info_loss)