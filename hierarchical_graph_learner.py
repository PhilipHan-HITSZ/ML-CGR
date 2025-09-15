import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from layers import Attentive
from utils import *
import math
from sklearn.cluster import KMeans

class HierarchicalATTLearner(nn.Module):
    def __init__(self, nlayers, feature_dims, k=64, cross_level_k=2,
                 i=1, dropedge_rate=0.1, sparse=True, act='relu'):
        super(HierarchicalATTLearner, self).__init__()

        # 基础参数（与ATT_learner保持一致的命名风格）
        self.nlayers = nlayers  # 注意力层数
        self.k = k  # 同层级K近邻
        self.cross_level_k = cross_level_k  # 跨层级K近邻
        self.i = i  # 非线性变换参数
        self.sparse = sparse  # 是否稀疏图
        self.act = act  # 激活函数类型
        self.dropedge_rate = dropedge_rate  # 边丢弃率
        self.num_levels = len(feature_dims)  # 层级数

        # 1. 每个层级的特征转换网络（生成层级内embedding）
        # 模仿ATT_learner的多层Attentive结构
        self.level_attention_layers = nn.ModuleList()
        for dim in feature_dims:
            # 每个层级堆叠nlayers个Attentive层
            layers = nn.ModuleList()
            for _ in range(nlayers):
                layers.append(Attentive(dim if _ == 0 else 256))  # 第一层输入原始维度，后续为256
            # 最后加线性层统一维度（可选，确保各层级embedding维度一致）
            layers.append(nn.Linear(dim if nlayers == 0 else 256, 256))
            self.level_attention_layers.append(layers)

        # 2. 跨层级注意力层（用于层级间embedding关联）
        self.cross_level_attentive = nn.ModuleList([
            Attentive(256)  # 输入为统一的256维embedding
            for _ in range(self.num_levels - 1)
        ])

        self.non_linearity = act  # 与ATT_learner保持一致的非线性变换

    def internal_forward_level(self, h, level_idx, cluster_labels=None):
        # 原有嵌入生成逻辑
        layers = self.level_attention_layers[level_idx]
        for i, layer in enumerate(layers):
            h = layer(h)
            if i != len(layers) - 1:
                h = F.relu(h) if self.act == "relu" else F.tanh(h)

        # 节点合并：聚类（按层级独立处理）
        num_merged = 20  # 每个层级固定合并后的节点数
        current_num_nodes = h.shape[0]  # 当前层级的节点数
        computed_label = None  # 仅存储当前层级的首次聚类标签

        # 从列表中提取当前层级的标签（如果传入的是按层级组织的列表）
        current_cluster_label = None
        if cluster_labels is not None:
            # 确保cluster_labels是列表，且索引不越界
            if not isinstance(cluster_labels, list):
                raise TypeError("cluster_labels必须是按层级组织的列表")
            if level_idx >= len(cluster_labels):
                raise IndexError(f"层级{level_idx}的聚类标签未在cluster_labels中定义")
            current_cluster_label = cluster_labels[level_idx]  # 取当前层级的标签

        if current_cluster_label is None:
            # 首次聚类：为当前层级生成标签
            h_np = h.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=num_merged, random_state=0, n_init=10).fit(h_np)
            computed_label = kmeans.labels_  # 长度=current_num_nodes（当前层级节点数）
            labels = computed_label
        else:
            # 复用当前层级的首次标签
            if len(current_cluster_label) != current_num_nodes:
                raise ValueError(
                    f"层级{level_idx}的聚类标签数量不匹配："
                    f"首次聚类{len(current_cluster_label)}个节点，当前{current_num_nodes}个节点"
                )
            if np.max(current_cluster_label) >= num_merged or np.min(current_cluster_label) < 0:
                raise ValueError(f"层级{level_idx}的标签必须在[0, {num_merged - 1}]范围内")
            labels = current_cluster_label  # 严格复用当前层级的标签

        # 合并节点特征（按当前层级标签）
        merged_h = []
        for c in range(num_merged):
            cluster_nodes = h[labels == c]
            merged_h.append(torch.mean(cluster_nodes, dim=0))
        merged_h = torch.stack(merged_h, dim=0)

        # 记录当前层级的合并映射
        merge_map = {i: c for i, c in enumerate(labels)}

        return merged_h, merge_map, computed_label

    # def internal_forward_level(self, h, level_idx):
    #
    #     # 原有嵌入生成逻辑
    #     layers = self.level_attention_layers[level_idx]
    #     for i, layer in enumerate(layers):
    #         h = layer(h)
    #         if i != len(layers) - 1:
    #             h = F.relu(h) if self.act == "relu" else F.tanh(h)
    #
    #     # 节点合并：聚类
    #     # num_nodes = h.shape[0]
    #     # num_merged = max(int(num_nodes * merge_ratio), 10)  # 至少保留10个节点
    #     num_merged =  20
    #
    #     # 转换为numpy用于聚类（或用torch聚类库如PyTorch-KMeans）
    #     h_np = h.detach().cpu().numpy()
    #     # kmeans = KMeans(n_clusters=num_merged, random_state=0).fit(h_np)
    #     kmeans = KMeans(n_clusters=num_merged, random_state=0, n_init=10).fit(h_np)
    #     labels = kmeans.labels_  # 每个节点的聚类标签
    #
    #     # 合并节点特征（取聚类中心或平均）
    #     merged_h = []
    #     for c in range(num_merged):
    #         cluster_nodes = h[labels == c]
    #         merged_h.append(torch.mean(cluster_nodes, dim=0))  # 平均特征作为超节点特征
    #     merged_h = torch.stack(merged_h, dim=0)  # [num_merged, 256]
    #
    #     # 记录合并映射（原节点→超节点，用于后续边的合并）
    #     merge_map = {i: c for i, c in enumerate(labels)}  # 原节点索引→超节点索引
    #
    #     return merged_h, merge_map

    def forward(self, pyramid_features, cluster_labels=None):
        B = pyramid_features[0].shape[0]
        batch_level_embeddings = []
        batch_level_sizes = []
        batch_level_offsets = []
        batch_merge_maps = []
        batch_computed_labels = []  # 存储每个样本的「层级→标签」列表

        for b in range(B):
            sample_level_emb = []
            sample_level_sizes = []
            sample_merge_maps = []
            sample_level_offsets = [0]
            sample_computed_labels = [None] * self.num_levels  # 按层级索引的标签列表

            for level_idx in range(self.num_levels):
                # 1. 获取当前样本、当前层级的特征
                feats = pyramid_features[level_idx]
                feat_b = feats[b]
                c, h, w = feat_b.shape
                nodes = feat_b.view(c, h * w).transpose(0, 1)  # [N, C]，N为当前层级节点数

                # 2. 节点合并：传入按层级组织的标签列表
                if cluster_labels == None:
                    merged_h, merge_map, computed_label = self.internal_forward_level(
                        nodes, level_idx, cluster_labels=cluster_labels)
                else:
                    merged_h, merge_map, computed_label = self.internal_forward_level(
                        nodes, level_idx, cluster_labels=cluster_labels[b])

                sample_level_emb.append(merged_h)
                sample_merge_maps.append(merge_map)
                sample_computed_labels[level_idx] = computed_label  # 按层级存储标签

                # 3. 更新节点数和偏移量
                merged_num = merged_h.shape[0]
                sample_level_sizes.append(merged_num)
                if level_idx < self.num_levels - 1:
                    sample_level_offsets.append(sample_level_offsets[-1] + merged_num)

            # 存储当前样本的结果
            batch_level_embeddings.append(sample_level_emb)
            batch_level_sizes.append(sample_level_sizes)
            batch_level_offsets.append(sample_level_offsets)
            batch_merge_maps.append(sample_merge_maps)
            batch_computed_labels.append(sample_computed_labels)  # 样本→层级→标签

        # 返回值包含按「样本→层级」组织的标签列表，方便后续复用
        return batch_level_embeddings, batch_level_sizes, batch_level_offsets, batch_merge_maps, batch_computed_labels

    def graph_process(self, level_embeddings, level_sizes, level_offsets, merge_maps):
        """
        新增参数：
            merge_maps: 每个层级的merge_map列表 → [level0_merge_map, level1_merge_map, ...]
        """
        all_rows = []
        all_cols = []
        all_values = []

        # 2.1 同层级边
        for level_idx in range(self.num_levels):
            embedding = level_embeddings[level_idx]  # merged_h，新节点特征
            offset = level_offsets[level_idx]  # 基于合并后节点数的偏移量

            if self.sparse:
                rows, cols, values = knn_fast(embedding, self.k, 1000)  # rows/cols为新节点索引
                rows = rows + offset  # 叠加全局偏移
                cols = cols + offset
                # 对称化（无向图）
                rows = torch.cat((rows, cols))
                cols = torch.cat((cols, rows))
                values = torch.cat((values, values))
            else:
                # 密集模式：基于合并后的节点特征计算相似度矩阵，构建边
                embedding_norm = F.normalize(embedding, dim=1, p=2)  # 合并后的节点特征归一化 [N_new, 256]
                similarities = cal_similarity_graph(embedding_norm)  # 计算相似度矩阵 [N_new, N_new]
                similarities = symmetrize(similarities)  # 对称化（确保无向图性质）

                # 提取非零相似度的边（过滤弱关联）
                # 注意：此处rows和cols是合并后的新节点索引（因embedding是merged_h）
                rows, cols = torch.where(similarities > 0)  # 取相似度>0的边，shape: [E, ]
                values = similarities[rows, cols]  # 边权重，shape: [E, ]

                # 转换为全局索引（叠加当前层级的偏移量）
                rows = rows + offset  # 合并后的新节点索引 + 层级全局偏移
                cols = cols + offset

                # 对称化（无向图：若存在边A→B，则添加边B→A，权重相同）
                # 避免重复添加（如A→B和B→A同时存在时需去重，可选）
                # 方法：只保留上三角部分，再对称化
                mask = rows < cols  # 仅保留上三角部分的边（避免重复）
                rows_upper = rows[mask]
                cols_upper = cols[mask]
                values_upper = values[mask]

                # 对称化：添加下三角部分的边（B→A）
                rows = torch.cat((rows_upper, cols_upper))
                cols = torch.cat((cols_upper, rows_upper))
                values = torch.cat((values_upper, values_upper))

            all_rows.append(rows)
            all_cols.append(cols)
            all_values.append(values)

        # 2.2 跨层级边的修正（核心修改）
        for level_idx in range(self.num_levels - 1):
            # 父层级和子层级的合并映射
            # parent_merge_map = merge_maps[level_idx]  # 父层级：原节点→新节点
            # child_merge_map = merge_maps[level_idx + 1]  # 子层级：原节点→新节点

            # 父/子层级的合并后特征和偏移量
            parent_emb = level_embeddings[level_idx]
            child_emb = level_embeddings[level_idx + 1]
            parent_offset = level_offsets[level_idx]
            child_offset = level_offsets[level_idx + 1]

            # 跨层级注意力计算（基于合并后的特征）
            attn = self.cross_level_attentive[level_idx]
            combined = torch.cat([parent_emb, child_emb], dim=0)
            attn_weights = attn(combined)
            parent_attn = attn_weights[:parent_emb.shape[0]]
            child_attn = attn_weights[parent_emb.shape[0]:]
            similarities = torch.matmul(parent_attn, child_attn.T)  # [N_parent_new, N_child_new]

            # 取Top-K跨层级边（基于新节点索引）
            for p_idx in range(parent_emb.shape[0]):  # p_idx：父层级新节点索引
                # 1. 父节点全局索引（新索引 + 父层级偏移）
                p_global = torch.tensor(p_idx + parent_offset, device=similarities.device)
                p_globals = p_global.repeat(self.cross_level_k)

                # 2. 子节点全局索引（新索引 + 子层级偏移）
                top_k = torch.topk(similarities[p_idx], k=self.cross_level_k)
                c_indices = top_k.indices  # c_indices：子层级新节点索引
                c_globals = c_indices + child_offset  # 叠加子层级偏移

                # 3. 边权重（双向）
                c_values = top_k.values
                values = torch.cat([c_values, c_values])

                # 4. 拼接边（父→子和子→父）
                rows = torch.cat([p_globals, c_globals])
                cols = torch.cat([c_globals, p_globals])

                all_rows.append(rows)
                all_cols.append(cols)
                all_values.append(values)

        # 合并所有边
        all_rows = torch.cat([r for r in all_rows]) if all_rows else torch.tensor([])
        all_cols = torch.cat([c for c in all_cols]) if all_cols else torch.tensor([])
        all_values = torch.cat([v for v in all_values]) if all_values else torch.tensor([])

        # 生成图（模仿ATT_learner的输出格式，支持稀疏图或邻接矩阵）
        if self.sparse:
            # 输出DGL图（与ATT_learner的sparse输出一致）
            num_nodes = sum(level_sizes)
            learned_adj = dgl.graph((all_rows, all_cols), num_nodes=num_nodes, device=all_rows.device)
            learned_adj.edata['w'] = all_values
            return learned_adj
        else:
            # 输出密集邻接矩阵（与ATT_learner的non-sparse输出一致）
            num_nodes = sum(level_sizes)
            adj_matrix = torch.zeros((num_nodes, num_nodes), device=all_values.device)
            adj_matrix[all_rows, all_cols] = all_values
            adj_matrix = normalize(adj_matrix, 'sym')  # 归一化

            rows, cols = torch.nonzero(adj_matrix, as_tuple=True)
            values = adj_matrix[rows, cols]
            learned_adj = dgl.graph((rows, cols), num_nodes=num_nodes, device=adj_matrix.device)
            learned_adj.edata['w'] = values

            global_feats = torch.cat(level_embeddings, dim=0)  # [总节点数, 256]
            learned_adj.ndata['feat'] = global_feats  # 存储到'feat'字段（与GraphEncoder对应）

            return adj_matrix, learned_adj

    def batch_graph_process(self, batch_level_embeddings, batch_level_sizes, batch_level_offsets, batch_merge_maps):
        """新增参数：batch_merge_maps → 每个样本的merge_map列表"""
        graphs = []
        batch_adj = []
        total_nodes_so_far = 0

        for b in range(len(batch_level_embeddings)):
            level_emb = batch_level_embeddings[b]
            level_sizes = batch_level_sizes[b]
            level_offsets = batch_level_offsets[b]
            merge_maps = batch_merge_maps[b]  # 该样本的merge_map列表

            # 调用graph_process时传入merge_maps
            if self.sparse:
                adj_or_graph = self.graph_process(level_emb, level_sizes, level_offsets, merge_maps)
                graph = adj_or_graph
            else:
                adj_matrix, graph = self.graph_process(level_emb, level_sizes, level_offsets, merge_maps)
                batch_adj.append(adj_matrix)

            graphs.append(graph)
            total_nodes_so_far += sum(level_sizes)

        batched_graph = dgl.batch(graphs)

        if self.sparse:
            return batched_graph, None
        else:
            return batch_adj, batched_graph



