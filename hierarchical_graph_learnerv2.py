import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import faiss  # 必须引入 faiss
from layers import Attentive
from utils import *  # 假设你保留了原来的 utils 用于 normalize, symmetrize 等辅助函数

class HierarchicalATTLearner(nn.Module):
    def __init__(self, nlayers, feature_dims, k=64, cross_level_k=2,
                 i=1, dropedge_rate=0.1, sparse=True, act='relu'):
        super(HierarchicalATTLearner, self).__init__()

        self.nlayers = nlayers
        self.k = k
        self.cross_level_k = cross_level_k
        self.i = i
        self.sparse = sparse
        self.act = act
        self.dropedge_rate = dropedge_rate
        self.num_levels = len(feature_dims)

        # 1. 层级内特征转换
        self.level_attention_layers = nn.ModuleList()
        for dim in feature_dims:
            layers = nn.ModuleList()
            for _ in range(nlayers):
                layers.append(Attentive(dim if _ == 0 else 256))
            layers.append(nn.Linear(dim if nlayers == 0 else 256, 256))
            self.level_attention_layers.append(layers)

        # 2. 跨层级注意力
        self.cross_level_attentive = nn.ModuleList([
            Attentive(256) for _ in range(self.num_levels - 1)
        ])

        self.non_linearity = act

    def _faiss_kmeans(self, x, n_clusters, niter=20):
            """
            使用原生 PyTorch 实现 KMeans，避免 CPU-GPU 数据传输和 Faiss 内存错误
            x: GPU Tensor [N, D]
            """
            N, D = x.shape
            if N < n_clusters:
                return torch.arange(N, device=x.device), N
            
            # --- PyTorch KMeans 实现 ---
            
            # 1. 随机初始化中心点
            # 从 x 中随机选择 n_clusters 个点作为初始中心
            indices = torch.randperm(N, device=x.device)[:n_clusters]
            centroids = x[indices]  # [K, D]

            for i in range(niter):
                # 2. 计算距离 (利用广播机制)
                # x: [N, 1, D], centroids: [1, K, D]
                # dists: [N, K]
                dists = torch.cdist(x, centroids)
                
                # 3. 分配标签
                labels = torch.argmin(dists, dim=1)
                
                # 4. 更新中心点
                # 计算每个簇的新均值
                # 为了速度，使用 scatter_add_ 或 index_add_ 
                # 这里使用简单的 one_hot 矩阵乘法，这也是你在 forward 里用的方法，利用 GPU 并行优势
                one_hot = F.one_hot(labels, n_clusters).float() # [N, K]
                count = one_hot.sum(dim=0).unsqueeze(1) # [K, 1]
                count = torch.clamp(count, min=1.0) # 防止除零
                
                sum_x = torch.matmul(one_hot.T, x) # [K, D]
                new_centroids = sum_x / count
                
                # 检查收敛 (可选，为了速度通常省略或仅做简单判断)
                if torch.norm(new_centroids - centroids) < 1e-4:
                    break
                    
                centroids = new_centroids

            return labels

    def _faiss_knn(self, x, k):
        """
        使用 Faiss 进行快速 KNN 搜索
        return: dists, indices (All on GPU)
        """
        x_np = x.detach().cpu().numpy().astype('float32')
        # 构建索引
        index = faiss.IndexFlatL2(x_np.shape[1])
        # 如果有GPU资源，转移索引到GPU (可选，视数据量而定，此处演示标准CPU索引足以秒杀原生Python)
        # res = faiss.StandardGpuResources()
        # index = faiss.index_cpu_to_gpu(res, 0, index)
        
        index.add(x_np)
        D, I = index.search(x_np, k)
        
        return torch.from_numpy(I).to(x.device), torch.from_numpy(D).to(x.device)

    def internal_forward_level(self, h, level_idx, cluster_labels=None):
        # 特征变换 (保持不变)
        layers = self.level_attention_layers[level_idx]
        for i, layer in enumerate(layers):
            h = layer(h)
            if i != len(layers) - 1:
                h = F.relu(h) if self.act == "relu" else F.tanh(h)

        # 节点合并配置
        num_merged = 20  
        current_num_nodes = h.shape[0]
        
        # 处理标签
        computed_label = None
        current_cluster_label = None
        if cluster_labels is not None:
             if level_idx < len(cluster_labels):
                current_cluster_label = cluster_labels[level_idx]

        if current_cluster_label is None:
            # === 优化点 1: 使用 Faiss KMeans 替代 Sklearn ===
            labels = self._faiss_kmeans(h, num_merged)
            computed_label = labels.cpu().numpy() # 仅为了兼容性存储
        else:
            # 复用传入的标签
            labels = torch.as_tensor(current_cluster_label, device=h.device, dtype=torch.long)
            # 确保标签范围正确
            if labels.max() >= num_merged:
                num_merged = labels.max().item() + 1

        # === 优化点 2: 向量化聚合 (替代 for 循环) ===
        # 使用矩阵乘法快速计算均值: Mean = (OneHot^T * H) / Counts
        # labels: [N]
        # h: [N, C]
        
        # 1. 生成 One-Hot 矩阵 [N, num_merged]
        one_hot = F.one_hot(labels, num_classes=num_merged).float()
        
        # 2. 计算每个簇的节点数量 [num_merged, 1]
        counts = one_hot.sum(dim=0).unsqueeze(1)
        
        # 3. 避免除以 0 (加上 eps)
        counts = torch.where(counts > 0, counts, torch.ones_like(counts))
        
        # 4. 聚合特征 [num_merged, C]
        sum_h = torch.matmul(one_hot.T, h)
        merged_h = sum_h / counts

        # merge_map 构建极其耗时，且通常 graph_process 不需要具体的 map 字典
        # 这里直接返回 None 或 labels tensor 即可。此处保留占位符以防外部调用解包。
        merge_map = None 

        return merged_h, merge_map, computed_label

    def forward(self, pyramid_features, cluster_labels=None):
        B = pyramid_features[0].shape[0]
        batch_level_embeddings = []
        batch_level_sizes = []
        batch_level_offsets = []
        batch_merge_maps = []
        batch_computed_labels = []

        for b in range(B):
            sample_level_emb = []
            sample_level_sizes = []
            sample_merge_maps = []
            sample_level_offsets = [0]
            sample_computed_labels = [None] * self.num_levels

            for level_idx in range(self.num_levels):
                feats = pyramid_features[level_idx]
                feat_b = feats[b]
                c, h, w = feat_b.shape
                nodes = feat_b.view(c, h * w).transpose(0, 1)

                # 传入单个样本的 labels
                b_labels = cluster_labels[b] if cluster_labels is not None else None
                
                merged_h, merge_map, computed_label = self.internal_forward_level(
                    nodes, level_idx, cluster_labels=b_labels)

                sample_level_emb.append(merged_h)
                sample_merge_maps.append(merge_map)
                sample_computed_labels[level_idx] = computed_label

                merged_num = merged_h.shape[0]
                sample_level_sizes.append(merged_num)
                if level_idx < self.num_levels - 1:
                    sample_level_offsets.append(sample_level_offsets[-1] + merged_num)

            batch_level_embeddings.append(sample_level_emb)
            batch_level_sizes.append(sample_level_sizes)
            batch_level_offsets.append(sample_level_offsets)
            batch_merge_maps.append(sample_merge_maps)
            batch_computed_labels.append(sample_computed_labels)

        return batch_level_embeddings, batch_level_sizes, batch_level_offsets, batch_merge_maps, batch_computed_labels

    def graph_process(self, level_embeddings, level_sizes, level_offsets, merge_maps):
        all_rows = []
        all_cols = []
        all_values = []

        # 1. 同层级边 (Intra-level)
        for level_idx in range(self.num_levels):
            embedding = level_embeddings[level_idx] # [num_merged, C]
            offset = level_offsets[level_idx]

            if self.sparse:
                # === 优化点 3: 使用 Faiss KNN 替代 utils.knn_fast ===
                # embedding 是聚合后的小图节点 (e.g. 20个)，直接计算非常快
                # 如果节点数 < k，调整 k
                curr_k = min(self.k, embedding.shape[0])
                
                # knn_indices: [N, k], knn_dists: [N, k] (未使用dists作为权重，通常用1或dist转化)
                knn_indices, _ = self._faiss_knn(embedding, curr_k)
                
                # 构建源节点索引 [N, k]
                num_nodes = embedding.shape[0]
                src_indices = torch.arange(num_nodes, device=embedding.device).unsqueeze(1).expand(-1, curr_k)
                
                # 展平
                rows = src_indices.flatten() + offset
                cols = knn_indices.flatten() + offset
                
                # 简单的权重 (全1) 或者基于距离计算
                # 这里保持原代码逻辑，假设全连接权重为1，后续归一化
                values = torch.ones_like(rows, dtype=torch.float32)

                # 对称化
                rows_all = torch.cat((rows, cols))
                cols_all = torch.cat((cols, rows))
                values_all = torch.cat((values, values))
                
                all_rows.append(rows_all)
                all_cols.append(cols_all)
                all_values.append(values_all)
            else:
                # 密集图逻辑 (保持原样，因为数据量小，矩阵乘法很快)
                embedding_norm = F.normalize(embedding, dim=1, p=2)
                similarities = torch.mm(embedding_norm, embedding_norm.t()) # 替代 cal_similarity_graph
                
                # 过滤负值并对称化
                similarities[similarities < 0] = 0
                similarities = (similarities + similarities.t()) / 2.0
                
                r, c = torch.nonzero(similarities > 0, as_tuple=True)
                v = similarities[r, c]
                
                all_rows.append(r + offset)
                all_cols.append(c + offset)
                all_values.append(v)

        # 2. 跨层级边 (Inter-level)
        for level_idx in range(self.num_levels - 1):
            parent_emb = level_embeddings[level_idx]
            child_emb = level_embeddings[level_idx + 1]
            parent_offset = level_offsets[level_idx]
            child_offset = level_offsets[level_idx + 1]

            # 注意力计算
            attn = self.cross_level_attentive[level_idx]
            combined = torch.cat([parent_emb, child_emb], dim=0)
            attn_weights = attn(combined)
            
            p_len = parent_emb.shape[0]
            parent_attn = attn_weights[:p_len]
            child_attn = attn_weights[p_len:]
            
            # 相似度矩阵 [N_parent, N_child]
            similarities = torch.matmul(parent_attn, child_attn.T)

            # Top-K 选取
            # 对每个父节点，选K个关联最强的子节点
            k_ = min(self.cross_level_k, child_emb.shape[0])
            topk_val, topk_idx = torch.topk(similarities, k=k_, dim=1)
            
            # 构建边索引
            # p_indices: [N_p, k] -> [0, 0, ..., 1, 1, ...]
            p_indices = torch.arange(p_len, device=similarities.device).unsqueeze(1).expand(-1, k_)
            
            rows = p_indices.flatten() + parent_offset
            cols = topk_idx.flatten() + child_offset
            vals = topk_val.flatten()

            # 双向添加
            all_rows.append(torch.cat([rows, cols]))
            all_cols.append(torch.cat([cols, rows]))
            all_values.append(torch.cat([vals, vals]))

        # 合并所有边
        if not all_rows:
            # 处理空图情况
            total_nodes = sum(level_sizes)
            g = dgl.graph(([], []), num_nodes=total_nodes, device=level_embeddings[0].device)
            return g if self.sparse else (torch.zeros((total_nodes, total_nodes)), g)

        all_rows = torch.cat(all_rows)
        all_cols = torch.cat(all_cols)
        all_values = torch.cat(all_values)

        num_nodes = sum(level_sizes)
        
        # 构建 DGL 图
        learned_adj = dgl.graph((all_rows, all_cols), num_nodes=num_nodes, device=all_rows.device)
        learned_adj.edata['w'] = all_values
        
        # 存储节点特征
        global_feats = torch.cat(level_embeddings, dim=0)
        learned_adj.ndata['feat'] = global_feats

        if self.sparse:
            return learned_adj
        else:
            # 仅当需要 dense matrix 时生成
            adj_matrix = torch.zeros((num_nodes, num_nodes), device=all_values.device)
            adj_matrix[all_rows, all_cols] = all_values
            return adj_matrix, learned_adj

    def batch_graph_process(self, batch_level_embeddings, batch_level_sizes, batch_level_offsets, batch_merge_maps):
        graphs = []
        batch_adj = []
        
        for b in range(len(batch_level_embeddings)):
            level_emb = batch_level_embeddings[b]
            level_sizes = batch_level_sizes[b]
            level_offsets = batch_level_offsets[b]
            merge_maps = batch_merge_maps[b]

            res = self.graph_process(level_emb, level_sizes, level_offsets, merge_maps)
            
            if self.sparse:
                graphs.append(res)
            else:
                adj, g = res
                batch_adj.append(adj)
                graphs.append(g)

        batched_graph = dgl.batch(graphs)

        if self.sparse:
            return batched_graph, None
        else:
            return batch_adj, batched_graph