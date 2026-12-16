# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np
import pandas as pd
import random
import os
import warnings

# ----------------------------- 1. 数据预处理 -----------------------------
def build_snapshot_sequence_unified(edge_df, time_col='timestamp', time_bin_size='M'):
    edge_df = edge_df.copy()
    edge_df['time_bin'] = pd.to_datetime(edge_df[time_col]).dt.to_period(time_bin_size)
    all_nodes = set()
    for _, group in edge_df.groupby('time_bin', sort=True):
        all_nodes.update(group['src'].values)
        all_nodes.update(group['dst'].values)
    all_nodes = sorted(all_nodes)
    node_to_global_idx = {n: i for i, n in enumerate(all_nodes)}
    max_nodes = len(all_nodes)
    
    snapshots = []
    for period, group in edge_df.groupby('time_bin', sort=True):
        edges = []
        for _, row in group.iterrows():
            u = node_to_global_idx[row['src']]
            v = node_to_global_idx[row['dst']]
            if u >= max_nodes or v >= max_nodes:
                warnings.warn(f"节点索引越界: u={u}, v={v}, max_nodes={max_nodes}")
                continue
            edges.append([u, v])
        if not edges:
            continue
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        x = torch.eye(max_nodes)
        nodes_in_snapshot = set(group['src']).union(set(group['dst']))
        for node in all_nodes:
            if node not in nodes_in_snapshot:
                x[node_to_global_idx[node], :] = 0.0
        data = Data(x=x, edge_index=edge_index, num_nodes=max_nodes)
        data.orig_nodes = torch.tensor(all_nodes)
        snapshots.append(data)
    return snapshots

def build_snapshots_by_split(edge_df, num_snapshots=4, time_col='timestamp'):
    edge_df = edge_df.sort_values(time_col).reset_index(drop=True)
    total_edges = len(edge_df)
    if total_edges < num_snapshots:
        num_snapshots = total_edges
    indices = np.linspace(0, total_edges, num_snapshots + 1, dtype=int)
    all_nodes = sorted(set(edge_df['src']).union(set(edge_df['dst'])))
    node_to_global_idx = {n: i for i, n in enumerate(all_nodes)}
    max_nodes = len(all_nodes)
    snapshots = []
    for i in range(num_snapshots):
        start = indices[i]
        end = indices[i+1]
        if start >= end:
            continue
        group = edge_df.iloc[start:end]
        edges = []
        for _, row in group.iterrows():
            u = node_to_global_idx[row['src']]
            v = node_to_global_idx[row['dst']]
            if u >= max_nodes or v >= max_nodes:
                warnings.warn(f"节点索引越界: u={u}, v={v}, max_nodes={max_nodes}")
                continue
            edges.append([u, v])
        if not edges:
            continue
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        x = torch.eye(max_nodes)
        nodes_in_snapshot = set(group['src']).union(set(group['dst']))
        for node in all_nodes:
            if node not in nodes_in_snapshot:
                x[node_to_global_idx[node], :] = 0.0
        data = Data(x=x, edge_index=edge_index, num_nodes=max_nodes)
        data.orig_nodes = torch.tensor(all_nodes)
        snapshots.append(data)
    return snapshots

# ----------------------------- 2. 动态链路数据集 -----------------------------
def build_train_test_dataset(snapshots, window=3):
    T = len(snapshots)
    if T <= window + 1:
        raise ValueError(f"快照数量不足：需要至少 {window+2} 个快照才能划分训练/测试集（窗口大小{window}），当前只有 {T} 个")
    
    train_samples = []
    for t in range(window, T-1):
        history = snapshots[t-window:t]
        target = snapshots[t]
        pos_edges = target.edge_index.t().numpy()
        if len(pos_edges) > 0:
            neg_edges = negative_sampling(
                target.edge_index, target.num_nodes,
                num_neg_samples=len(pos_edges)
            ).t().numpy()
            neg_edges = neg_edges[(neg_edges[:,0] < target.num_nodes) & (neg_edges[:,1] < target.num_nodes)]
        else:
            neg_edges = np.empty((0, 2), dtype=np.int64)
        for edge in pos_edges:
            train_samples.append((history, edge, 1))
        for edge in neg_edges:
            train_samples.append((history, edge, 0))
    
    test_history = snapshots[T-window:T]
    target = snapshots[T-1]
    test_pos_edges = target.edge_index.t().numpy()
    test_samples = []
    if len(test_pos_edges) > 0:
        test_neg_edges = negative_sampling(
            target.edge_index, target.num_nodes,
            num_neg_samples=len(test_pos_edges)
        ).t().numpy()
        test_neg_edges = test_neg_edges[(test_neg_edges[:,0] < target.num_nodes) & (test_neg_edges[:,1] < target.num_nodes)]
    else:
        test_neg_edges = np.empty((0, 2), dtype=np.int64)
    for edge in test_pos_edges:
        test_samples.append((test_history, edge, 1))
    for edge in test_neg_edges:
        test_samples.append((test_history, edge, 0))
    
    class DynamicLinkDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, idx):
            history, edge, label = self.samples[idx]
            edge = torch.tensor(edge, dtype=torch.long)
            label = torch.tensor(label, dtype=torch.float)
            return history, edge, label
    
    train_dataset = DynamicLinkDataset(train_samples)
    test_dataset = DynamicLinkDataset(test_samples)
    return train_dataset, test_dataset

# ----------------------------- 3. 模型定义 -----------------------------
class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x

class DynamicModel(nn.Module):
    def __init__(self, node_feat_dim, gcn_hidden, gcn_out, lstm_hidden, mlp_hidden):
        super().__init__()
        self.gcn = GCNEncoder(node_feat_dim, gcn_hidden, gcn_out)
        self.lstm = nn.LSTM(gcn_out, lstm_hidden, batch_first=True)
        self.attn_w = nn.Parameter(torch.randn(gcn_out + lstm_hidden, 1))
        self.mlp = nn.Sequential(
            nn.Linear(gcn_out + lstm_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, history_snapshots, edge):
        struct_embs = [self.gcn(data) for data in history_snapshots]
        seq_tensor = torch.stack(struct_embs, dim=1)
        lstm_out, _ = self.lstm(seq_tensor)
        temporal_emb = lstm_out[:, -1, :]
        last_struct = struct_embs[-1]
        combined = torch.cat([last_struct, temporal_emb], dim=1)
        attn_scores = torch.matmul(combined, self.attn_w)
        attn_weights = torch.sigmoid(attn_scores)
        fused = attn_weights * last_struct + (1 - attn_weights) * temporal_emb
        
        u, v = edge[0].item(), edge[1].item()
        max_idx = fused.size(0) - 1
        if u < 0 or u > max_idx or v < 0 or v > max_idx:
            warnings.warn(f"节点索引越界: u={u}, v={v}, 有效范围[0, {max_idx}]，将截断")
            u = max(0, min(u, max_idx))
            v = max(0, min(v, max_idx))
        h_u = fused[u]
        h_v = fused[v]
        edge_feat = torch.cat([h_u, h_v])
        prob = self.mlp(edge_feat).squeeze()
        return prob, fused, last_struct, temporal_emb, attn_weights

# ----------------------------- 4. 训练与评估 -----------------------------
def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        history, edge, label = batch[0]
        history = [h.to(device) for h in history]
        edge = edge.to(device)
        label = label.to(device)
        optimizer.zero_grad()
        prob, _, _, _, _ = model(history, edge)
        loss = F.binary_cross_entropy(prob, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for batch in dataloader:
            history, edge, label = batch[0]
            history = [h.to(device) for h in history]
            edge = edge.to(device)
            prob, _, _, _, _ = model(history, edge)
            preds.append(prob.cpu().item())
            truths.append(label.cpu().item())
    auc = roc_auc_score(np.array(truths), np.array(preds))
    auprc = average_precision_score(np.array(truths), np.array(preds))
    return auc, auprc

# ----------------------------- 5. 解释模块 -----------------------------
def explain_edge(model, history_snapshots, edge, device):
    model.eval()
    edge = edge.to(device)
    model.zero_grad()
    prob, _, _, _, _ = model(history_snapshots, edge)
    prob.backward()
    grad_norm = None
    if hasattr(model.gcn.conv2, 'lin') and hasattr(model.gcn.conv2.lin, 'weight'):
        if model.gcn.conv2.lin.weight.grad is not None:
            grad_norm = model.gcn.conv2.lin.weight.grad.norm().item()
    elif hasattr(model.gcn.conv2, 'weight'):
        if model.gcn.conv2.weight.grad is not None:
            grad_norm = model.gcn.conv2.weight.grad.norm().item()
    
    if grad_norm is not None:
        time_importance = np.array([grad_norm] * len(history_snapshots))
        time_importance = time_importance / (time_importance.sum() + 1e-8)
    else:
        time_importance = np.ones(len(history_snapshots)) / len(history_snapshots)
    
    print(f"时间快照重要性: {time_importance}")
    try:
        from torch_geometric.explain import GNNExplainer
        print(f"结构解释: 对边 ({edge[0].item()}, {edge[1].item()}) 的关键子图识别可使用 GNNExplainer")
    except ImportError:
        print("GNNExplainer 未安装")
    return time_importance

def load_edges_file(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    with open(file_path, 'r') as f:
        first_line = f.readline().strip()
        parts = first_line.split()
        n_cols = len(parts)
    if n_cols == 3:
        df = pd.read_csv(file_path, sep='\s+', header=None, names=['src', 'dst', 'timestamp'])
    elif n_cols == 4:
        df = pd.read_csv(file_path, sep='\s+', header=None, names=['src', 'dst', 'weight', 'timestamp'])
        df = df[['src', 'dst', 'timestamp']]
    else:
        raise ValueError(f"无法识别的列数: {n_cols}，请确保文件至少有3列")
    
    if df['timestamp'].dtype in [np.int64, np.int32]:
        sample_val = df['timestamp'].iloc[0]
        if sample_val > 1e12:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        else:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    else:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        if df['timestamp'].isna().any():
            raise ValueError("时间戳解析失败")
    
    df = df.dropna(subset=['timestamp'])
    df = df[df['src'] != df['dst']]
    df = df.reset_index(drop=True)
    print(f"成功加载 {len(df)} 条边，时间范围 {df['timestamp'].min()} 至 {df['timestamp'].max()}")
    print(f"唯一时间戳数量: {df['timestamp'].nunique()}")
    return df

def select_time_bin_adaptive(edge_df, min_snapshots=4, try_bins=['H', 'D', 'W', 'M']):
    best_bin = None
    best_snapshots = []
    max_snapshots = 0
    for bin_size in try_bins:
        try:
            snapshots = build_snapshot_sequence_unified(edge_df, time_bin_size=bin_size)
            num = len(snapshots)
            print(f"尝试分桶 '{bin_size}' -> 生成 {num} 个快照")
            if num >= min_snapshots:
                print(f"选择分桶 '{bin_size}'，快照数 {num}")
                return bin_size, snapshots
            if num > max_snapshots:
                max_snapshots = num
                best_bin = bin_size
                best_snapshots = snapshots
        except Exception as e:
            print(f"分桶 '{bin_size}' 失败: {e}")
            continue
    if max_snapshots < 2:
        return None, []
    print(f"警告：未能达到 {min_snapshots} 个快照，将使用能产生最多快照的分桶 '{best_bin}'（{max_snapshots} 个）")
    return best_bin, best_snapshots

# ----------------------------- 6. 主程序 -----------------------------
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data_file = r"./data/aves-sparrow-social.edges"
    edge_df = load_edges_file(data_file)

    bin_size, snapshots = select_time_bin_adaptive(edge_df, min_snapshots=4, try_bins=['H', 'D', 'W', 'M'])
    
    if bin_size is None or len(snapshots) < 2:
        print("由于时间分桶无法生成足够快照，将按边数顺序分割成 4 个连续快照")
        snapshots = build_snapshots_by_split(edge_df, num_snapshots=4)
        if len(snapshots) < 2:
            raise RuntimeError("无法生成至少2个快照")
        print(f"按边数分割后生成 {len(snapshots)} 个快照")
    
    T = len(snapshots)
    print(f"最终快照数量: {T}")

    if T >= 5:
        window = min(3, T-2)
    elif T == 4:
        window = 2   
    else:  # T <= 3
        window = 1
    # 最终检查
    if window >= T - 1:
        window = max(1, T-2)
    print(f"滑动窗口大小: {window}")

    train_dataset, test_dataset = build_train_test_dataset(snapshots, window)
    print(f"训练样本数: {len(train_dataset)}, 测试样本数: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=lambda x: x)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=lambda x: x)

    node_feat_dim = snapshots[0].x.shape[1]
    model = DynamicModel(
        node_feat_dim=node_feat_dim,
        gcn_hidden=64,
        gcn_out=32,
        lstm_hidden=32,
        mlp_hidden=64
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 50
    for epoch in range(epochs):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        if (epoch+1) % 10 == 0:
            train_auc, train_auprc = evaluate(model, train_loader, device)
            print(f"Epoch {epoch+1:3d}, Loss: {loss:.4f}, Train AUC: {train_auc:.4f}, Train AUPRC: {train_auprc:.4f}")

    final_auc, final_auprc = evaluate(model, test_loader, device)
    print(f"\n最终测试 AUC: {final_auc:.4f}, 最终测试 AUPRC: {final_auprc:.4f}")

    if len(test_dataset) > 0:
        sample_history, sample_edge, _ = test_dataset[0]
        sample_history = [h.to(device) for h in sample_history]
        sample_edge = sample_edge.to(device)
        print("\n--- 解释示例（测试集） ---")
        time_imp = explain_edge(model, sample_history, sample_edge, device)
        print("解释完成")
    else:
        print("测试集为空，无法进行解释示例。")