import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import jieba
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
import os
import time
from sklearn.utils import class_weight

# 设置随机种子保证可复现性
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

print("="*60)
print("虚假信息检测系统")
print("="*60)

# 1. 数据加载和预处理 - 保留所有行
def load_and_preprocess_data(filepath, is_test=False):
    """加载数据并进行预处理，保留所有行"""
    print(f"加载数据: {filepath}")
    df = pd.read_csv(filepath)
    print(f"原始数据形状: {df.shape}")
    
    # 保存原始行数
    original_rows = len(df)
    
    # 检查缺失值
    text_nulls = df['text'].isnull().sum()
    if not is_test and 'label' in df.columns:
        label_nulls = df['label'].isnull().sum()
        print(f"缺失值检查 - text: {text_nulls}, label: {label_nulls}")
        df = df.dropna(subset=['text', 'label'])
    else:
        print(f"缺失值检查 - text: {text_nulls}")
        df = df.dropna(subset=['text'])
    
    print(f"删除缺失值后数据形状: {df.shape}")
    
    if not is_test and 'label' in df.columns:
        print(f"标签分布:\n{df['label'].value_counts()}")
        print(f"标签比例 (假/真): {df['label'].mean():.3f}")
    
    # 文本清洗函数 - 只进行基本清理，不过滤短文本
    def clean_text(text):
        if not isinstance(text, str):
            return ""
        # 去除URL
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # 去除邮箱
        text = re.sub(r'\S+@\S+', '', text)
        # 去除特殊字符但保留中文标点
        text = re.sub(r'[^\u4e00-\u9fa5\w\s。，！？：；""''、]', ' ', text)
        # 合并多个空格
        text = re.sub(r'\s+', ' ', text)
        # 去除前后空格
        text = text.strip()
        return text if len(text) > 0 else "<空文本>"
    
    df['text_cleaned'] = df['text'].apply(clean_text)
    
    # 记录清洗后的状态
    empty_texts = (df['text_cleaned'] == "<空文本>").sum()
    print(f"空文本数量: {empty_texts}")
    
    # 对于训练数据，如果标签分布不平衡，进行简单过采样
    if not is_test and 'label' in df.columns:
        label_counts = df['label'].value_counts()
        if label_counts.min() / label_counts.max() < 0.5:
            print("检测到类别不平衡，进行简单过采样...")
            # 找到少数类
            minority_class = label_counts.idxmin()
            minority_df = df[df['label'] == minority_class]
            # 复制少数类样本以达到平衡
            oversample_factor = int(label_counts.max() / label_counts.min()) - 1
            if oversample_factor > 0:
                oversampled = pd.concat([minority_df] * oversample_factor, ignore_index=True)
                df = pd.concat([df, oversampled], ignore_index=True)
                print(f"过采样后数据形状: {df.shape}")
    
    print(f"最终用于处理的数据形状: {df.shape}")
    return df

# 2. 改进的词汇表构建
class TextProcessor:
    """改进的文本处理器"""
    def __init__(self, max_vocab_size=15000, max_len=120):
        self.max_vocab_size = max_vocab_size
        self.max_len = max_len
        self.word2idx = {}
        self.idx2word = {}
        self.vocab_size = 0
        
    def build_vocab(self, texts, min_freq=1):  # 降低min_freq以保留更多词汇
        """构建词汇表"""
        print("构建词汇表...")
        all_words = []
        
        for text in texts:
            if text == "<空文本>":
                continue
            # 使用jieba分词
            words = jieba.lcut(text)
            # 不过滤单个字符，让模型学习
            all_words.extend(words)
        
        if len(all_words) == 0:
            # 如果所有文本都为空，添加一些基本词汇
            all_words = ['的', '是', '在', '了', '和', '有']
        
        # 统计词频
        word_counts = Counter(all_words)
        print(f"原始词汇数量: {len(word_counts)}")
        
        # 过滤低频词（现在min_freq=1，保留所有词）
        filtered_words = {word: count for word, count in word_counts.items() if count >= min_freq}
        print(f"过滤后词汇数量 (词频>={min_freq}): {len(filtered_words)}")
        
        # 选择最常见的词，但不超过max_vocab_size
        most_common_words = Counter(filtered_words).most_common(min(self.max_vocab_size - 2, len(filtered_words)))
        
        # 构建词汇表
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        
        idx = 2
        for word, count in most_common_words:
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            idx += 1
        
        self.vocab_size = len(self.word2idx)
        print(f"最终词汇表大小: {self.vocab_size}")
        
    def text_to_sequence(self, text):
        """将文本转换为索引序列"""
        if text == "<空文本>":
            # 对于空文本，返回全为UNK的序列
            return [1] * self.max_len
        
        words = jieba.lcut(text)
        
        sequence = []
        for word in words:
            idx = self.word2idx.get(word, 1)  # 1是<UNK>的索引
            sequence.append(idx)
        
        # 填充或截断到固定长度
        if len(sequence) >= self.max_len:
            return sequence[:self.max_len]
        else:
            return sequence + [0] * (self.max_len - len(sequence))

# 3. 改进的数据集类
class CompleteOutputDataset(Dataset):
    def __init__(self, df, text_processor=None, is_test=False):
        self.df = df.copy()  # 保存完整数据框
        self.text_processor = text_processor
        self.is_test = is_test
        self.texts = df['text_cleaned'].tolist()
        self.ids = df['id'].tolist() if 'id' in df.columns else list(range(len(df)))
        
        if not is_test and 'label' in df.columns:
            self.labels = df['label'].tolist()
        else:
            self.labels = None
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # 转换为序列
        sequence = self.text_processor.text_to_sequence(text)
        
        item = {
            'text': torch.LongTensor(sequence),
            'original_idx': idx,  # 保存原始索引
            'id': self.ids[idx] if self.ids is not None else idx
        }
        
        # 如果是训练数据且有标签，添加标签
        if not self.is_test and self.labels is not None:
            item['label'] = torch.FloatTensor([self.labels[idx]])
        
        return item

# 4. 稳定的CNN模型
class StableFakeNewsCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=200, num_filters=128, 
                 filter_sizes=[2, 3, 4, 5], dropout=0.5):
        super(StableFakeNewsCNN, self).__init__()
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 多个卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim, 
                out_channels=num_filters, 
                kernel_size=fs,
                padding=fs//2
            ) for fs in filter_sizes
        ])
        
        # BatchNorm层
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        # 计算全连接层的输入维度
        fc_input_dim = num_filters * 2 * len(filter_sizes)
        
        print(f"全连接层输入维度: {fc_input_dim}")
        
        # 全连接网络
        self.fc_layers = nn.Sequential(
            nn.Linear(fc_input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.8),
            
            nn.Linear(128, 1)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """改进的权重初始化"""
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.embedding.weight[0])  # padding_idx
        
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(conv.bias)
            
        for layer in self.fc_layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        
        # 嵌入层
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)
        
        # 卷积层 + BatchNorm + ReLU
        conv_results = []
        for conv, bn in zip(self.convs, self.batch_norms):
            conv_out = conv(embedded)
            conv_out = bn(conv_out)
            conv_out = F.relu(conv_out)
            
            # 全局平均池化和最大池化
            avg_pool = F.adaptive_avg_pool1d(conv_out, 1).squeeze(2)
            max_pool = F.adaptive_max_pool1d(conv_out, 1).squeeze(2)
            
            # 拼接平均和最大池化
            pooled = torch.cat([avg_pool, max_pool], dim=1)
            conv_results.append(pooled)
        
        # 拼接所有卷积结果
        if len(conv_results) > 1:
            cat = torch.cat(conv_results, dim=1)
        else:
            cat = conv_results[0]
        
        # 通过全连接层
        out = self.fc_layers(cat)
        out = torch.sigmoid(out)
        
        return out

# 5. 训练函数
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in dataloader:
        texts = batch['text'].to(device)
        labels = batch['label'].to(device)
        
        # 前向传播
        outputs = model(texts)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        # 收集预测结果
        preds = (outputs > 0.5).float()
        all_preds.extend(preds.cpu().detach().numpy())
        all_labels.extend(labels.cpu().detach().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, f1

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            texts = batch['text'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, f1

# 6. Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

# 7. 主训练函数
def train_model():
    """训练模型主函数"""
    print("\n" + "="*60)
    print("步骤1: 训练模型")
    print("="*60)
    
    # 参数设置
    BATCH_SIZE = 64
    EPOCHS = 15
    LEARNING_RATE = 0.001
    EMBEDDING_DIM = 200
    MAX_LEN = 120
    MAX_VOCAB_SIZE = 15000
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 加载训练数据
    train_filepath = r"D:\BaiduNetdiskDownload\train+testa\train.csv"
    print(f"训练数据路径: {train_filepath}")
    
    df = load_and_preprocess_data(train_filepath, is_test=False)
    
    # 2. 构建词汇表
    text_processor = TextProcessor(max_vocab_size=MAX_VOCAB_SIZE, max_len=MAX_LEN)
    text_processor.build_vocab(df['text_cleaned'].tolist(), min_freq=1)
    
    # 保存词汇表信息
    vocab_info = {
        'word2idx': text_processor.word2idx,
        'idx2word': text_processor.idx2word,
        'vocab_size': text_processor.vocab_size,
        'max_len': text_processor.max_len,
        'max_vocab_size': text_processor.max_vocab_size
    }
    torch.save(vocab_info, 'vocab_data.pth')
    print("✓ 词汇表已保存到: vocab_data.pth")
    
    # 3. 划分训练集和验证集
    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=SEED, stratify=df['label']
    )
    
    print(f"\n训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    
    # 4. 创建数据集和数据加载器
    train_dataset = CompleteOutputDataset(train_df, text_processor=text_processor)
    val_dataset = CompleteOutputDataset(val_df, text_processor=text_processor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 5. 初始化模型
    model = StableFakeNewsCNN(
        vocab_size=text_processor.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_filters=128,
        filter_sizes=[2, 3, 4, 5],
        dropout=0.5
    ).to(device)
    
    # 6. 定义损失函数和优化器
    criterion = FocalLoss(alpha=0.25, gamma=2.0).to(device)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    print(f"\n模型参数总量: {sum(p.numel() for p in model.parameters()):,}")
    print("开始训练...\n")
    
    # 7. 训练循环
    best_f1 = 0
    best_accuracy = 0
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # 训练
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # 验证
        val_loss, val_acc, val_f1 = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # 更新学习率
        scheduler.step(val_f1)
        
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{EPOCHS} ({epoch_time:.1f}s, 学习率: {current_lr:.6f})")
        print(f"  训练集 - 损失: {train_loss:.4f}, 准确率: {train_acc:.4f}, F1分数: {train_f1:.4f}")
        print(f"  验证集 - 损失: {val_loss:.4f}, 准确率: {val_acc:.4f}, F1分数: {val_f1:.4f}")
        
        # 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_accuracy = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'epoch': epoch,
                'model_config': {
                    'vocab_size': text_processor.vocab_size,
                    'embedding_dim': EMBEDDING_DIM,
                    'num_filters': 128,
                    'filter_sizes': [2, 3, 4, 5],
                    'dropout': 0.5
                }
            }, 'model_weights_complete.pth')
            print(f"  ✓ 保存最佳模型，F1: {val_f1:.4f}, 准确率: {val_acc:.4f}")
    
    print(f"\n✓ 训练完成，最佳F1分数: {best_f1:.4f}, 最佳准确率: {best_accuracy:.4f}")
    print(f"模型权重保存到: model_weights_complete.pth")
    
    return True

# 8. 预测测试集函数 - 保证完整输出
def predict_test_set():
    """预测测试集并保存结果，保证输入输出行数一致"""
    print("\n" + "="*60)
    print("步骤2: 预测测试数据（保证完整输出）")
    print("="*60)
    
    # 检查模型文件是否存在
    model_path = 'model_weights_complete.pth'
    if not os.path.exists(model_path):
        print(f"✗ 错误: 未找到模型权重文件 '{model_path}'")
        print("请先运行训练模型")
        return None
    
    if not os.path.exists('vocab_data.pth'):
        print("✗ 错误: 未找到词汇表文件 'vocab_data.pth'")
        print("请先运行训练模型")
        return None
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 加载测试数据 - 特别注意：不删除任何行
    test_filepath = r"D:\BaiduNetdiskDownload\train+testa\Atest.csv"
    print(f"测试数据路径: {test_filepath}")
    
    # 首先读取原始数据，保存所有行
    original_test_df = pd.read_csv(test_filepath)
    print(f"原始测试数据行数: {len(original_test_df)}")
    
    # 创建处理后的副本
    test_df = original_test_df.copy()
    
    # 确保有id列
    if 'id' not in test_df.columns:
        print("测试数据没有id列，将使用原始索引+1作为id")
        test_df['id'] = range(1, len(test_df) + 1)
    
    # 处理缺失值：填充而不是删除
    text_nulls = test_df['text'].isnull().sum()
    if text_nulls > 0:
        print(f"发现 {text_nulls} 个缺失文本，填充为'<空文本>'")
        test_df['text'] = test_df['text'].fillna('<空文本>')
    
    # 文本清洗
    def clean_text(text):
        if not isinstance(text, str):
            return "<空文本>"
        # 基本清理
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^\u4e00-\u9fa5\w\s。，！？：；""''、]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text if len(text) > 0 else "<空文本>"
    
    test_df['text_cleaned'] = test_df['text'].apply(clean_text)
    
    print(f"处理后测试数据行数: {len(test_df)}")
    print(f"空文本数量: {(test_df['text_cleaned'] == '<空文本>').sum()}")
    
    # 2. 加载词汇表数据
    print("加载词汇表数据...")
    vocab_info = torch.load('vocab_data.pth', map_location='cpu')
    
    # 3. 创建文本处理器
    text_processor = TextProcessor(
        max_vocab_size=vocab_info['max_vocab_size'],
        max_len=vocab_info['max_len']
    )
    text_processor.word2idx = vocab_info['word2idx']
    text_processor.idx2word = vocab_info['idx2word']
    text_processor.vocab_size = vocab_info['vocab_size']
    
    # 4. 创建测试数据集
    print("创建测试数据集...")
    test_dataset = CompleteOutputDataset(test_df, text_processor=text_processor, is_test=True)
    
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    # 5. 加载模型
    print("加载模型...")
    model_weights = torch.load(model_path, map_location=device)
    model_config = model_weights['model_config']
    
    model = StableFakeNewsCNN(
        vocab_size=model_config['vocab_size'],
        embedding_dim=model_config['embedding_dim'],
        num_filters=model_config['num_filters'],
        filter_sizes=model_config['filter_sizes'],
        dropout=model_config['dropout']
    ).to(device)
    
    model.load_state_dict(model_weights['model_state_dict'])
    model.eval()
    
    print(f"模型加载成功，验证集F1: {model_weights.get('val_f1', 'N/A'):.4f}")
    print(f"验证集准确率: {model_weights.get('val_acc', 'N/A'):.4f}")
    
    # 6. 进行预测 - 保存所有信息
    print("进行预测...")
    all_probabilities = []
    all_ids = []
    
    with torch.no_grad():
        for batch in test_loader:
            texts = batch['text'].to(device)
            
            # 获取预测概率
            outputs = model(texts)
            probabilities = outputs.cpu().numpy().flatten()
            
            all_probabilities.extend(probabilities.tolist())
            all_ids.extend(batch['id'].cpu().numpy().tolist())
    
    # 7. 验证数据完整性
    print(f"\n预测完成，共得到 {len(all_probabilities)} 条预测结果")
    print(f"原始数据行数: {len(test_df)}")
    
    if len(all_probabilities) != len(test_df):
        print(f"警告: 预测结果数量 ({len(all_probabilities)}) 与数据行数 ({len(test_df)}) 不一致")
        print("将使用id匹配来确保完整性")
    
    # 8. 创建完整的结果DataFrame
    print("创建结果文件...")
    
    # 首先创建一个包含所有id的结果DataFrame
    results_df = pd.DataFrame({
        'id': test_df['id'].tolist(),
        'prob': [0.5] * len(test_df)  # 默认概率0.5
    })
    
    # 用实际预测结果填充
    for id_val, prob in zip(all_ids, all_probabilities):
        results_df.loc[results_df['id'] == id_val, 'prob'] = prob
    
    # 检查是否有未匹配的id
    unmatched_ids = set(test_df['id']) - set(all_ids)
    if unmatched_ids:
        print(f"警告: 有 {len(unmatched_ids)} 个id未匹配到预测结果")
        print(f"示例未匹配id: {list(unmatched_ids)[:5]}")
    
    # 按id排序
    results_df = results_df.sort_values('id').reset_index(drop=True)
    
    # 9. 保存结果到CSV文件
    output_file = 'test_predictions_complete.csv'
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\n✓ 预测完成！")
    print(f"结果已保存到: {output_file}")
    print(f"输出文件行数: {len(results_df)}")
    
    # 统计预测结果
    print("\n预测结果统计:")
    print(f"平均概率: {results_df['prob'].mean():.4f}")
    print(f"最大概率: {results_df['prob'].max():.4f}")
    print(f"最小概率: {results_df['prob'].min():.4f}")
    print(f"中位数概率: {results_df['prob'].median():.4f}")
    
    # 显示概率分布
    print(f"\n概率分布:")
    for threshold in [0.2, 0.4, 0.5, 0.6, 0.8]:
        count = (results_df['prob'] >= threshold).sum()
        print(f"  概率≥{threshold}: {count}条 ({count/len(results_df)*100:.1f}%)")
    
    # 显示前几条结果
    print("\n前10条预测结果:")
    print(results_df.head(10).to_string())
    
    # 验证完整性
    print(f"\n完整性验证:")
    print(f"输入数据行数: {len(original_test_df)}")
    print(f"输出结果行数: {len(results_df)}")
    print(f"是否一致: {'是' if len(original_test_df) == len(results_df) else '否'}")
    
    if 'id' in original_test_df.columns:
        # 如果原始数据有id，检查id是否匹配
        original_ids = set(original_test_df['id'])
        result_ids = set(results_df['id'])
        missing_in_results = original_ids - result_ids
        extra_in_results = result_ids - original_ids
        
        if missing_in_results:
            print(f"结果中缺少的id数量: {len(missing_in_results)}")
        if extra_in_results:
            print(f"结果中多余的id数量: {len(extra_in_results)}")
    
    return results_df

# 9. 完整流程
def complete_pipeline():
    """完整训练和预测流程"""
    print("\n" + "="*60)
    print("虚假信息检测系统 - 保证完整输出")
    print("="*60)
    
    # 步骤1: 检查是否需要训练模型
    need_train = not (os.path.exists('model_weights_complete.pth') and os.path.exists('vocab_data.pth'))
    
    if need_train:
        print("未找到模型文件，开始训练新模型...")
        success = train_model()
        if not success:
            print("训练失败，退出程序")
            return
    else:
        print("找到已存在的模型文件，跳过训练步骤...")
    
    # 步骤2: 预测测试集
    print("\n开始预测测试集...")
    results = predict_test_set()
    
    if results is not None:
        print("\n" + "="*60)
        print("✓ 所有步骤完成！")
        print("="*60)
        print(f"最终结果文件: test_predictions_complete.csv")
        print(f"文件包含 {len(results)} 条记录的预测概率")
        print(f"ID列从 {results['id'].min()} 到 {results['id'].max()}")

# 主程序
if __name__ == "__main__":

    
    # 运行完整流程
    complete_pipeline()