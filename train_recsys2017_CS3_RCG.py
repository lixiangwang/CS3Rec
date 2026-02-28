# +
# ! which python
import numpy as np
import pandas as pd
import torch
import torchvision
import random
import time
import os
import argparse
from scipy import stats
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from preprocessing.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from model.dssm import DSSM
from model.p3r_bes import P3R_BES
from model.wdm import WideDeep
from model.autoint import AutoInt
from model.dcn import DCN
from model.IntTower import IntTower
from model.ihm import IHM_DAT
from model.ihm import P3R_IHM_DAT
from deepctr_torch.callbacks import EarlyStopping, ModelCheckpoint
from data_process_utils import *

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


# -

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_var_feature(data, col):

    def split(x):
        return [int(i) for i in x.split('|')]
    
    var_feature = list(map(split, data[col].values))
    var_feature_length = np.array(list(map(len, var_feature)))
    max_len = max(var_feature_length)
    var_feature = pad_sequences(var_feature, maxlen=max_len, padding='post', )
    return var_feature, max_len

process_path = './data/RecSys2017/processed/'
data, train, val, test = data_load(process_path + 'recsys2017')
data = data.sort_index()
train = train.sort_index()
val = val.sort_index()
test = test.sort_index()
user_sparse_features, user_dense_features = \
        ['user_id', 'u_career_level_c', 'u_discipline_id_c', 'u_industry_id_c',
         'u_country_c', 'u_region_c', 'u_experience_n_entries_class_c', 'u_experience_years_experience_c',
         'u_experience_years_in_current_c',
         'u_edu_degree_c', 'u_wtcj_c', 'u_premium_c'], []
item_sparse_features, item_dense_features = \
    ['item_id', 'i_career_level_c', 'i_discipline_id_c', 'i_industry_id_c',
     'i_country_c', 'i_is_paid_c', 'i_region_c', 'i_latitude_c', 'i_longitude_c',
     'i_employment_c', 'i_created_at_c'], []


def get_seq_dict(data, train, val, test, max_length=50):
    data_dict, pad_id = {}, {}
    for f in item_sparse_features:
        data_dict[f] = data[f].tolist()
        pad_id[f] = max(data_dict[f]) + 1
    user_dict, seq_dict = {}, {f:[] for f in item_sparse_features}
    for idx, uid, label in tqdm(zip(list(range(len(data))), data['user_id'].tolist(), data['label'].tolist()), total=len(data)):
        if uid not in user_dict:
            user_dict[uid] = {f:[] for f in item_sparse_features}
        for f in item_sparse_features:
            tmp_l = [v for v in user_dict[uid][f][-max_length:]]
            while len(tmp_l) < max_length:
                tmp_l = tmp_l + [pad_id[f]] * (max_length - len(tmp_l))
            seq_dict[f].append(tmp_l)
        if label > 0:
            for f in item_sparse_features:
                d = data_dict[f][idx]
                save_l = user_dict[uid][f]
                save_l.append(d)
                if len(save_l) > max_length:
                    save_l = save_l[-max_length:]
                user_dict[uid][f] = save_l
    train_seq_dict, test_seq_dict, seqfeat2feat = {}, {}, {}
    for f in tqdm(item_sparse_features):
        train_seq_dict[f+'_list'] = np.array([seq_dict[f][i] for i in train.index.tolist()])
        test_seq_dict[f+'_list'] = np.array([seq_dict[f][i] for i in test.index.tolist()])
        seqfeat2feat[f+'_list'] = f
    train_mask = (train_seq_dict[f+'_list'] == pad_id[f]).astype(np.int64)
    train_ones_col = np.zeros((train_mask.shape[0], 1), dtype=train_mask.dtype)
    train_seq_dict['seq_mask'] = np.hstack((train_ones_col, train_mask))
    test_mask = (test_seq_dict[f+'_list'] == pad_id[f]).astype(np.int64)
    test_ones_col = np.zeros((test_mask.shape[0], 1), dtype=test_mask.dtype)
    test_seq_dict['seq_mask'] = np.hstack((test_ones_col, test_mask))
    return train_seq_dict, test_seq_dict, seqfeat2feat


seq_dict_file = os.path.join(process_path, 'seq_dict.pkl')
if os.path.exists(seq_dict_file):
    with open(seq_dict_file, 'rb') as handle:
        train_seq_dict, test_seq_dict, seqfeat2feat = pickle.load(handle)
else:
    train_seq_dict, test_seq_dict, seqfeat2feat = get_seq_dict(data, train, val, test)
    with open(seq_dict_file, 'wb') as handle:
        pickle.dump((train_seq_dict, test_seq_dict, seqfeat2feat), handle, protocol=pickle.HIGHEST_PROTOCOL)

parser = argparse.ArgumentParser(description='P3R_RCG_RecSys2017')
parser.add_argument('--seed', type=int, default=1020)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--dropout', type=float, default=0.3)
parser.add_argument('--l2', type=float, default=1e-5)
parser.add_argument('--mode', choices=['raw', 'cas', 'cts', 'cms', 'cs3'], required=True)
args, unknown = parser.parse_known_args()

if __name__ == "__main__":
    ###########################
    ###Params
    ###########################
    embedding_dim = 32
    epoch = 1
    batch_size = 2048
    dropout = args.dropout
    l2 = args.l2
    seed = args.seed
    lr = args.lr
    dnn_hidden_units = (300, 300, 128)
    rank_dnn_hidden_units=(512, 512, 256, 128)
    
    ckpt_name = "P3R_RCG_RecSys2017_0718_test.ckpt"

    setup_seed(seed)

    device = 'cpu'
    use_cuda = True
    if use_cuda and torch.cuda.is_available():
        print('cuda ready...')
        device = 'cuda:1'
        
    ###########################
    ###Pre Process
    ########################### 
    
    last_emb_dim = dnn_hidden_units[-1]
    rank_last_emb_dim = rank_dnn_hidden_units[-2]
    uid_nunique = data['user_id'].nunique() + 2
    iid_nunique = data['item_id'].nunique() + 2
    
    #定义P3R embedding
    past_uid_emb_table = torch.nn.Embedding(uid_nunique, last_emb_dim)
    torch.nn.init.constant_(past_uid_emb_table.weight, 0.0)
    past_uid_emb_table.weight.requires_grad = False

    past_iid_emb_table = torch.nn.Embedding(iid_nunique, last_emb_dim)
    torch.nn.init.constant_(past_iid_emb_table.weight, 0.0)
    past_iid_emb_table.weight.requires_grad = False

    precise_uid_emb_table = torch.nn.Embedding(uid_nunique, rank_last_emb_dim)
    torch.nn.init.constant_(precise_uid_emb_table.weight, 0.0)
    precise_uid_emb_table.weight.requires_grad = False

    precise_iid_emb_table = torch.nn.Embedding(iid_nunique, rank_last_emb_dim)
    torch.nn.init.constant_(precise_iid_emb_table.weight, 0.0)
    precise_iid_emb_table.weight.requires_grad = False


    ###########################
    ###Feature Columns Prepare
    ###########################
    sparse_features = user_sparse_features + item_sparse_features
    dense_features = user_dense_features + item_dense_features
    target = ['label']
    
    user_varlen_features = [('u_jobroles_s', 60000), ('u_edu_fieldofstudies_s', 100)]
    item_varlen_features = [('i_title_s', 60000), ('i_tags_s', 60000)]
    
    user_varlen_features_train = [(n, d) + get_var_feature(train, n) for n, d in user_varlen_features]
    item_varlen_features_train = [(n, d) + get_var_feature(train, n) for n, d in item_varlen_features]
    user_varlen_features_test = [(n, d) + get_var_feature(test, n) for n, d in user_varlen_features]
    item_varlen_features_test = [(n, d) + get_var_feature(test, n) for n, d in item_varlen_features]
    
    user_feature_columns = [SparseFeat('user_id', data['user_id'].nunique(), embedding_dim=last_emb_dim)] + \
                           [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(user_sparse_features[1:])] + \
                           [DenseFeat(feat, 1, ) for feat in user_dense_features]
    item_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(item_sparse_features)] + [DenseFeat(feat, 1, ) for feat in
                                                                               item_dense_features]

    user_varlen_feature_columns = [VarLenSparseFeat(SparseFeat(n, vocabulary_size=d, embedding_dim=embedding_dim),
                                                    maxlen=l, combiner='mean', length_name=None) for (n, d, _, l) in user_varlen_features_train]

    item_varlen_feature_columns = [VarLenSparseFeat(SparseFeat(n, vocabulary_size=d, embedding_dim=embedding_dim),
                                                    maxlen=l, combiner='mean', length_name=None) for (n, d, _, l) in item_varlen_features_train]
    user_feature_columns += user_varlen_feature_columns
    item_feature_columns += item_varlen_feature_columns
    
    
    train_model_input = {name: train[name] for name in sparse_features + dense_features}
    test_model_input = {name: test[name] for name in sparse_features + dense_features}
    for n, _, f, _ in user_varlen_features_train + item_varlen_features_train:
        train_model_input[n] = f
    for n, _, f, _ in user_varlen_features_test + item_varlen_features_test:
        test_model_input[n] = f

    ###########################
    ###Run Train
    ###########################

    
    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)
    
    enable_cas = args.mode in ['cas', 'cs3']
    enable_cts = args.mode in ['cts', 'cs3']
    enable_cms = args.mode in ['cms', 'cs3']
    
    model = P3R_BES(user_feature_columns, item_feature_columns, 
                    seqfeat2feat, past_uid_emb_table, past_iid_emb_table, precise_uid_emb_table, precise_iid_emb_table,
                    cal_past_user=enable_cts, cal_past_item=enable_cts, cal_precise=enable_cms, is_cycle=enable_cas, cts_ema_ratio=0.8, cms_ema_ratio=0.8,
                    uid_key='user_id', iid_key='item_id', dnn_hidden_units=dnn_hidden_units, rank_dnn_hidden_units=rank_dnn_hidden_units, 
                    dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2,
                    seed=seed, task='binary', device=device)
    

    model.compile("adam", "binary_crossentropy", metrics=['auc', 'accuracy', 'logloss']
                  , lr=lr)

    model.fit(train_model_input, train[target].values, ih_seq=train_seq_dict, ih_mask = train_seq_dict['seq_mask'],batch_size=batch_size,
              epochs=epoch, verbose=2, shuffle=False, callbacks=[mdckpt])

    
    
    ###########################
    ###Run Test
    ###########################
    
    model.load_state_dict(torch.load(ckpt_name))
    model.eval()
    pred_ts = model.predict(test_model_input, ih_seq=test_seq_dict, ih_mask = test_seq_dict['seq_mask'], batch_size=128)

    print(args, flush=True)
    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4), flush=True)
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4), flush=True)
    print(os.linesep)



