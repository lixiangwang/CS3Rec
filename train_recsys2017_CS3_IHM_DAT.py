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
# from tqdm.notebook import tqdm
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from preprocessing.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from model.dssm import DSSM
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


def get_ih_list(data, train, val, test, max_length=50):
    pad_id = max(data['user_id']) + 1
    ih_dict, ih_list = {}, []
    for uid, iid, label in tqdm(zip(data['user_id'].tolist(), data['item_id'].tolist(), data['label'].tolist()), total=len(data)):
        if iid not in ih_dict:
            ih_dict[iid] = []
        tmp_l = [i for i in ih_dict[iid]]
        if max_length is not None and max_length > 0:
            while len(tmp_l) < max_length:
                tmp_l = tmp_l + [pad_id] * (max_length - len(tmp_l))
        ih_list.append(tmp_l)
        if label > 0:
            ih_dict[iid].append(uid)
            if len(ih_dict[iid]) > max_length:
                ih_dict[iid] = ih_dict[iid][-max_length:]
    train_ih_seq = np.array([ih_list[i] for i in train.index.tolist()])
    train_ih_mask = (train_ih_seq != pad_id).astype(np.int64)
    test_ih_seq = np.array([ih_list[i] for i in test.index.tolist()])
    test_ih_mask = (test_ih_seq != pad_id).astype(np.int64)
    return (train_ih_seq, train_ih_mask), (test_ih_seq, test_ih_mask)

(train_ih_seq, train_ih_mask), (test_ih_seq, test_ih_mask) = get_ih_list(data, train, val, test)
# print(train_ih_seq, train_ih_mask)
# print(test_ih_seq, test_ih_mask)
train_ones_col = np.ones((train_ih_mask.shape[0], 1), dtype=train_ih_mask.dtype)
train_ih_mask = np.hstack((train_ih_mask, train_ones_col))
test_ones_col = np.ones((test_ih_mask.shape[0], 1), dtype=test_ih_mask.dtype)
test_ih_mask = np.hstack((test_ih_mask, test_ones_col))

parser = argparse.ArgumentParser(description='P3R_IHM_RecSys2017')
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
    
    ckpt_name = "P3R_IHMDAT_RecSys2017_0304_test.ckpt"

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
    user_sparse_features, user_dense_features = \
        ['user_id', 'u_career_level_c', 'u_discipline_id_c', 'u_industry_id_c',
         'u_country_c', 'u_region_c', 'u_experience_n_entries_class_c', 'u_experience_years_experience_c',
         'u_experience_years_in_current_c',
         'u_edu_degree_c', 'u_wtcj_c', 'u_premium_c'], []
    item_sparse_features, item_dense_features = \
        ['item_id', 'i_career_level_c', 'i_discipline_id_c', 'i_industry_id_c',
         'i_country_c', 'i_is_paid_c', 'i_region_c', 'i_latitude_c', 'i_longitude_c',
         'i_employment_c', 'i_created_at_c'], []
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
    model = P3R_IHM_DAT(user_feature_columns, item_feature_columns, 
                        past_uid_emb_table, past_iid_emb_table, precise_uid_emb_table, precise_iid_emb_table,
                        cal_past_user=enable_cts, cal_past_item=enable_cts, cal_precise=enable_cms, is_cycle=enable_cas,
                        uid_key='user_id', iid_key='item_id', aug_embedding_dim=last_emb_dim, uid_nunique=uid_nunique, iid_nunique=iid_nunique,
                        dnn_hidden_units=dnn_hidden_units, rank_dnn_hidden_units=rank_dnn_hidden_units, 
                        experts=6, dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2, seed=seed,
                        task='binary', device=device)
    

    model.compile("adam", "binary_crossentropy", metrics=['auc', 'accuracy', 'logloss']
                  , lr=lr)

    model.fit(train_model_input, train[target].values, ih_seq=train_ih_seq, ih_mask = train_ih_mask,batch_size=batch_size,
              epochs=epoch, verbose=2, shuffle=False, callbacks=[mdckpt])

    
    
    ###########################
    ###Run Test
    ###########################
    
    model.load_state_dict(torch.load(ckpt_name))
    model.eval()
    pred_ts = model.predict(test_model_input, ih_seq=test_ih_seq, ih_mask = test_ih_mask, batch_size=500)

    print(args, flush=True)
    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4), flush=True)
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4), flush=True)
    print(os.linesep)

