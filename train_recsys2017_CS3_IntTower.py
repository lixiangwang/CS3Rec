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
from model.P3R_IntTower import P3R_IntTower
from deepctr_torch.callbacks import EarlyStopping, ModelCheckpoint
from data_process_utils import *

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True



# -

def get_var_feature(data, col):

    def split(x):
        return [int(i) for i in x.split('|')]
    
    var_feature = list(map(split, data[col].values))
    var_feature_length = np.array(list(map(len, var_feature)))
    max_len = max(var_feature_length)
    var_feature = pad_sequences(var_feature, maxlen=max_len, padding='post', )
    return var_feature, max_len


parser = argparse.ArgumentParser(description='P3R_IntTower_RecSys2017')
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
    
    ckpt_name = "P3R_IntTower_RecSys2017_0303_test.ckpt"

    setup_seed(seed)

    process_path = './data/RecSys2017/processed/'
    
    
    device = 'cpu'
    use_cuda = True
    if use_cuda and torch.cuda.is_available():
        print('cuda ready...')
        device = 'cuda:0'
        

        
    ###########################
    ###Pre Process
    ########################### 
    
    data,train,val,test = data_load(process_path + 'recsys2017')
    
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
    
    user_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(user_sparse_features)] + [DenseFeat(feat, 1, ) for feat in
                                                                               user_dense_features]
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
    train_ih_seq = np.ones((len(train), 50), dtype=int)
    train_ih_mask = np.ones((len(train), 51), dtype=int)
    test_ih_seq = np.ones((len(test), 50), dtype=int)
    test_ih_mask = np.ones((len(test), 51), dtype=int)

    
    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)
    
    enable_cas = args.mode in ['cas', 'cs3']
    enable_cts = args.mode in ['cts', 'cs3']
    enable_cms = args.mode in ['cms', 'cs3']
    model = P3R_IntTower(user_feature_columns, item_feature_columns, 
                         past_uid_emb_table, past_iid_emb_table, precise_uid_emb_table, precise_iid_emb_table,
                         cal_past_user=enable_cts, cal_past_item=enable_cts, cal_precise=enable_cms, is_cycle=enable_cas,
                         uid_key='user_id', iid_key='item_id', dnn_hidden_units=dnn_hidden_units, rank_dnn_hidden_units=rank_dnn_hidden_units, 
                         field_dim= 16, task='binary', dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2,
                         seed=seed, device=device, user_head=4,item_head=4,
                         user_filed_size=len(user_sparse_features) + len(user_varlen_features),
                         item_filed_size=len(item_sparse_features) + len(item_varlen_features))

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
