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
from model.dnn import DNN_Model
from model.dcn import DCN
from model.IntTower import IntTower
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


parser = argparse.ArgumentParser(description='DNN_RecSys2017')
parser.add_argument('--seed', type=int, default=1020)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--l2', type=float, default=1e-5)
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
    reprocess_data = False
    
    ckpt_name = "DNN_RecSys2017_0306_test.ckpt"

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
    
    model = DNN_Model(user_feature_columns, item_feature_columns, dnn_hidden_units=(512, 512, 256, 128), 
                      dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2,
                      seed=seed, task='binary',device=device)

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



