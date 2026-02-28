# +
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import random
import time
import pickle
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
from deepctr_torch.callbacks import EarlyStopping, ModelCheckpoint
from data_process_utils import *


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
# +
if __name__ == "__main__":
    embedding_dim = 32
    epoch = 1
    batch_size = 2048
    dropout = 0.5
    seed = 1020
    lr = 0.0015
    max_length = 50
    
    dnn_hidden_units = (300, 300, 128)
    rank_dnn_hidden_units=(512, 512, 256, 128)

    ckpt_name = "DSSM_TaoBaoAds_0728_cs3.ckpt"

    setup_seed(seed)

    profile_path = './data/TaobaoAd/raw_sample.csv'
    ad_path = './data/TaobaoAd/ad_feature.csv'
    user_path = './data/TaobaoAd/user_profile.csv'
    process_path = './data/Processed_Data/'


    sparse_features = ['userid', 'adgroup_id', 'pid', 'cms_segid', 'cms_group_id',
                       'final_gender_code','shopping_level', 'occupation', 'cate_id', 'campaign_id',
                       'customer','age_level', 'brand','pvalue_level','new_user_class_level']

    dense_features = ['price']



    device = 'cpu'
    use_cuda = True
    if use_cuda and torch.cuda.is_available():
        print('cuda ready...')
        device = 'cuda:1'


    data,train,val,test = data_load(process_path + 'process_taobao_seq')
    
    seqfeat2feat = {
        "adgroup_ids_list":'adgroup_id',
        "cate_ids_list":'cate_id',
        "campaign_ids_list":'campaign_id',
        "customers_list":'customer',
        "brands_list":'brand',
        "pids_list":'pid',
        
    }
        
        
    
    
    last_emb_dim = dnn_hidden_units[-1]
    rank_last_emb_dim = rank_dnn_hidden_units[-2]
    uid_nunique = data['userid'].nunique() + 1
    iid_nunique = data['adgroup_id'].nunique()
    
    #定义P3R embedding
    past_uid_emb_table = nn.Embedding(uid_nunique,last_emb_dim)
    nn.init.constant_(past_uid_emb_table.weight, 0.0)
    past_uid_emb_table.weight.requires_grad = False

    past_iid_emb_table = nn.Embedding(iid_nunique,last_emb_dim)
    nn.init.constant_(past_iid_emb_table.weight, 0.0)
    past_iid_emb_table.weight.requires_grad = False

    precise_uid_emb_table = nn.Embedding(uid_nunique,rank_last_emb_dim)
    nn.init.constant_(precise_uid_emb_table.weight, 0.0)
    precise_uid_emb_table.weight.requires_grad = False

    precise_iid_emb_table = nn.Embedding(iid_nunique,rank_last_emb_dim)
    nn.init.constant_(precise_iid_emb_table.weight, 0.0)
    precise_iid_emb_table.weight.requires_grad = False
    

    with open(process_path + 'train_seq_dict.pkl', "rb") as f:
        train_seq_dict = pickle.load(f)
        

    with open(process_path + 'test_seq_dict.pkl', "rb") as f:
        test_seq_dict = pickle.load(f)


    ###########################
    ###Feature Columns Prepare
    ###########################
    user_sparse_features, user_dense_features = ['cms_segid', 'cms_group_id','final_gender_code',
                                             'age_level','pvalue_level','shopping_level','occupation',
                                             'new_user_class_level',], []
    item_sparse_features, item_dense_features = ['adgroup_id', 'cate_id','campaign_id','customer',
                                                 'brand','pid'], ['price']
    target = ['clk_y']





    user_feature_columns = [SparseFeat('userid', uid_nunique, embedding_dim=embedding_dim)]+[SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(user_sparse_features)] + [DenseFeat(feat, 1, ) for feat in
                                                                               user_dense_features]
    item_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(item_sparse_features)] + [DenseFeat(feat, 1, ) for feat in
                                                                               item_dense_features]
    
    train_model_input = {name: train[name] for name in sparse_features + dense_features}
    test_model_input = {name: test[name] for name in sparse_features + dense_features}
    
    
    ###########################
    ###Run Train
    ###########################

    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)

    model = P3R_BES(user_feature_columns, item_feature_columns, seqfeat2feat,past_uid_emb_table,past_iid_emb_table,
                     precise_uid_emb_table,precise_iid_emb_table,cal_past_user=False,cal_past_item=False,cal_precise=False,is_cycle=False,add_noise=True,cts_ema_ratio=0.8,cms_ema_ratio=0.8,
                     uid_key='userid',iid_key='adgroup_id',dnn_hidden_units = dnn_hidden_units, rank_dnn_hidden_units=rank_dnn_hidden_units,seed=seed,task='binary',device=device)

    model.compile("adam", "binary_crossentropy", metrics=['auc', 'accuracy', 'logloss']
                  , lr=lr)

    model.fit(train_model_input, train[target].values, ih_seq=train_seq_dict, ih_mask = train_seq_dict['seq_mask'],batch_size=batch_size,
              epochs=epoch, verbose=2, shuffle=False, callbacks=[mdckpt])
    
    
    ###########################
    ###Run Test
    ###########################
    
    #model.load_state_dict(torch.load(ckpt_name))
    model.eval()
    pred_ts = model.predict(test_model_input, ih_seq=test_seq_dict, ih_mask = test_seq_dict['seq_mask'],batch_size=batch_size)

    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4))
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4))

###########################
# ##Run Train
# ##########################
