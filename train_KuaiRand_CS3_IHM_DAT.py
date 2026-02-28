# +
# ! which python
import numpy as np
import pandas as pd
import torch
import torchvision
import random
import time
import os
import sys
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

process_path = './data/KuaiRand-1K/'
data, train, val, test = data_load(process_path + 'Processed_Data')


def get_ih_list(data, train, val, test, max_length=50):
    pad_id = max(data['user_id']) + 1
    ih_dict, ih_list = {}, []
    for uid, iid, label in tqdm(zip(data['user_id'].tolist(), data['video_id'].tolist(), data['is_click'].tolist()), total=len(data)):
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

parser = argparse.ArgumentParser(description='P3R_IHM_KuaiRand')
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
    
    ckpt_name = "P3R_IHMDAT_KuaiRand_0320_test.ckpt"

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
    iid_nunique = data['video_id'].nunique() + 2
    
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
        ["user_id","user_active_degree","is_lowactive_period","is_live_streamer","is_video_author",
                       "follow_user_num_range","fans_user_num_range","friend_user_num_range","register_days_range",
                       "onehot_feat0","onehot_feat1","onehot_feat2","onehot_feat3","onehot_feat4",
                       "onehot_feat5","onehot_feat6","onehot_feat7","onehot_feat8","onehot_feat9",
                       "onehot_feat10","onehot_feat11","onehot_feat12","onehot_feat13","onehot_feat14",
                       "onehot_feat15","onehot_feat16","onehot_feat17"], []
    item_sparse_features, item_dense_features = \
        ["video_id","author_id","video_type","upload_dt",
                       "upload_type","visible_status","server_width","server_height","music_id","music_type"], ["counts","show_cnt","show_user_num","play_cnt","play_user_num","play_duration",
                        "complete_play_cnt","complete_play_user_num","valid_play_cnt","valid_play_user_num",
                        "long_time_play_cnt","long_time_play_user_num","short_time_play_cnt",
                        "short_time_play_user_num","play_progress","comment_stay_duration",
                        "like_cnt","like_user_num","click_like_cnt","double_click_cnt","cancel_like_cnt",
                         "cancel_like_user_num","comment_cnt","comment_user_num","direct_comment_cnt",
                         "reply_comment_cnt","delete_comment_cnt","delete_comment_user_num","comment_like_cnt",
                         "comment_like_user_num","follow_cnt","follow_user_num","cancel_follow_cnt",
                         "cancel_follow_user_num","share_cnt","share_user_num","download_cnt","download_user_num",
                         "report_cnt","report_user_num","reduce_similar_cnt","reduce_similar_user_num","collect_cnt",
                         "collect_user_num","cancel_collect_cnt","cancel_collect_user_num","direct_comment_user_num",
                         "reply_comment_user_num","share_all_cnt","share_all_user_num","outsite_share_all_cnt"]
    sparse_features = user_sparse_features + item_sparse_features
    dense_features = user_dense_features + item_dense_features
    target = ['is_click']
    
    user_feature_columns = [SparseFeat('user_id', data['user_id'].nunique(), embedding_dim=last_emb_dim)] + \
                           [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(user_sparse_features[1:])] + \
                           [DenseFeat(feat, 1, ) for feat in user_dense_features]
    item_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(item_sparse_features)] + [DenseFeat(feat, 1, ) for feat in
                                                                               item_dense_features]
    
    
    train_model_input = {name: train[name] for name in sparse_features + dense_features}
    test_model_input = {name: test[name] for name in sparse_features + dense_features}

    ###########################
    ###Run Train
    ###########################

    enable_cas = args.mode in ['cas', 'cs3']
    enable_cts = args.mode in ['cts', 'cs3']
    enable_cms = args.mode in ['cms', 'cs3']

    
    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)

    # model = IHM_DAT(user_feature_columns, item_feature_columns, experts=6, ih_emb_name="user_id",
    #                 dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2, seed=seed,
    #                 task='binary', device=device)
    model = P3R_IHM_DAT(user_feature_columns, item_feature_columns, 
                        past_uid_emb_table, past_iid_emb_table, precise_uid_emb_table, precise_iid_emb_table,
                        cal_past_user=enable_cts, cal_past_item=enable_cts, cal_precise=enable_cms, is_cycle=enable_cas,
                        uid_key='user_id', iid_key='video_id', aug_embedding_dim=last_emb_dim, uid_nunique=uid_nunique, iid_nunique=iid_nunique,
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
    pred_ts = model.predict(test_model_input, ih_seq=test_ih_seq, ih_mask = test_ih_mask, batch_size=100)
    
    print(args, flush=True)
    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4))
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4))
    sys.exit(0) 


