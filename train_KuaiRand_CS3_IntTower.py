# +
# ! which python
import numpy as np
import pandas as pd
import torch
import torchvision
import random
import time
import os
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


if __name__ == "__main__":
    ###########################
    ###Params
    ###########################
    embedding_dim = 32
    epoch = 1
    batch_size = 2048
    dropout = 0.5
    l2 = 1e-5
    seed = 1024
    lr = 0.0002
    dnn_hidden_units = (300, 300, 128)
    rank_dnn_hidden_units=(512, 512, 256, 128)
    
    ckpt_name = "P3R_IntTower_KuaiRand_0320_test.ckpt"

    setup_seed(seed)

    process_path = './data/KuaiRand-1K/'
    
    
    device = 'cpu'
    use_cuda = True
    if use_cuda and torch.cuda.is_available():
        print('cuda ready...')
        device = 'cuda:0'
        

        
    ###########################
    ###Pre Process
    ########################### 
    
    data,train,val,test = data_load(process_path + 'Processed_Data')
    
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
    
    user_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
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
    train_ih_seq = np.ones((len(train), 50), dtype=int)
    train_ih_mask = np.ones((len(train), 51), dtype=int)
    test_ih_seq = np.ones((len(test), 50), dtype=int)
    test_ih_mask = np.ones((len(test), 51), dtype=int)

    
    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)
    
    # model = IntTower(user_feature_columns, item_feature_columns, field_dim= 16,task='binary', 
    #                  dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2,
    #        seed=seed, device=device, user_head=4,item_head=4,
    #        user_filed_size=len(user_sparse_features) + len(user_varlen_features),
    #        item_filed_size=len(item_sparse_features) + len(item_varlen_features))
    model = P3R_IntTower(user_feature_columns, item_feature_columns, 
                         past_uid_emb_table, past_iid_emb_table, precise_uid_emb_table, precise_iid_emb_table,
                         cal_past_user=False, cal_past_item=False, cal_precise=True, is_cycle=False,
                         uid_key='user_id', iid_key='video_id', dnn_hidden_units=dnn_hidden_units, rank_dnn_hidden_units=rank_dnn_hidden_units, 
                         field_dim= 16, task='binary', dnn_dropout=dropout, l2_reg_dnn=l2, l2_reg_embedding=l2,
                         seed=seed, device=device, user_head=4,item_head=4,
                         user_filed_size=len(user_sparse_features),
                         item_filed_size=len(item_sparse_features))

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

    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4))
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4))




