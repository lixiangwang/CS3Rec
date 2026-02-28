# +
import numpy as np
import pandas as pd
import torch
import torchvision
import random
import time
import pickle
import sys
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from preprocessing.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from model.dnn import EulerNet_v2
from deepctr_torch.callbacks import EarlyStopping, ModelCheckpoint
from data_process_utils import *

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    

if __name__ == "__main__":
    embedding_dim = 32
    epoch = 1
    batch_size = 2048
    dropout = 0.0
    seed = 1024
    lr = 0.003
#     lr = 0.005
    max_length = 50
    reprocess_data = False

    ckpt_name = "EulerNet_TaoBaoAds_0219.ckpt"
    
#     if len(sys.argv) != 2:
#         print("Usage: python script.py <number>")
#         sys.exit(1)
    
#     seed = int(sys.argv[1])
    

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
        
            
    seqfeat2feat = {
        "adgroup_ids_list":'adgroup_id',
        "cate_ids_list":'cate_id',
        "campaign_ids_list":'campaign_id',
        "customers_list":'customer',
        "brands_list":'brand',
        "pids_list":'pid',
        
    }
        

    


    data,train,val,test = data_load(process_path + 'process_taobao_seq')
        
    

    with open(process_path + 'train_seq_dict.pkl', "rb") as f:
        train_seq_dict = pickle.load(f)
        

    with open(process_path + 'test_seq_dict.pkl', "rb") as f:
        test_seq_dict = pickle.load(f)
        
    
    
    ###########################
    ###Feature Columns Prepare
    ###########################
    user_sparse_features, user_dense_features = ['userid','cms_segid', 'cms_group_id','final_gender_code',
                                                 'age_level','pvalue_level','shopping_level','occupation',
                                                 'new_user_class_level',], []
    item_sparse_features, item_dense_features = ['adgroup_id', 'cate_id','campaign_id','customer',
                                                 'brand','pid'], ['price']
    target = ['clk_y']





    user_feature_columns =[SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(user_sparse_features)]
    item_feature_columns = [SparseFeat(feat, data[feat].nunique(), embedding_dim=embedding_dim)
                            for i, feat in enumerate(item_sparse_features)]
    
    



    train_model_input = {name: train[name] for name in sparse_features}
    test_model_input = {name: test[name] for name in sparse_features}
    
    ###########################
    ###Run Train
    ###########################

    mdckpt = ModelCheckpoint(filepath=ckpt_name, verbose=1, save_best_only=False, save_weights_only=True)

    model = EulerNet_v2(user_feature_columns, item_feature_columns, seqfeat2feat, embedding_dim=embedding_dim,field_num=len(user_feature_columns) + len(item_feature_columns) + len(seqfeat2feat.keys()),
                     dnn_hidden_units=(300, 256, 128), seed=seed, task='binary',device=device)

    model.compile("adam", "binary_crossentropy", metrics=['auc', 'accuracy', 'logloss']
                  , lr=lr)

    model.fit(train_model_input, train[target].values, ih_seq=train_seq_dict, ih_mask = train_seq_dict['seq_mask'],batch_size=batch_size,
              epochs=epoch, verbose=2, shuffle=False, callbacks=[mdckpt])
    
    
    ###########################
    ###Run Test
    ###########################
    
#     model.load_state_dict(torch.load(ckpt_name))
    model.eval()
    pred_ts = model.predict(test_model_input, ih_seq=test_seq_dict, ih_mask = test_seq_dict['seq_mask'],batch_size=batch_size)

    print("test LogLoss", round(log_loss(test[target].values, pred_ts), 4))
    print("test AUC", round(roc_auc_score(test[target].values, pred_ts), 4))


# +
# test LogLoss 0.2183
# test AUC 0.6945
