"""

"""

from model.base_tower import BaseTower,SeqTower
from preprocessing.inputs import combined_dnn_input, compute_input_dim
from preprocessing.inputs import SparseFeat, DenseFeat, VarLenSparseFeat
from layers.core import DNN
import torch
import torch.nn as nn
from preprocessing.utils import Cosine_Similarity
from preprocessing.utils import col_score
from preprocessing.utils import col_score_2
from preprocessing.utils import single_score
from layers.interaction import SENETLayer
from layers.interaction import LightSE
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from model.DCNv3 import *
from model.multi_loss_tower import MultiLossTower

class DNN_Model(BaseTower):
    """DNN模型"""
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, gamma=1, dnn_use_bn=True,
                 dnn_hidden_units=(300, 300, 128), dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,
                 dnn_dropout = 0, init_std=0.0001, seed=124, task='binary', device='cpu', gpus=None):
        super(DNN_Model, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
                                    l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)

        
        self.input_dnn_dim = compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns)
        
        self.dnn = DNN(self.input_dnn_dim, dnn_hidden_units,
                       activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                       use_bn=dnn_use_bn, init_std=init_std, device=device)
        
        
        self.dnn_linear = nn.Linear(dnn_hidden_units[-1], 1, bias=False).to(device)
        
       

        self.gamma = gamma
        self.l2_reg_embedding = l2_reg_embedding
        self.seed = seed
        self.task = task
        self.device = device
        self.gpus = gpus



    def forward(self, inputs,ih_list, ih_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, user_dense_value_list = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)


            user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)




        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, item_dense_value_list = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)


            item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)
 
    
        dnn_input = torch.cat([user_dnn_input,item_dnn_input], -1)
        #print(dnn_input.shape[-1])
        dnn_output = self.dnn(dnn_input)
        logit = self.dnn_linear(dnn_output)
        
    

        output = self.out(logit)
    
        return output,None,None


class BST_Model(SeqTower):
    """BST模型"""
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, seqfeat2feat,gamma=1, dnn_use_bn=True,
                 dnn_hidden_units=(300, 300, 128), dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,
                 dnn_dropout = 0, init_std=0.0001, seed=124, task='binary', device='cpu', nhead_v=2, dim_v=256, layer_v=1, gpus=None):
        super(BST_Model, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,seqfeat2feat,
                                    l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)
        
        self.seqfeat2feat = seqfeat2feat
        seq_feature_dim = len(seqfeat2feat) * 32
        # item_feature_dim = len([f for f in item_dnn_feature_columns if type(f) is not DenseFeat]) * 32
        # if seq_feature_dim != item_feature_dim:
        #     self.item_proj_seq = nn.Linear(item_feature_dim, seq_feature_dim, bias=True).to(device)
        # else:
        #     self.item_proj_seq = None
        dense_feature_dim = len([f for f in item_dnn_feature_columns if type(f) is DenseFeat])
        user_feature_dim = compute_input_dim(user_dnn_feature_columns)
        item_feature_dim = compute_input_dim(item_dnn_feature_columns)
        
        self.input_dnn_dim = user_feature_dim + item_feature_dim + 32*10 + seq_feature_dim*50
        # print(user_feature_dim, item_feature_dim, dense_feature_dim, seq_feature_dim, self.input_dnn_dim)
        
        self.dnn = DNN(self.input_dnn_dim, dnn_hidden_units,
                       activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                       use_bn=dnn_use_bn, init_std=init_std, device=device)
        
        encoder_layer = TransformerEncoderLayer(
            d_model=seq_feature_dim,
            nhead=nhead_v,
            dim_feedforward=dim_v,
            activation='relu',
            batch_first=True  
        )


        self.transformer_encoder = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=layer_v
        ).to(device)
        
        
        
        self.dnn_linear = nn.Linear(dnn_hidden_units[-1], 1, bias=False).to(device)

        self.gamma = gamma
        self.l2_reg_embedding = l2_reg_embedding
        self.seed = seed
        self.task = task
        self.device = device
        self.gpus = gpus

        
    def compute_seq_emb(self,ih_seq,feature_names):
        seq_features = []
        for feat in feature_names:
            feat_emb = self.item_embedding_dict[self.seqfeat2feat[feat]](ih_seq[feat].long())
            seq_features.append(feat_emb)
            
        return torch.cat(seq_features,-1)


    def forward(self, inputs,ih_seq,seq_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, user_dense_value_list = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)


            user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)
            
        
        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, item_dense_value_list = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)

            item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)    
            # item_dense_input = combined_dnn_input([], item_dense_value_list) if len(item_dense_value_list) > 0 else None
            
        
        merge_seq_emb = self.compute_seq_emb(ih_seq,self.ih_keys)
        
        target_item_info = item_dnn_input[:, :merge_seq_emb.shape[-1]]
        # target_item_info = combined_dnn_input(item_sparse_embedding_list, [])
        # if self.item_proj_seq:
        #     target_item_info = self.item_proj_seq(target_item_info)
        
        merge_token = torch.cat([target_item_info.unsqueeze(1),merge_seq_emb],1)
        seq_mask = seq_mask.bool()
        
        transformer_opt = self.transformer_encoder(merge_token, src_key_padding_mask=seq_mask)
        transformer_opt_flatten = transformer_opt.reshape(transformer_opt.shape[0],-1)
        
        
        #other_feature = torch.cat([user_dnn_input,item_dnn_input[:, merge_seq_emb.shape[-1]:]],-1)
        other_feature = torch.cat([user_dnn_input,item_dnn_input[:, :]],-1)
        # other_feature = torch.cat([user_dnn_input,item_dense_input],-1) if item_dense_input is not None else user_dnn_input
        
        dnn_input = torch.cat([other_feature,transformer_opt_flatten], -1)
        #dnn_input = other_feature
      
        
        dnn_output = self.dnn(dnn_input)
        logit = self.dnn_linear(dnn_output)
        


        output = self.out(logit)
    
        return output,None,None


class EulerInteractionLayer(nn.Module):
    def __init__(self, inshape, outshape,feature_dim, dropout_rate, init_std=0.0001, apply_norm=False):
        super().__init__()
        self.inshape, self.outshape = inshape, outshape
        self.feature_dim = feature_dim
        self.apply_norm = apply_norm


      
        if inshape == outshape:
            init_orders = torch.eye(inshape // self.feature_dim, outshape // self.feature_dim)
        else:
            init_orders = torch.softmax(torch.randn(inshape // self.feature_dim, outshape // self.feature_dim) / 0.01, dim = 0)
        
        self.inter_orders = nn.Parameter(init_orders)
        self.im = nn.Linear(inshape, outshape)
        nn.init.normal_(self.im.weight , mean = 0 , std = init_std)

        self.bias_lam = nn.Parameter(torch.randn(1, self.feature_dim, outshape // self.feature_dim) * 0.01)
        self.bias_theta = nn.Parameter(torch.randn(1, self.feature_dim, outshape // self.feature_dim) * 0.01)

        self.drop_ex = nn.Dropout(dropout_rate)
        self.drop_im = nn.Dropout(dropout_rate)
        self.norm_r = nn.LayerNorm([self.feature_dim])
        self.norm_p = nn.LayerNorm([self.feature_dim])
        

    def forward(self, complex_features):
        r, p = complex_features

        lam = r ** 2 + p ** 2 + 1e-8
        theta = torch.atan2(p, r)
        lam, theta = lam.reshape(lam.shape[0], -1, self.feature_dim), theta.reshape(theta.shape[0], -1, self.feature_dim)
        lam = 0.5 * torch.log(lam)
        lam, theta = torch.transpose(lam, -2, -1), torch.transpose(theta, -2, -1)
        lam, theta = self.drop_ex(lam), self.drop_ex(theta)
        lam, theta =  lam @ (self.inter_orders) + self.bias_lam,  theta @ (self.inter_orders) + self.bias_theta
        lam = torch.exp(lam)
        lam, theta = torch.transpose(lam, -2, -1), torch.transpose(theta, -2, -1)

        r, p = r.reshape(r.shape[0], -1), p.reshape(p.shape[0], -1)
        r, p = self.drop_im(r), self.drop_im(p)
        r, p = self.im(r), self.im(p)
        r, p = torch.relu(r), torch.relu(p)
        r, p = r.reshape(r.shape[0], -1, self.feature_dim), p.reshape(p.shape[0], -1, self.feature_dim)
        
        o_r, o_p =  r + lam * torch.cos(theta), p + lam * torch.sin(theta)
        o_r, o_p = o_r.reshape(o_r.shape[0], -1, self.feature_dim), o_p.reshape(o_p.shape[0], -1, self.feature_dim)
        if self.apply_norm:
            o_r, o_p = self.norm_r(o_r), self.norm_p(o_p)
        return o_r, o_p


# +
class EulerNet_v2(SeqTower):
    """EulerNet模型
        paper: https://arxiv.org/pdf/2304.10711
    
    """
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns,seqfeat2feat,embedding_dim,field_num,gamma=1, dnn_use_bn=True,
                 dnn_hidden_units=(300, 300, 128),dnn_activation='relu', length_dense=1,l2_reg_dnn=0, l2_reg_embedding=1e-5,
                 dnn_dropout = 0, init_std=0.0001, seed=124, task='binary', device='cpu', gpus=None):
        super(EulerNet_v2, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,seqfeat2feat,length_dense=length_dense,l2_reg_dnn=l2_reg_dnn,l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)

        
        self.input_dnn_dim = compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns)+len(seqfeat2feat.keys())*embedding_dim - length_dense + 1*embedding_dim
        
        
        
#         shape_list = [self.input_dnn_dim,1024,512,256,128]
        shape_list = [self.input_dnn_dim,self.input_dnn_dim,self.input_dnn_dim]
#         shape_list = [self.input_dnn_dim,self.input_dnn_dim,512,256,128]

        self.seqfeat2feat = seqfeat2feat
        self.embedding_dim = embedding_dim
        
        interaction_shapes = []
        for inshape, outshape in zip(shape_list[:-1], shape_list[1:]):
            interaction_shapes.append(EulerInteractionLayer(inshape, outshape, embedding_dim, dropout_rate = dnn_dropout, init_std=init_std, apply_norm=True))

        self.Euler_interaction_layers = nn.Sequential(*interaction_shapes).to(device)
        self.mu = nn.Parameter(torch.ones(1, field_num, 1)).to(device)
        


        self.reg = nn.Linear(shape_list[-1], 1).to(device)
        
        self.dense_token_mlp = nn.Linear(length_dense, embedding_dim).to(device)
        
        
        


        
        for name, tensor in self.reg.named_parameters():
            if 'weight' in name:
                nn.init.normal_(tensor, mean=0, std=init_std)
        
        for name, tensor in self.dense_token_mlp.named_parameters():
            if 'weight' in name:
                nn.init.normal_(tensor, mean=0, std=init_std)
                
    def compute_seq_emb(self,ih_seq,feature_names):
        seq_features = []
        for feat in feature_names:
            feat_emb = self.item_embedding_dict[self.seqfeat2feat[feat]](ih_seq[feat].long())
            seq_features.append(feat_emb)
            
        return torch.cat(seq_features,-1)

        
        

    def forward(self, inputs,ih_seq,seq_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, _ = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)
            
      
            
        
        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, item_dense_value_list = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)

#             item_sparse_input = combined_dnn_input(item_sparse_embedding_list, [])
  
            
    
        feature = torch.cat(user_sparse_embedding_list + item_sparse_embedding_list , dim=1)
        merge_seq_emb = self.compute_seq_emb(ih_seq,self.ih_keys)
        seq_feature = merge_seq_emb.mean(dim=1).view(-1, len(self.seqfeat2feat), self.embedding_dim)
        
        item_dense_value = item_dnn_input = combined_dnn_input([], item_dense_value_list)
     
        dense_token = self.dense_token_mlp(item_dense_value)
        dense_token = dense_token.unsqueeze(1)

        
         
        
        feature = torch.cat([seq_feature,feature,dense_token],1)

        
        r, p = self.mu * torch.cos(feature), self.mu * torch.sin(feature)
        o_r, o_p = self.Euler_interaction_layers((r, p))
        o_r, o_p = o_r.reshape(o_r.shape[0], -1), o_p.reshape(o_p.shape[0], -1)
        re, im = self.reg(o_r), self.reg(o_p)
        
#         re_opt, im_opt = self.reg_output(re),self.reg_output(im)
        
        
        logits = re + im
        output = torch.sigmoid(logits)
        
    
        return output,None,None


# +
class EulerNet(BaseTower):
    """EulerNet模型
        paper: https://arxiv.org/pdf/2304.10711
    
    """
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns,embedding_dim,field_num,gamma=1, dnn_use_bn=True,
                 dnn_hidden_units=(300, 300, 128),dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,
                 dnn_dropout = 0, init_std=0.0001, seed=124, task='binary', device='cpu', gpus=None):
        super(EulerNet, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
                                    l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)

        
        self.input_dnn_dim = compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns)
        
        
#         shape_list = [self.input_dnn_dim,1024,512,256,128]
#         shape_list = [self.input_dnn_dim,self.input_dnn_dim,self.input_dnn_dim]
        shape_list = [self.input_dnn_dim,300,128]
        
        interaction_shapes = []
        for inshape, outshape in zip(shape_list[:-1], shape_list[1:]):
            interaction_shapes.append(EulerInteractionLayer(inshape, outshape, embedding_dim, dropout_rate = dnn_dropout, init_std=init_std, apply_norm=True))

        self.Euler_interaction_layers = nn.Sequential(*interaction_shapes).to(device)
        self.mu = nn.Parameter(torch.ones(1, field_num, 1)).to(device)
        
#         self.reg = DNN(shape_list[-1], dnn_hidden_units,
#                activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
#                use_bn=dnn_use_bn, init_std=init_std, device=device)
        
#         self.reg_output = nn.Linear(dnn_hidden_units[-1], 1).to(device)

        self.reg = nn.Linear(shape_list[-1], 1).to(device)


#         dnn = DNN(shape_list[-1], dnn_hidden_units,
#                activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
#                use_bn=dnn_use_bn, init_std=init_std, device=device)
    
    
#         output_head = nn.Linear(dnn_hidden_units[-1], 1, bias=False).to(device)

        
#         self.reg = nn.Sequential(
#                     dnn,
#                     output_head
#                 )
        
        for name, tensor in self.reg.named_parameters():
            if 'weight' in name:
                nn.init.normal_(tensor, mean=0, std=init_std)
        
        

    def forward(self, inputs,ih_list, ih_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, _ = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)
            
      
            
        
        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, _ = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)

#             item_sparse_input = combined_dnn_input(item_sparse_embedding_list, [])
  
            
    
        feature = torch.cat(user_sparse_embedding_list + item_sparse_embedding_list , dim=1)

        
        r, p = self.mu * torch.cos(feature), self.mu * torch.sin(feature)
        o_r, o_p = self.Euler_interaction_layers((r, p))
        o_r, o_p = o_r.reshape(o_r.shape[0], -1), o_p.reshape(o_p.shape[0], -1)
        re, im = self.reg(o_r), self.reg(o_p)
        
#         re_opt, im_opt = self.reg_output(re),self.reg_output(im)
        
        
        logits = re + im
        output = torch.sigmoid(logits)
        
    
        return output,None,None


# -

class DCN_v3_Model(MultiLossTower):
    """DCNv3: Towards Next Generation Deep Cross Network for CTR Prediction
    
    """
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, emb_size,num_deep_cross_layers=2,
                 num_shallow_cross_layers=2,deep_net_dropout=0.1,shallow_net_dropout=0.3,num_heads=2, init_std=0.0001, 
                 seed=124, device='cpu'):
        super(DCN_v3_Model, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
                                    init_std=init_std, seed=seed,device=device)

        
        self.input_dnn_dim = compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns)
        
        self.DCNv3 = DCNv3(input_dim=self.input_dnn_dim,
                             embedding_dim=emb_size,    
                             num_deep_cross_layers=num_deep_cross_layers,
                             num_shallow_cross_layers=num_shallow_cross_layers,
                             deep_net_dropout=deep_net_dropout,
                             shallow_net_dropout=shallow_net_dropout,
                             layer_norm=True,
                             batch_norm=False,
                             num_heads=num_heads,
                             device=device)
        
        self.seed = seed
      
        self.device = device
       



    def forward(self, inputs,ih_list, ih_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, user_dense_value_list = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)


            user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)



        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, item_dense_value_list = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)


            item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)

    
    
        dnn_input = torch.cat([user_dnn_input,item_dnn_input], -1)
        
        dcn_v3_output = self.DCNv3(dnn_input)
        
        
    
        return dcn_v3_output["y_pred"],dcn_v3_output["y_d"],dcn_v3_output["y_s"]
