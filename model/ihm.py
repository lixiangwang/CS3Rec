from model.base_tower import BaseTower
from model.dual_tower import DualTower
from model.p3r_dual_tower import P3R_DualTower
from preprocessing.inputs import combined_dnn_input, compute_input_dim
from layers.core import DNN
from layers.core import DNN_P3R
import torch
import torch.nn as nn
import torch.nn.functional as F
from preprocessing.utils import Cosine_Similarity
from preprocessing.utils import col_score
from preprocessing.utils import col_score_2
from preprocessing.utils import single_score
from layers.interaction import SENETLayer
from layers.interaction import LightSE

# +
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, key_masks):
    d_k = Q.size(-1)
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    
    key_masks = key_masks.unsqueeze(1)  # [B,1,T]
    attn_scores = attn_scores.masked_fill(key_masks == 0., -2 ** 32 + 1)
    
    attn_weights = F.softmax(attn_scores, dim=-1)
    return torch.matmul(attn_weights, V)

class InContextLearning(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.dense_Q = nn.Linear(embedding_dim, embedding_dim)
        self.dense_K = nn.Linear(embedding_dim, embedding_dim)
        

#         nn.init.normal_(self.dense_Q.weight, mean=0, std=0.001)
#         nn.init.normal_(self.dense_K.weight, mean=0, std=0.001)
        
    def forward(self, queries, keys, values, key_masks):
        Q = self.dense_Q(queries)
        K = self.dense_K(keys)
        outputs = scaled_dot_product_attention(Q, K, values, key_masks)
        return outputs.sum(dim=1)

class MultiHeadIHM(nn.Module):
    def __init__(self, embedding_dim, num_experts,device='cpu'):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            InContextLearning(embedding_dim) for _ in range(num_experts)
        ])
        self.gate_layer = nn.Linear(embedding_dim * 2, 1)
#         nn.init.normal_(self.gate_layer.weight, mean=0, std=0.001)
        
        
        self.to(device)

    def forward(self, q_emb, ih_emb, masks):
        q_emb_ori = q_emb
        q_emb = q_emb.unsqueeze(1)
        merge_emb = torch.cat([ih_emb, q_emb], dim=1)
        
        experts_outputs = []
        gates_inputs = []
        for expert in self.experts:
            expert_output = expert(q_emb, merge_emb, merge_emb, masks)
            gate_input = torch.cat([expert_output, q_emb_ori], dim=-1)
            experts_outputs.append(expert_output)
            gates_inputs.append(gate_input)
        
        experts_outputs = torch.stack(experts_outputs, dim=-1)  # [batch_size,num_units,num_experts]
        gates_inputs = torch.stack(gates_inputs, dim=1)         
        

        gate_logits = self.gate_layer(gates_inputs).squeeze(-1)  # [batch_size, num_experts]
        gate_weights = F.softmax(gate_logits, dim=1)            # [batch_size, num_experts]
        
        
        fusion_res = torch.matmul(
            experts_outputs, 
            gate_weights.unsqueeze(-1)
        ).squeeze(-1)
        
        return fusion_res


# class IHM(BaseTower):
#     """IHM模型
#        https://dl.acm.org/doi/pdf/10.1145/3637528.3671588
#     """
#     def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns,gamma=1, dnn_use_bn=True,
#                  dnn_hidden_units=(300, 300, 128), dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,
#                  dnn_dropout = 0, init_std=0.0001, seed=124, experts=3,task='binary', device='cpu', gpus=None):
#         super(IHM, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
#                                     l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
#                                     device=device, gpus=gpus)

#         if len(user_dnn_feature_columns) > 0:
#             self.user_dnn = DNN(compute_input_dim(user_dnn_feature_columns), dnn_hidden_units,
#                                 activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
#                                 use_bn=dnn_use_bn, init_std=init_std, device=device)
#             self.user_dnn_embedding = None

#         if len(item_dnn_feature_columns) > 0:
#             self.item_dnn = DNN(compute_input_dim(item_dnn_feature_columns), dnn_hidden_units,
#                                 activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
#                                 use_bn=dnn_use_bn, init_std=init_std, device=device)
#             self.item_dnn_embedding = None

#         self.gamma = gamma
#         self.l2_reg_embedding = l2_reg_embedding
#         self.seed = seed
#         self.task = task
#         self.device = device
#         self.gpus = gpus
#         self.dnn_hidden_units = dnn_hidden_units
#         self.experts = experts

#         self.user_filed_size = 4
#         self.item_filed_size = 2

#         self.User_SE = SENETLayer(self.user_filed_size, 3, seed, device)
#         self.Item_SE = SENETLayer(self.item_filed_size, 3, seed, device)


#     def forward(self, inputs, ih_list, ih_mask):
        
#         user_sparse_embedding_list, user_dense_value_list = \
#                 self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)


#         user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)


#         self.user_dnn_embedding = self.user_dnn(user_dnn_input)


        
#         item_sparse_embedding_list, item_dense_value_list = \
#                 self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)


#         item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)

#         self.item_dnn_embedding = self.item_dnn(item_dnn_input)
        
        
#         #compute IHM learning
#         ih_seq_emb = self.user_embedding_dict['userid'](ih_list.long())
#         ihm_layer = MultiHeadIHM(self.dnn_hidden_units[-1], self.experts,self.device)
#         ih_fusion_emb = ihm_layer(self.item_dnn_embedding, ih_seq_emb, ih_mask)
        
        
#         score = Cosine_Similarity(self.user_dnn_embedding, ih_fusion_emb, gamma=self.gamma)
#         output = self.out(score)
#         return output, self.user_dnn_embedding, self.item_dnn_embedding
# -

class IHM_DAT(DualTower):
    """IHM模型
       https://dl.acm.org/doi/pdf/10.1145/3637528.3671588
    """
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, ih_emb_name="userid", gamma=1, dnn_use_bn=True,
                 dnn_hidden_units=(300, 300, 32), aug_embedding_dim=32, dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,
                 dnn_dropout = 0, init_std=0.0001, seed=124, experts=3,task='binary', device='cpu', gpus=None):
        super(IHM_DAT, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
                                    l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)

        if len(user_dnn_feature_columns) > 0:

            self.user_dnn = DNN(compute_input_dim(user_dnn_feature_columns) + aug_embedding_dim, dnn_hidden_units,
                                activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, device=device)
            self.user_dnn_embedding = None

        if len(item_dnn_feature_columns) > 0:
            self.item_dnn = DNN(compute_input_dim(item_dnn_feature_columns) + aug_embedding_dim, dnn_hidden_units,
                                activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, device=device)
            self.item_dnn_embedding = None

        self.gamma = gamma
        self.l2_reg_embedding = l2_reg_embedding
        self.seed = seed
        self.task = task
        self.device = device
        self.gpus = gpus
        self.user_aug_vector = None
        self.item_aug_vector = None
        self.experts = experts
        self.dnn_hidden_units = dnn_hidden_units
        self.ih_emb_name = ih_emb_name
        self.aug_embedding_dim = aug_embedding_dim

        self.user_filed_size = 2
        self.item_filed_size = 2

        self.User_SE = SENETLayer(self.user_filed_size, 3, seed, device)
        self.Item_SE = SENETLayer(self.item_filed_size, 3, seed, device)



    def forward(self, inputs,ih_list, ih_mask):
        if len(self.user_dnn_feature_columns) > 0:
            user_sparse_embedding_list, user_dense_value_list = \
                self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)



            
            # self.user_aug_vector = nn.Parameter(torch.rand(user_sparse_embedding_list[-1].shape)).to(self.device)
            # self.user_aug_vector = nn.Parameter(torch.rand(user_sparse_embedding_list[0].shape)).to(self.device)
            # self.user_aug_vector = torch.rand(user_sparse_embedding_list[-1].shape).cuda()
            self.user_aug_vector = nn.Parameter(torch.rand(inputs.shape[0],self.aug_embedding_dim)).to(self.device)
            self.user_aug_vector = self.user_aug_vector.unsqueeze(1)


            user_sparse_embedding_list.append(self.user_aug_vector.detach())
            user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)
            
            # print('user_dnn_input',user_dnn_input)

            self.user_dnn_embedding = self.user_dnn(user_dnn_input)


        if len(self.item_dnn_feature_columns) > 0:
            item_sparse_embedding_list, item_dense_value_list = \
                self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)

            # self.item_aug_vector = nn.Parameter(torch.rand(item_sparse_embedding_list[-1].shape)).to(self.device)
            # self.item_aug_vector = nn.Parameter(torch.rand(item_sparse_embedding_list[0].shape)).to(self.device)
            # self.item_aug_vector = torch.rand(item_sparse_embedding_list[-1].shape).cuda()
            self.item_aug_vector = nn.Parameter(torch.rand(inputs.shape[0],self.aug_embedding_dim)).to(self.device)
            self.item_aug_vector = self.item_aug_vector.unsqueeze(1)

            item_sparse_embedding_list.append(self.item_aug_vector.detach())
            item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)
            # print(item_dnn_input.shape)
            self.item_dnn_embedding = self.item_dnn(item_dnn_input)
            
            # print('user_dnn_input',item_dnn_input)
            
        
        #compute IHM learning
        ih_seq_emb = self.user_embedding_dict[self.ih_emb_name](ih_list.long())
        ihm_layer = MultiHeadIHM(self.dnn_hidden_units[-1], self.experts,self.device)
        ih_fusion_emb = ihm_layer(self.item_dnn_embedding, ih_seq_emb, ih_mask)
        


        if len(self.user_dnn_feature_columns) > 0 and len(self.item_dnn_feature_columns) > 0:
            score = Cosine_Similarity(self.user_dnn_embedding, ih_fusion_emb, gamma=self.gamma)
            output = self.out(score)
            return output, self.user_dnn_embedding, \
                   ih_fusion_emb, self.user_aug_vector,self.item_aug_vector

        elif len(self.user_dnn_feature_columns) > 0:
            return self.user_dnn_embedding

        elif len(self.item_dnn_feature_columns) > 0:
            return ih_fusion_emb

        else:
            raise Exception("input Error! user and item feature columns are empty.")


# +
class P3R_IHM_DAT(P3R_DualTower):
    """IHM模型
       https://dl.acm.org/doi/pdf/10.1145/3637528.3671588
    """
    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, past_uid_emb_table,past_iid_emb_table,
                 precise_uid_emb_table,precise_iid_emb_table,cal_past_user=False,cal_past_item=False,cal_precise=False,is_cycle=False,add_noise=False,uid_key='userid',iid_key='adgroup_id',
                 gamma=1, dnn_use_bn=True,dnn_hidden_units=(300, 300, 32), rank_dnn_hidden_units=(512, 512, 256, 128),aug_embedding_dim=32,uid_nunique = 1000001,iid_nunique = 100001,
                 dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,dnn_dropout = 0, init_std=0.0001, seed=124, experts=3,task='binary', device='cpu', gpus=None):
        super(P3R_IHM_DAT, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
                                    l2_reg_embedding=l2_reg_embedding, init_std=init_std, seed=seed, task=task,
                                    device=device, gpus=gpus)

        user_al_vec_dim,item_al_vec_dim,precise_al_dim = 0,0,0
        if cal_past_user:
            user_al_vec_dim += dnn_hidden_units[-1]
        if cal_past_item:
            item_al_vec_dim += dnn_hidden_units[-1]
        if cal_precise:
            user_al_vec_dim += rank_dnn_hidden_units[-2]
            item_al_vec_dim += rank_dnn_hidden_units[-2]
            precise_al_dim = rank_dnn_hidden_units[-2]
            
            
            

        self.user_dnn = DNN_P3R(compute_input_dim(user_dnn_feature_columns) + aug_embedding_dim, dnn_hidden_units,user_al_vec_dim,
                                precise_al_dim,activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, is_cycle=is_cycle, device=device)
        self.user_dnn_embedding = None

       
        self.item_dnn = DNN_P3R(compute_input_dim(item_dnn_feature_columns) + aug_embedding_dim, dnn_hidden_units,item_al_vec_dim,
                                precise_al_dim,activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, is_cycle=is_cycle, device=device)
        
        self.rank_dnn = DNN_P3R(compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns), 
                                rank_dnn_hidden_units,al_vec_dim = 0,precise_al_dim = precise_al_dim, activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, is_cycle=False, device=device)
        
        self.dnn_linear = nn.Linear(rank_dnn_hidden_units[-1], 1, bias=False).to(device)
        
        self.item_dnn_embedding = None

        self.gamma = gamma
        self.l2_reg_embedding = l2_reg_embedding
        self.seed = seed
        self.task = task
        self.device = device
        self.gpus = gpus
        self.user_aug_vector = None
        self.item_aug_vector = None
        self.experts = experts
        self.dnn_hidden_units = dnn_hidden_units
        self.aug_embedding_dim = aug_embedding_dim
        
        self.uid_key = uid_key
        self.iid_key = iid_key
        
        self.past_uid_emb_table = past_uid_emb_table.to(device)
        self.past_iid_emb_table = past_iid_emb_table.to(device)
        self.precise_uid_emb_table = precise_uid_emb_table.to(device)
        self.precise_iid_emb_table = precise_iid_emb_table.to(device)
        
        self.cal_past_user = cal_past_user
        self.cal_past_item = cal_past_item
        self.cal_precise = cal_precise
        
        
        self.user_aug_emb_table = nn.Embedding(uid_nunique,aug_embedding_dim).to(device)
        nn.init.normal_(self.user_aug_emb_table.weight, mean=0, std=init_std)
        

        self.item_aug_emb_table = nn.Embedding(iid_nunique,aug_embedding_dim).to(device)
        nn.init.normal_(self.item_aug_emb_table.weight, mean=0, std=init_std)

       





    def forward(self, inputs,ih_list, ih_mask,y):
        
        
        ######################
        #get ui key
        ######################
        batch_users = inputs[:, self.feature_index[self.uid_key][0]:self.feature_index[self.uid_key][1]].long()
        batch_items = inputs[:, self.feature_index[self.iid_key][0]:self.feature_index[self.iid_key][1]].long()
        
        batch_users = batch_users.squeeze()
        batch_items = batch_items.squeeze()

        ######################
        #get T-1
        ######################
        past_user_emb_prev = self.past_uid_emb_table(batch_users)
        past_item_emb_prev = self.past_iid_emb_table(batch_items)
        precise_user_emb_prev = self.precise_uid_emb_table(batch_users)
        precise_item_emb_prev = self.precise_iid_emb_table(batch_items)
        
        self.user_aug_vector = self.user_aug_emb_table(batch_users)
        self.item_aug_vector = self.item_aug_emb_table(batch_items)
        
        ######################
        #compute double-tower
        ######################
        #user
        
        user_sparse_embedding_list, user_dense_value_list = \
            self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)

            
#         self.user_aug_vector = nn.Parameter(torch.rand(batch_users.shape[0],self.aug_embedding_dim)).to(self.device)

        self.user_aug_vector = self.user_aug_vector.unsqueeze(1)
        user_sparse_embedding_list.append(self.user_aug_vector.detach())

        user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)
            
        if self.cal_past_user and not self.cal_precise:
            self.user_dnn_embedding,_ = self.user_dnn(user_dnn_input,past_al_vec = past_user_emb_prev)
        elif not self.cal_past_user and self.cal_precise:
            self.user_dnn_embedding,_ = self.user_dnn(user_dnn_input,precise_al_vec = precise_user_emb_prev)
        elif self.cal_past_user and self.cal_precise:
            self.user_dnn_embedding,_ = self.user_dnn(user_dnn_input,past_al_vec = past_user_emb_prev,precise_al_vec = precise_user_emb_prev)
        else:
            self.user_dnn_embedding,_ = self.user_dnn(user_dnn_input)
            


        
        item_sparse_embedding_list, item_dense_value_list = \
            self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)

#         self.item_aug_vector = nn.Parameter(torch.rand(batch_items.shape[0],self.aug_embedding_dim)).to(self.device)
        self.item_aug_vector = self.item_aug_vector.unsqueeze(1)
        item_sparse_embedding_list.append(self.item_aug_vector.detach())
        item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)
           
        if self.cal_past_item and not self.cal_precise:
            self.item_dnn_embedding,_ = self.item_dnn(item_dnn_input,past_al_vec = past_item_emb_prev)
        elif not self.cal_past_item and self.cal_precise:
            self.item_dnn_embedding,_ = self.item_dnn(item_dnn_input,precise_al_vec = precise_item_emb_prev)
        elif self.cal_past_item and self.cal_precise:
            self.item_dnn_embedding,_ = self.item_dnn(item_dnn_input,past_al_vec = past_item_emb_prev,precise_al_vec = precise_item_emb_prev)
        else:
            self.item_dnn_embedding,_ = self.item_dnn(item_dnn_input)
            
            
        #compute IHM learning
        ih_seq_emb = self.user_embedding_dict[self.uid_key](ih_list.long())
        ihm_layer = MultiHeadIHM(self.dnn_hidden_units[-1], self.experts,self.device)
        ih_fusion_emb = ihm_layer(self.item_dnn_embedding, ih_seq_emb, ih_mask)
        
        
        score = Cosine_Similarity(self.user_dnn_embedding, ih_fusion_emb, gamma=self.gamma)
        output = self.out(score)
        
        
        
        ######################
        #save past
        ######################
        if isinstance(y, torch.Tensor):
            label_mask = (y.view(-1) == 1)
            acti_batch_users = batch_users[label_mask]
            acti_batch_items = batch_items[label_mask]


            if self.cal_past_user:   
                if torch.all(past_user_emb_prev == 0).item():
                    past_user_save_slide = self.item_dnn_embedding.detach()
                else:
                    past_user_save_slide = 0.8 * past_user_emb_prev.detach() + 0.2 * self.item_dnn_embedding.detach()

                acti_past_user_emb = past_user_save_slide[label_mask]



                #grouping_avg
                acti_unique_uids, acti_user_inverse_indices = torch.unique(acti_batch_users, return_inverse=True)
                sum_acti_past_user_embs = torch.zeros((len(acti_unique_uids), acti_past_user_emb.size(1)), dtype=acti_past_user_emb.dtype, device=acti_past_user_emb.device)
                sum_acti_past_user_embs.index_add_(0, acti_user_inverse_indices, acti_past_user_emb)

                acti_past_user_counts = torch.bincount(acti_user_inverse_indices, minlength=len(acti_unique_uids)).float().view(-1, 1)
                mean_acti_past_user_embs = sum_acti_past_user_embs / acti_past_user_counts

                self.past_uid_emb_table.weight[acti_unique_uids] = mean_acti_past_user_embs

            if self.cal_past_item:
                if torch.all(past_item_emb_prev == 0).item():
                    past_item_save_slide = self.user_dnn_embedding.detach()
                else:
                    past_item_save_slide = 0.8 * past_item_emb_prev.detach() + 0.2 * self.user_dnn_embedding.detach()

                acti_past_item_emb = past_item_save_slide[label_mask]


                #grouping_avg
                acti_unique_iids, acti_item_inverse_indices = torch.unique(acti_batch_items, return_inverse=True)
                sum_acti_past_item_embs = torch.zeros((len(acti_unique_iids), acti_past_item_emb.size(1)), dtype=acti_past_item_emb.dtype, device=acti_past_item_emb.device)
                sum_acti_past_item_embs.index_add_(0, acti_item_inverse_indices, acti_past_item_emb)

                acti_past_item_counts = torch.bincount(acti_item_inverse_indices, minlength=len(acti_unique_iids)).float().view(-1, 1)
                mean_acti_past_item_embs = sum_acti_past_item_embs / acti_past_item_counts

                self.past_iid_emb_table.weight[acti_unique_iids] = mean_acti_past_item_embs
                
        
        ######################
        #compute rank model
        ######################
        
        user_sparse_embedding_list_rank, user_dense_value_list_rank = \
            self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict_rank)


        user_dnn_input_rank = combined_dnn_input(user_sparse_embedding_list_rank, user_dense_value_list_rank)

        item_sparse_embedding_list_rank, item_dense_value_list_rank = \
            self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict_rank)


        item_dnn_input_rank = combined_dnn_input(item_sparse_embedding_list_rank, item_dense_value_list_rank)

      
        dnn_input = torch.cat([user_dnn_input_rank,item_dnn_input_rank], -1)
        dnn_output,save_layer = self.rank_dnn(dnn_input)
        rank_logit = self.dnn_linear(dnn_output)
        rank_output = self.out_rank(rank_logit)
        
        ######################
        #save precise
        ######################
        if self.cal_precise:      
            #rolling
            if torch.all(precise_user_emb_prev == 0).item():
                precise_user_save_slide = save_layer.detach()
            else:
                precise_user_save_slide = 0.8 * precise_user_emb_prev.detach() + 0.2 * save_layer.detach()


            #grouping
            unique_uids, user_inverse_indices = torch.unique(batch_users, return_inverse=True)
            sum_precise_user_embs = torch.zeros((len(unique_uids), precise_user_save_slide.size(1)), dtype=precise_user_save_slide.dtype, device=precise_user_save_slide.device)
            sum_precise_user_embs.index_add_(0, user_inverse_indices, precise_user_save_slide)

            precise_user_counts = torch.bincount(user_inverse_indices, minlength=len(unique_uids)).float().view(-1, 1)
            mean_precise_user_embs = sum_precise_user_embs / precise_user_counts

            self.precise_uid_emb_table.weight[unique_uids] = mean_precise_user_embs


            #rolling
            if torch.all(precise_item_emb_prev == 0).item():
                precise_item_save_slide = save_layer.detach()
            else:
                precise_item_save_slide = 0.8 * precise_item_emb_prev.detach() + 0.2 * save_layer.detach()


            #grouping
            unique_iids, item_inverse_indices = torch.unique(batch_items, return_inverse=True)
            sum_precise_item_embs = torch.zeros((len(unique_iids), precise_item_save_slide.size(1)), dtype=precise_item_save_slide.dtype, device=precise_item_save_slide.device)
            sum_precise_item_embs.index_add_(0, item_inverse_indices, precise_item_save_slide)

            precise_item_counts = torch.bincount(item_inverse_indices, minlength=len(unique_iids)).float().view(-1, 1)
            mean_precise_item_embs = sum_precise_item_embs / precise_item_counts

            self.precise_iid_emb_table.weight[unique_iids] = mean_precise_item_embs
        

        return output, rank_output, self.user_dnn_embedding, ih_fusion_emb, self.user_aug_vector,self.item_aug_vector

