from model.base_tower import BaseTower
from model.p3r_tower import P3rTower
from preprocessing.inputs import combined_dnn_input, compute_input_dim

from layers.core import DNN,DNN_P3R
from layers.core import P3R_User_Fe_DNN,P3R_Item_Fe_DNN
import torch
import torch.nn as nn
from preprocessing.utils import Cosine_Similarity
from preprocessing.utils import col_score
from preprocessing.utils import fe_score
from preprocessing.utils import single_score
from layers.interaction import SENETLayer
from layers.interaction import LightSE

# +
class P3R_IntTower(P3rTower):

    def __init__(self, user_dnn_feature_columns, item_dnn_feature_columns, past_uid_emb_table,past_iid_emb_table,
                 precise_uid_emb_table,precise_iid_emb_table,cal_past_user=False,cal_past_item=False,cal_precise=False,is_cycle=False,add_noise=False,uid_key='userid',iid_key='adgroup_id',
                 gamma=1, dnn_use_bn=True,dnn_hidden_units=(300, 300, 128), rank_dnn_hidden_units=(512, 512, 256, 128),field_dim = 32, user_head=1,item_head=1, 
                 dnn_activation='relu', l2_reg_dnn=0, l2_reg_embedding=1e-5,dnn_dropout = 0, 
                 init_std=0.0001, seed=124, task='binary', device='cpu', gpus=None,user_filed_size = 1,item_filed_size = 1):
        super(P3R_IntTower, self).__init__(user_dnn_feature_columns, item_dnn_feature_columns,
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
        
        
        
        self.user_fe_dnn= P3R_User_Fe_DNN(compute_input_dim(user_dnn_feature_columns),field_dim, dnn_hidden_units,
                            user_al_vec_dim,precise_al_dim,activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                            use_bn=dnn_use_bn, user_head = user_head, init_std=init_std, is_cycle=is_cycle,device=device)
        self.user_dnn_embedding = None
            

        self.item_fe_dnn = P3R_Item_Fe_DNN(compute_input_dim(item_dnn_feature_columns), field_dim,dnn_hidden_units,
                            item_al_vec_dim,precise_al_dim,activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                            use_bn=dnn_use_bn, item_head = item_head,init_std=init_std, is_cycle=is_cycle, device=device)
        self.item_dnn_embedding = None
        
        self.rank_dnn = DNN_P3R(compute_input_dim(user_dnn_feature_columns) + compute_input_dim(item_dnn_feature_columns), 
                                rank_dnn_hidden_units,al_vec_dim = 0,precise_al_dim = precise_al_dim, activation=dnn_activation, l2_reg=l2_reg_dnn, dropout_rate=dnn_dropout,
                                use_bn=dnn_use_bn, init_std=init_std, is_cycle=False, device=device)
        
        self.dnn_linear = nn.Linear(rank_dnn_hidden_units[-1], 1, bias=False).to(device)
         

        self.gamma = gamma
        self.l2_reg_embedding = l2_reg_embedding
        self.seed = seed
        self.task = task
        self.device = device
        self.gpus = gpus
        self.uid_key = uid_key
        self.iid_key = iid_key
        
        self.past_uid_emb_table = past_uid_emb_table.to(device)
        self.past_iid_emb_table = past_iid_emb_table.to(device)
        self.precise_uid_emb_table = precise_uid_emb_table.to(device)
        self.precise_iid_emb_table = precise_iid_emb_table.to(device)
        
        self.cal_past_user = cal_past_user
        self.cal_past_item = cal_past_item
        self.cal_precise = cal_precise
        
        self.user_head = user_head
        self.item_head = item_head

        self.user_filed_size = user_filed_size
        self.item_filed_size = item_filed_size
        self.User_sim_non_local = LightSE(self.user_filed_size, seed, device)
        self.Item_sim_non_local = LightSE(self.item_filed_size,  seed, device)
        self.User_SE = SENETLayer(self.user_filed_size, 3, seed, device)
        self.Item_SE = SENETLayer(self.item_filed_size, 3, seed, device)
        self.field_dim = field_dim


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


        ######################
        #compute double-tower
        ######################
        #user
        user_sparse_embedding_list, user_dense_value_list = \
            self.input_from_feature_columns(inputs, self.user_dnn_feature_columns, self.user_embedding_dict)

        user_sparse_embedding = torch.cat(user_sparse_embedding_list, dim=1)
        User_sim_embedding = self.User_sim_non_local(user_sparse_embedding)
        sparse_dnn_input = torch.flatten(User_sim_embedding, start_dim=1)
        if(len(user_dense_value_list)>0):
            dense_dnn_input = torch.flatten(torch.cat(user_dense_value_list, dim=-1), start_dim=1)
            user_dnn_input = torch.cat([sparse_dnn_input, dense_dnn_input],axis=-1)
        else:
            user_dnn_input = sparse_dnn_input

        
        if self.cal_past_user and not self.cal_precise:
            self.user_fe_rep,self.user_dnn_embedding = self.user_fe_dnn(user_dnn_input,past_al_vec = past_user_emb_prev)
        elif not self.cal_past_user and self.cal_precise:
            self.user_fe_rep,self.user_dnn_embedding = self.user_fe_dnn(user_dnn_input,precise_al_vec = precise_user_emb_prev)
        elif self.cal_past_user and self.cal_precise:
            self.user_fe_rep,self.user_dnn_embedding = self.user_fe_dnn(user_dnn_input,past_al_vec = past_user_emb_prev,precise_al_vec = precise_user_emb_prev)
        else:
            self.user_fe_rep,self.user_dnn_embedding = self.user_fe_dnn(user_dnn_input)
            
        


        #item
        item_sparse_embedding_list, item_dense_value_list = \
            self.input_from_feature_columns(inputs, self.item_dnn_feature_columns, self.item_embedding_dict)


        item_sparse_embedding = torch.cat(item_sparse_embedding_list, dim=1)
        Item_sim_embedding = self.Item_sim_non_local(item_sparse_embedding)
        sparse_dnn_input = torch.flatten(Item_sim_embedding, start_dim=1)
        if(len(item_dense_value_list)>0):
            dense_dnn_input = torch.flatten(torch.cat(item_dense_value_list, dim=-1), start_dim=1)

            item_dnn_input = torch.cat([sparse_dnn_input, dense_dnn_input], axis=-1)
        else:

            item_dnn_input = sparse_dnn_input

        
        if self.cal_past_item and not self.cal_precise:
            self.item_fe_rep,self.item_dnn_embedding = self.item_fe_dnn(item_dnn_input,past_al_vec = past_item_emb_prev)
        elif not self.cal_past_item and self.cal_precise:
            self.item_fe_rep,self.item_dnn_embedding = self.item_fe_dnn(item_dnn_input,precise_al_vec = precise_item_emb_prev)
        elif self.cal_past_item and self.cal_precise:
            self.item_fe_rep,self.item_dnn_embedding = self.item_fe_dnn(item_dnn_input,past_al_vec = past_item_emb_prev,precise_al_vec = precise_item_emb_prev)
        else:
            self.item_fe_rep,self.item_dnn_embedding = self.item_fe_dnn(item_dnn_input)
            

        score = fe_score(self.user_fe_rep, self.item_fe_rep, self.user_head,\
                self.item_head,[self.field_dim,self.field_dim,self.field_dim],[self.field_dim,self.field_dim,self.field_dim])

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
                
                
        return output, rank_output, self.user_dnn_embedding, self.item_dnn_embedding


