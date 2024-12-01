
import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
from Models.GFEF import GFEF
import json
import numpy as np
from utils import set_method
import argparse
import time
import torchvision.transforms as transforms
import warnings
warnings.filterwarnings("ignore")
from utils import eval_cus
import torch.nn.functional as F
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    
#(global_features_expertise, original_time_series, global_profile_feature_image, label)
class trainset(Dataset):
    def __init__(self, data):
        self.global_features_expertise = data[0]
        self.original_time_series = data[1]
        self.global_profile_feature_image=data[2]
        self.label = data[3]
        self.transform = transforms
    def __getitem__(self, index):
        global_features_expertise = self.global_features_expertise[index]
        original_time_series = self.original_time_series[index]
        label = self.label[index]
        global_profile_feature_image = self.global_profile_feature_image[index]
        return global_features_expertise,original_time_series,global_profile_feature_image,label
    def __len__(self):
        return len(self.label)

def get_files(path):
    with open(path, mode='r', encoding='utf-8') as file:
        data = file.read()
        data_dict = json.loads(data)
    return data_dict

def _jensen_shannon_reg(logit1, logit2, T=1.):
    """
    :param logit1:
    :param logit2: output of last classifier based on SoftPlus activation function
    :param T: Corresponding to \tau in paper
    :return:
    """
    prob1 = F.softmax(logit1/T, dim=1)
    prob2 = F.softmax(logit2/T, dim=1)
    mean_prob = 0.5 * (prob1 + prob2)
    logsoftmax = torch.log(mean_prob.clamp(min=1e-8))
    jsd = F.kl_div(logsoftmax, prob1, reduction='batchmean')
    jsd += F.kl_div(logsoftmax, prob2, reduction='batchmean')
    return jsd * 0.5

def valid_epoch(model, valid_loader_all, criterion, device,args=None,epoch=None,metric_dict=None,metric_dict_val_loss=None,metric_dict_all=None):
    model.eval()
    args.tag = 'test'
    acc_temp_all=[]
    for i,valid_loader in valid_loader_all.items():

        losses = []
        labels = []
        outs = []

        for idx, (global_features_expertise, original_time_series, global_profile_feature_image, label) in enumerate(valid_loader):
            global_features_expertise, original_time_series, global_profile_feature_image, label = global_features_expertise.to(device).float(), original_time_series.to(device).float(), global_profile_feature_image.to(device).float(), label.to(device).float()

            label = torch.squeeze(label.long())
            x = (original_time_series, global_features_expertise, global_profile_feature_image)

            out, _ = model(x)
            loss = criterion(out, label)
            losses.append(loss.item())
            labels += list(label.cpu().numpy())

            out = out.detach().cpu().numpy()
            out = np.argmax(out, axis=1)
            outs = np.concatenate((outs, out), axis=0)

        metric_dict_ep = eval_cus(labels, outs)
        acc_temp_all.append(metric_dict_ep['accuracy'])

        metric_dict_all[i][epoch]=metric_dict_ep

        if args.record:
            json_record_metric = json.dumps(metric_dict_all, indent=4)
            with open(args.save_path + '/metric_dict_'+args.train_sheet+args.save_metric_name + '.json', 'w') as json_file:
                json_file.write(json_record_metric)

    accuracy=np.mean(acc_temp_all)

    if accuracy>args.best_acc:
        args.best_acc=accuracy

    return accuracy, np.mean(losses)


def train_epoch(model, train_loader, optimizer, criterion, device,scheduler,Label_model=None):
    model.train()

    args.tag ='train'
    loss_train=[]
    for idx, (global_features_expertise, original_time_series, global_profile_feature_image, label) in enumerate(train_loader):
        global_features_expertise, original_time_series, global_profile_feature_image, label = global_features_expertise.to(device).float(), original_time_series.to(device).float(), global_profile_feature_image.to(device).float(), label.to(device).float()

        label = torch.squeeze(label.long())

        x = (original_time_series,global_features_expertise,global_profile_feature_image)
        optimizer.zero_grad()

        out, logits_normal = model(x)

        loss_intermediate_classifiers=0
        if args.data_source_quality:
            for logit in logits_normal:
                if logit!=None:
                    loss_intermediate_classifiers+=criterion(logit,label)
                    loss_intermediate_classifiers+=_jensen_shannon_reg(logit,out)
        loss_cross_entropy=criterion(out, label)
        loss = loss_cross_entropy+loss_intermediate_classifiers
        loss.backward()
        optimizer.step()
        loss_train.append(loss_cross_entropy.item())
    return np.mean(loss_train)
def train(model, train_loader, test_loader, optimizers, criterion, device, epochs,  print_step,scheduler=None,args=None,metric_dict_all=None):
    metric_dict = {}
    metric_dict_val_loss = {}
    loss_train_best=100
    for epoch in range(epochs):

        loss_train=train_epoch(model, train_loader, optimizers, criterion, device,scheduler)
        if loss_train<loss_train_best:
            loss_train_best=loss_train
            if args.save_model:
                torch.save(model.state_dict(), args.save_path + '/checkpoint_best.pth')
        
        with torch.no_grad():
            """
            We report the best metrics of each methods in all epochs
            """
            accuracy, loss = valid_epoch(model, test_loader, criterion, device,args=args,epoch=epoch,metric_dict=metric_dict,metric_dict_val_loss=metric_dict_val_loss,metric_dict_all=metric_dict_all)
        if args.DEBUG:
            if (epoch + 1) % print_step == 0:
                print("Epoch %d validation loss is %.4f and validation metrics is %.4f" % (epoch + 1, loss, accuracy))
                # time.sleep(400)

def main(args,ablation,tag,seed_):
    args.dataset = 'AircraftWingSGS'
    args.save_path = './AircraftWingEXP_' + str(seed_) + '/' + args.dataset
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    Offline_experiment_groups_all=['EXPG1','EXPG2','EXPG3','EXPG4']
    current_groupID_dict={v:i for i,v in enumerate(Offline_experiment_groups_all)}
    args.current_groupID_dict=current_groupID_dict
    args.current_groupID_dict_index={v:i for v,i in enumerate(Offline_experiment_groups_all)}
    args.Offline_experiment_groups_all=Offline_experiment_groups_all
    base_path = './Data/' + args.dataset
    trainloader_all={}
    testloader_all = {}

    args.batch_size_test=2048*2

    mean_all={}
    std_all={}
    args.mean_all=mean_all
    args.std_all=std_all
    for current_group in Offline_experiment_groups_all:
        #Strain gauge sequence in static strength test from the IOT web server
        original_time_series = np.load(base_path + '/original_time_series_' + current_group + '.npy', allow_pickle=True)
        #twelve global expert features through feature engineering (please refer to Data_process/Expertise12GlobalFeatures.py)
        global_features_expertise  = np.load(base_path + '/global_features_expertise_' + current_group + '.npy', allow_pickle=True)
        labels = np.load(base_path + '/labels_' + current_group + '.npy', allow_pickle=True)
        global_profile_feature_image = np.load(base_path + '/global_profile_feature_image_' + current_group + '.npy', allow_pickle=True)

        data_all_curent_experiment = (torch.from_numpy(global_features_expertise),torch.from_numpy(original_time_series),  torch.from_numpy(global_profile_feature_image),
                      torch.from_numpy(labels.astype('int32')))
        mean_all[current_group] = np.nanmean(global_features_expertise)
        std_all[current_group] = np.nanstd(global_features_expertise)

        data_all_curent_experiment = trainset(data_all_curent_experiment)
        print('global_features_expertise',global_features_expertise.shape[0])
        if global_features_expertise.shape[0]>5000:
            args.batch_size_train=1024
        elif global_features_expertise.shape[0]>1000:
            args.batch_size_train = 512
        else:
            args.batch_size_train = 128
        trainloader_all[current_group]=DataLoader(data_all_curent_experiment, batch_size=args.batch_size_train, shuffle=True)
        testloader_all[current_group]=DataLoader(data_all_curent_experiment, batch_size=args.batch_size_test, shuffle=False)

    nb_classes = 4
    args.num_class = nb_classes
    args.best_acc = -1
    args.var_num = 1
    args.sequence_length = original_time_series.shape[-1]
    args.data_shape = (original_time_series.shape[-1], 1)
    args.expert_in_dim = global_features_expertise.shape[-1]


    if torch.cuda.is_available():
        device = 'cuda:0'
    else:
        device ='cpu'


    args.device=device
    print('device is ', device)

    #Ablation studies
    args.img_only=ablation['img_only']
    args.expert_only=ablation['expert_only']
    args.ts_only=ablation['ts_only']
    args.ts_img=ablation['ts_img']
    args.ts_expert=ablation['ts_expert']
    args.ts_img_expert=ablation['ts_img_expert']
    args.Self_Attention=ablation['Self_Attention']
    args.Hypergraph_Attention =ablation['Hypergraph_Attention ']
    args.Key_Embedding=ablation['Key_Embedding']
    args.Dynamic_Hyperedges=ablation['Dynamic_Hyperedges']
    args.RWHC=ablation['RWHC']
    args.fature_quality=ablation['fature_quality']
    args.data_source_quality=ablation['data_source_quality']


    #compare with different fusion methods
    args.CNN_Fusion = ablation['CNN_Fusion']
    args.transformer_fusion = ablation['transformer_fusion']
    args.hyperGraphFusion = ablation['hyperGraphFusion']
    args.WideDeep_Fusion = ablation['WideDeep_Fusion']
    args.adaptiveFuse=ablation['adaptiveFuse']
    args.transformer_fusion=ablation['transformer_fusion']
    args.MLP_Fusion=ablation['MLP_Fusion']

    if args.img_only:
        args.save_metric_name='_img_only'
    elif args.expert_only:
        args.save_metric_name = '_expert_only'
    elif args.ts_only:
        args.save_metric_name = '_ts_only'
    elif args.ts_img:
        args.save_metric_name = '_ts_img'
    elif args.ts_expert:
        args.save_metric_name = '_ts_expert'
    elif args.ts_img_expert:
        args.save_metric_name = '_ts_img_expert'



    if 'only' in args.save_metric_name:
        args.patch_num=16
    elif 'ts_img_expert' in args.save_metric_name:
        args.patch_num = 16*3
    else:
        args.patch_num = 16 * 2
    args.tag_ = '_'
    args.tag_+=tag
    args.save_metric_name+=args.tag_


    GFEF_Model = GFEF(args=args)

    GFEF_Model = GFEF_Model.to(device)

    optimizer = torch.optim.Adam(GFEF_Model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=10, min_lr=0.0001)
    for param in optimizer.param_groups:
        param['params'] = [p.to(device) for p in param['params']]
    criterion = torch.nn.CrossEntropyLoss()
    criterion.to(device)

    args.record = True
    args.save_model = False

    args_dict = vars(args)

    args.transformer_variant = False


    if args.record:
        json_record_args = json.dumps(args_dict, indent=4)
        with open(args.save_path + '/record_args'+args.save_metric_name + '.json', 'w') as json_file:
            json_file.write(json_record_args)

    args.DEBUG=True
    for train_sheet in Offline_experiment_groups_all:

        metric_dict_all = {}

        for v in Offline_experiment_groups_all:
            metric_dict_all[v] = {}

        """
        Each group of data takes turns serving as the training set, and is evaluated on the other three group's data.
        The average metrics of three evaluations are then taken as performance for that dataset. 
        This approach allows us to evaluate the algorithm's robustness and generalizability across different experiments.
        """
        testloader_all_temp = {v:testloader_all[v] for v in testloader_all.keys() if
                                       v != train_sheet}

        args.train_sheet=train_sheet
        train(GFEF_Model, trainloader_all[train_sheet], testloader_all_temp, optimizer, criterion, device,scheduler=scheduler, epochs=args.epochs,
              print_step=args.print_step,args=args,metric_dict_all=metric_dict_all)


if __name__ == "__main__":

    seed_all = [2024, 2025, 2026, 2027]

    for seed_ in seed_all:
        set_random_seed(seed_)
        parse = argparse.ArgumentParser(description="Global Feature Enhancing and Fusion (GFEF) Framework for StrainGauge Status Recognition")
        parse.add_argument("--batch_size", default=64*2*2, type=int)
        parse.add_argument("--lr", default=0.001, type=float)
        parse.add_argument("--print_step", default=1, type=int)
        parse.add_argument("--epochs", default=500, type=int)
        parse.add_argument("--validation", default=True, type=bool)
        parse.add_argument("--method", choices=['multiclass', 'binary', 'regression'], default='multiclass',type=str)

        # FormerTime args
        parse.add_argument('--stages', type=int, default=3)
        parse.add_argument('--layer_per_stage', type=int, default=[6, 6, 6])
        parse.add_argument('--hidden_size_per_stage', type=list, default=[64*2, 64*2, 64*2])
        parse.add_argument('--slice_per_stage', type=list, default=[16, 2, 2])
        parse.add_argument('--stride_per_stage', type=int, default=[8, 2, 2])
        parse.add_argument('--tr', type=list, default=[2, 1, 1])
        parse.add_argument('--position_location', type=str, default='top', choices=['top', 'middle'])
        parse.add_argument('--position_type', type=str, default='cond',
                            choices=['cond', 'relative', 'static', 'none', 'conv_static'])

        parse.add_argument('--dropout', type=float, default=0.2)
        parse.add_argument('--attn_heads', type=int, default=4)
        parse.add_argument('--eval_per_steps', type=int, default=16)
        parse.add_argument('--enable_res_parameter', type=int, default=1)
        parse.add_argument('--loss', type=str, default='ce', choices=['bce', 'ce'])
        parse.add_argument('--pooling_type', type=str, default='mean', choices=['mean', 'max', 'last_token', 'cat'])
        parse.add_argument('--save_model', type=int, default=1)

        parse.add_argument('--cost_type', default='cosine', type=str, help='cosine | dotprod | euclidean')
        parse.add_argument('--pooling_op', default='max', type=str, help='avg | sum | max')
        parse.add_argument('--n_segments', default=4, type=int, help='# of segments')
        parse.add_argument('--gamma', default=1.0, type=float, help='smoothing for differentiable DTW')


        args = parse.parse_args()

        args.patch_len=8
        args.stride=4
        args.n_heads=4
        args.d_ff=128
        args.dropout=0.1
        args.e_layers=1

        args.d_model_expert=64*2
        args.d_model_image = 64*2
        args.d_model_other=128


        tag_all=['ts_img_expert_hyperGraphFusion']
        ablation_dict_data_13 = {
                                ###following are ablation studies
                                'ts_expert':False,'ts_img_expert':True,'img_only': False, 
                                'expert_only': False, 'ts_only': False, 'ts_img': False,
                                 'RWHC':True,'Hypergraph_Attention ':True,'Key_Embedding':True,
                                 'Dynamic_Hyperedges':True,'RemoveInteract':False,'Self_Attention':False,
                                 'fature_quality': False, 'data_source_quality': False,
                                 ###following are different fusion methods
                                 'MLP_Fusion':False,'CNN_Fusion':False,'transformer_fusion':False,
                                 'hyperGraphFusion':True,'WideDeep_Fusion':False,'adaptiveFuse':False,
                                 }

        ablation_dict_all=[ablation_dict_data_13]
        args.device = 'cuda:4'

        for i,ablation in enumerate(ablation_dict_all) :
            main(args,ablation,tag_all[i],seed_)




