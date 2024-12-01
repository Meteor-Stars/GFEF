import copy
import os
import random
from sklearn.metrics import confusion_matrix
import torch
import shutil
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from Data_process import datautils
from sklearn.preprocessing import LabelEncoder
from Data_process.painting import painting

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
            # The UCR dataset does not have business experts providing expert experience global features,
            # hence we do not use expert features.
            global_features_expertise = None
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
        # The UCR dataset does not have business experts providing expert experience global features,
        # hence we do not use expert features.
        global_features_expertise=None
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


def main(args,dataset_n,setting_dict,begin_datasets,tag,seed_):

    args.ts_expert = setting_dict['ts_expert']
    args.ts_only=setting_dict['ts_only']
    if dataset_n not in begin_datasets:
        begin_datasets.append(dataset_n)
        plot_curve=True
    else:
        plot_curve=False

    print(begin_datasets,plot_curve)
    if args.ts_expert or args.ts_only:
        plot_curve = False

    print('dataset_name',dataset_n)
    args.dataset=dataset_n
    data_path= 'Data/UCR'
    train_original_time_series, train_labels, test_original_time_series, test_labels = datautils.load_UCR(args.dataset,data_path)

    args.sequence_length = train_original_time_series.shape[1]
    args.var_num = train_original_time_series.shape[-1]
    encoder = LabelEncoder()
    train_labels = y_train = encoder.fit_transform(train_labels)
    test_labels = y_test = encoder.transform(test_labels)
    encoder = LabelEncoder()
    train_labels = y_train = encoder.fit_transform(train_labels)
    test_labels = y_test = encoder.transform(test_labels)
    print('train', train_original_time_series.shape, y_train.shape)
    print('test', test_original_time_series.shape, y_test.shape)
    nb_classes = len(np.unique(np.concatenate((y_train, y_test), axis=0)))
    print('nb_classes', nb_classes)
    print('train', train_original_time_series.shape, y_train.shape)
    print('test', test_original_time_series.shape, y_test.shape)

    args.num_class = nb_classes

    train_original_time_series = torch.from_numpy(train_original_time_series).permute(0, 2, 1)
    train_original_time_series = torch.where(torch.isnan(train_original_time_series), torch.full_like(train_original_time_series, 0), train_original_time_series).cpu().numpy()

    test_original_time_series = torch.from_numpy(test_original_time_series).permute(0, 2, 1)
    test_original_time_series = torch.where(torch.isnan(test_original_time_series), torch.full_like(test_original_time_series, 0), test_original_time_series).cpu().numpy()

    args.save_path = '/data_new/daroms/paroms/TempAll/PublicTSExpS3_' + str(seed_) + '/' + args.dataset
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    img_path_train = args.save_path + '/train/'
    args.img_path_train = img_path_train

    img_path_test = args.save_path + '/test/'
    args.img_path_test = img_path_test

    args.best_acc = -1

    if plot_curve:
        painting(train_original_time_series.squeeze(), folderName=img_path_train, size=256)
        painting(test_original_time_series.squeeze(), folderName=img_path_test, size=256)

    #The UCR dataset does not have business experts providing expert experience global features,
    # hence we do not use expert features.
    train_global_features_expertise = torch.zeros((train_original_time_series.shape[0], 12))
    test_global_features_expertise = torch.zeros((test_original_time_series.shape[0], 12))

    args.expert_in_dim = train_global_features_expertise.shape[-1]

    pic_transforms = transforms.Compose([
        transforms.Resize([64, 64]),
        transforms.ToTensor(),  #Convert numpy to tensor and normalize it to the range [0, 1].
    ])
    if args.ts_expert or args.ts_only:
        load_img = False
    else:
        load_img = True

    args.plot_curve = plot_curve
    args.load_img = load_img
    if load_img:
        train_global_profile_image_all = []
        for i in range(train_original_time_series.shape[0]):
            image = Image.open(img_path_train + str(i) + '.jpg')
            image = pic_transforms(image)
            train_global_profile_image_all.append(image.unsqueeze(0))
        train_global_profile_image_all = torch.cat(train_global_profile_image_all, dim=0).detach().cpu().numpy()
        test_global_profile_image_all = []
        for i in range(test_original_time_series.shape[0]):
            image = Image.open(img_path_test + str(i) + '.jpg')
            image = pic_transforms(image)
            test_global_profile_image_all.append(image.unsqueeze(0))
        test_global_profile_image_all = torch.cat(test_global_profile_image_all, dim=0).detach().cpu().numpy()
        print('image Data shape',test_global_profile_image_all.shape)

    if args.ts_expert or args.ts_only:
        train_global_profile_image_all = torch.zeros((train_original_time_series.shape[0], 3, 64, 64))
        test_global_profile_image_all = torch.zeros((test_original_time_series.shape[0], 3, 64, 64))
    else:
        train_global_profile_image_all = torch.from_numpy(train_global_profile_image_all)
        test_global_profile_image_all = torch.from_numpy(test_global_profile_image_all)

    #The UCR dataset does not have business experts providing expert experience global features,
    # hence we do not use expert features.
    train_data_all = (train_global_features_expertise, torch.from_numpy(train_original_time_series), train_global_profile_image_all,
                  torch.from_numpy(train_labels.astype('int32')))
    train_data_all = trainset(train_data_all)

    test_data_all = (test_global_features_expertise, torch.from_numpy(test_original_time_series), test_global_profile_image_all,
                torch.from_numpy(test_labels.astype('int32')))
    test_set = trainset(test_data_all)
    trainloader = DataLoader(train_data_all, batch_size=args.batch_size, shuffle=True)
    testloader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    args.best_acc = -1


    if torch.cuda.is_available():
        device = 'cuda:0'
    else:
        device ='cpu'


    args.device=device
    print('device is ', device)

    #Ablation studies
    args.img_only=setting_dict['img_only']
    args.expert_only=setting_dict['expert_only']
    args.ts_only=setting_dict['ts_only']
    args.ts_img=setting_dict['ts_img']
    args.ts_expert=setting_dict['ts_expert']
    args.ts_img_expert=setting_dict['ts_img_expert']
    args.Self_Attention=setting_dict['Self_Attention']
    args.Hypergraph_Attention =setting_dict['Hypergraph_Attention ']
    args.Key_Embedding=setting_dict['Key_Embedding']
    args.Dynamic_Hyperedges=setting_dict['Dynamic_Hyperedges']
    args.RWHC=setting_dict['RWHC']
    args.fature_quality=setting_dict['fature_quality']
    args.data_source_quality=setting_dict['data_source_quality']


    #compare with different fusion methods
    args.CNN_Fusion = setting_dict['CNN_Fusion']
    args.transformer_fusion = setting_dict['transformer_fusion']
    args.hyperGraphFusion = setting_dict['hyperGraphFusion']
    args.WideDeep_Fusion = setting_dict['WideDeep_Fusion']
    args.adaptiveFuse=setting_dict['adaptiveFuse']
    args.transformer_fusion=setting_dict['transformer_fusion']
    args.MLP_Fusion=setting_dict['MLP_Fusion']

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
    
    train(GFEF_Model, trainloader, testloader, optimizer, criterion, device,scheduler=scheduler, epochs=args.epochs,
          print_step=args.print_step, args=args)
    



if __name__ == "__main__":

    seed_all=[2024,2025,2026,2027]

    for seed_ in seed_all:
        set_random_seed(seed_)#+2
        parse = argparse.ArgumentParser(description="Global Feature Enhancing and Fusion (GFEF) Framework for UCR TSC")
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


        tag_all=['ts_img_hyperGraphFusion']
        experiments_setting_dict = {
                                ###following are ablation studies
                                'ts_expert':False,'ts_img_expert':False,'img_only': False,
                                 'expert_only': False, 'ts_only': False, 'ts_img': True,
                                 'RWHC':True,'Hypergraph_Attention ':True,'Key_Embedding':True,
                                 'Dynamic_Hyperedges':True,'RemoveInteract':False,'Self_Attention':False,
                                 'fature_quality': False, 'data_source_quality': False,
                                 ###following are different fusion methods
                                 'MLP_Fusion':False,'CNN_Fusion':False,'transformer_fusion':False,
                                 'hyperGraphFusion':True,'WideDeep_Fusion':False,'adaptiveFuse':False,
                                 }

        experiments_setting_dict_all=[experiments_setting_dict]
        args.device = 'cuda:4'
        UCR_datasets=['SyntheticControl', 'HouseTwenty', 'SonyAIBORobotSurface2', 'SemgHandGenderCh2',
         'ProximalPhalanxOutlineCorrect', 'Rock', 'DodgerLoopGame', 'BME', 'SonyAIBORobotSurface1', 'ToeSegmentation2',
         'Beef', 'ArrowHead', 'DodgerLoopWeekend', 'ProximalPhalanxTW', 'Trace', 'Haptics', 'ToeSegmentation1',
         'OSULeaf', 'CricketZ', 'Strawberry', 'Ham', 'PigArtPressure', 'ECG200', 'GestureMidAirD2',
         'GunPointMaleVersusFemale', 'Worms', 'SmallKitchenAppliances', 'FaceFour', 'InlineSkate', 'AllGestureWiimoteY',
         'InsectEPGSmallTrain', 'LargeKitchenAppliances', 'Fish', 'GestureMidAirD3', 'RefrigerationDevices', 'ACSF1',
         'GunPoint', 'GesturePebbleZ1', 'GestureMidAirD1', 'EOGHorizontalSignal', 'Herring', 'Plane', 'ECGFiveDays',
         'Lightning7', 'GunPointAgeSpan', 'Coffee', 'SmoothSubspace', 'DistalPhalanxOutlineAgeGroup',
         'InsectEPGRegularTrain', 'GesturePebbleZ2', 'BeetleFly', 'DistalPhalanxOutlineCorrect', 'Car',
         'SemgHandSubjectCh2', 'OliveOil', 'Lightning2', 'Symbols', 'ShapeletSim', 'BirdChicken', 'EOGVerticalSignal',
         'GunPointOldVersusYoung', 'ProximalPhalanxOutlineAgeGroup', 'Chinatown', 'SemgHandMovementCh2', 'CricketY',
         'Meat', 'AllGestureWiimoteX', 'WormsTwoClass', 'FiftyWords', 'ShakeGestureWiimoteZ', 'PickupGestureWiimoteZ',
         'PigCVP', 'WordSynonyms', 'ScreenType', 'PowerCons', 'DiatomSizeReduction', 'CricketX', 'Computers',
         'DodgerLoopDay', 'Earthquakes', 'AllGestureWiimoteZ', 'Wine', 'PigAirwayPressure',
         'MiddlePhalanxOutlineAgeGroup', 'EthanolLevel', 'UMD', 'Adiac', 'DistalPhalanxTW',
         'MiddlePhalanxOutlineCorrect', 'Fungi', 'CBF', 'MiddlePhalanxTW']
        begin_datasets = []
        for dataset_n in UCR_datasets:
            for i, setting_dict in enumerate(experiments_setting_dict_all):
                main(args,dataset_n,setting_dict,begin_datasets,tag_all[i],seed_)





