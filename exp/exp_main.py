import importlib
import os
import shutil
import time
import warnings
from pathlib import Path
from torch.utils.data import DataLoader, Subset

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch import optim

from data.dataset import data_provider, data_provider_finetune
from exp.bias_observation_error import bias_observation_error_std
from exp.residual_ar import fit_residual_ar1
from exp.exp_basic import Exp_Basic
from utils.lr_strategies import SchedulerFactory
from utils.metrics import calc_nse_torch, calc_nse, calc_mse,calc_bias,calc_kge,calc_tpe
from utils.nseloss import NSELoss
from utils.tools import count_parameters
from utils.utils import BestModelLog
from exp.enkf import EnKF_XAJ

warnings.filterwarnings('ignore')


class _BasinSubset(Subset):
    def get_means(self):
        return self.dataset.get_means()

    def get_stds(self):
        return self.dataset.get_stds()

    def local_rescale(self, feature, variable):
        return self.dataset.local_rescale(feature, variable)


class Exp_Main(Exp_Basic):
    def __init__(self, cfg):
        super(Exp_Main, self).__init__(cfg)

    def _build_model(self, cfg):
        # Define model type
        models = importlib.import_module("models")
        Model = getattr(models, cfg["model"])
        model = Model(cfg)  # to_device在exp_basic.py里

        # if self.cfg['use_multi_gpu'] and self.cfg['use_gpu']:
        #     model = nn.DataParallel(model, device_ids=self.cfg.device_ids)
        return model

    def _get_data(self, cfg, stage, single=False):
        data_set, data_loader = data_provider(cfg, stage, single)
        return data_set, data_loader

    def _get_data_finetune(self, cfg, stage, basin):
        data_set, data_loader = data_provider_finetune(cfg, stage, basin)
        return data_set, data_loader

    def _select_optimizer(self, scheduler_paras, model=None):
        if model is not None:
            model_optim = optim.Adam(model.parameters(), lr=self.cfg['learning_rate'])
            model_scheduler = SchedulerFactory.get_scheduler(model_optim, **scheduler_paras)
            return model_optim, model_scheduler

        model_optim = optim.Adam(self.model.parameters(), lr=self.cfg['learning_rate'])
        model_scheduler = SchedulerFactory.get_scheduler(model_optim, **scheduler_paras)
        return model_optim, model_scheduler

    def _select_criterion(self, which="nse"):
        if "mse" == which:
            criterion = nn.MSELoss()
        elif "nse" == which:
            criterion = NSELoss()
        else:
            return None
        return criterion

    def vali_train(self, model, vali_loader, device):
        model.eval()
        mse = nn.MSELoss()
        cnt = 0
        mse_mean = 0
        nse_mean = 0

        with torch.no_grad():
            for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ in vali_loader:
                x_seq, x_seq_mark, y_seq_future = (
                    x_seq.to(device), x_seq_mark.to(device), y_seq_future.to(device)
                )
                pred_len = y_seq_future.shape[1]
                if self.cfg['sub_model'] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.cfg[
                    'sub_model'] == 'lstm' or self.cfg['model'] in [
                        'FusionModel', 'Hymod', 'Sac', 'RR', 'Tank', 'Xaj', 'LSTM', 'Transformer', 'GRU', 'TCN', 'MLP', 'CNN'
                    ]:
                    train_x_mean, train_y_mean = vali_loader.dataset.get_means()
                    train_x_std, train_y_std = vali_loader.dataset.get_stds()
                    y_hat_tci, y_hat_ep = model(
                        x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean, train_y_std
                    )
                else:
                    y_hat_tci, y_hat_ep = model(x_seq, x_seq_mark)

                y_hat_tci_future = y_hat_tci[:, -pred_len:, :]
                y_hat_ep_future = y_hat_ep[:, -pred_len:, :]
                nse_value = np.array([
                    calc_nse_torch(y_seq_future[:, :, 0:1], y_hat_tci_future)[0].cpu(),
                    calc_nse_torch(y_seq_future[:, :, 1:2], y_hat_ep_future)[0].cpu(),
                ])
                mse_value = np.array([
                    mse(y_hat_tci_future, y_seq_future[:, :, 0:1]).item(),
                    mse(y_hat_ep_future, y_seq_future[:, :, 1:2]).item(),
                ])
                cnt += 1
                nse_mean = nse_mean + (nse_value - nse_mean) / cnt
                mse_mean = mse_mean + (mse_value - mse_mean) / cnt

        return mse_mean, nse_mean

    def vali(self, model, vali_loader, criterion, aggregate_batches=False):
        model.eval()
        nse_all = []
        mse_all = []
        if aggregate_batches:
            predictions = [[], []]
            observations = [[], []]

        with torch.no_grad():
            for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ in vali_loader:
                x_seq, x_seq_mark, y_seq_future = (
                    x_seq.to(self.device), x_seq_mark.to(self.device), y_seq_future.to(self.device)
                )
                pred_len = y_seq_future.shape[1]
                if self.cfg['sub_model'] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.cfg[
                    'sub_model'] == 'lstm' or self.cfg['model'] in [
                        'FusionModel', 'Hymod', 'Sac', 'RR', 'Tank', 'Xaj', 'LSTM', 'Transformer', 'GRU', 'TCN', 'MLP', 'CNN'
                    ]:
                    train_x_mean, train_y_mean = vali_loader.dataset.get_means()
                    train_x_std, train_y_std = vali_loader.dataset.get_stds()
                    y_hat_tci, y_hat_ep = model(
                        x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean, train_y_std
                    )
                else:
                    y_hat_tci, y_hat_ep = model(x_seq, x_seq_mark)

                y_hat_tci_future = y_hat_tci[:, -pred_len:, :]
                y_hat_ep_future = y_hat_ep[:, -pred_len:, :]
                basin_tci = vali_loader.dataset.local_rescale(
                    y_hat_tci_future.cpu().numpy(), variable='output'
                )[:, :, 0:1]
                basin_ep = vali_loader.dataset.local_rescale(
                    y_hat_ep_future.cpu().numpy(), variable='output'
                )[:, :, 1:2]
                obs_tci = vali_loader.dataset.local_rescale(
                    y_seq_future.cpu().numpy(), variable='output'
                )[:, :, 0:1]
                obs_ep = vali_loader.dataset.local_rescale(
                    y_seq_future.cpu().numpy(), variable='output'
                )[:, :, 1:2]

                if aggregate_batches:
                    predictions[0].append(basin_tci)
                    predictions[1].append(basin_ep)
                    observations[0].append(obs_tci)
                    observations[1].append(obs_ep)
                else:
                    nse_all.append(np.array([
                        calc_nse(obs_tci, basin_tci)[0],
                        calc_nse(obs_ep, basin_ep)[0],
                    ]))
                    mse_all.append(np.array([
                        calc_mse(obs_tci, basin_tci)[0],
                        calc_mse(obs_ep, basin_ep)[0],
                    ]))

        if aggregate_batches:
            predictions = [np.concatenate(values, axis=0) for values in predictions]
            observations = [np.concatenate(values, axis=0) for values in observations]
            nse_value = np.array([
                calc_nse(observations[0], predictions[0])[0],
                calc_nse(observations[1], predictions[1])[0],
            ])
            mse_value = np.array([
                calc_mse(observations[0], predictions[0])[0],
                calc_mse(observations[1], predictions[1])[0],
            ])
        else:
            mse_value = np.mean(mse_all, axis=0)
            nse_value = np.mean(nse_all, axis=0)

        print(mse_value, nse_value)
        return mse_value, nse_value

    def train_epoch(self, model, data_loader, optimizer, scheduler, loss_func, device):
        """
        Train model for a single epoch.

        param model: A torch.nn.Module implementing the Transformer model.
        param data_loader: A PyTorch DataLoader, providing the trainings data in mini batches.
        param optimizer: One of PyTorch optimizer classes.
        param scheduler: scheduler of learning rate.
        param loss_func: The loss function to minimize.
        param device: device for data and models
        """
        # set model to train mode (important for dropout)
        model.train()
        cnt = 0
        loss_mean = 0
        for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, y_stds in data_loader:  # origin:但其实没用到的
            # delete previously stored gradients from the model
            optimizer.zero_grad()
            # push data to GPU (if available)
            x_seq, x_seq_mark, y_seq_past, y_seq_future, y_stds = x_seq.to(device), x_seq_mark.to(
                device), y_seq_past.to(device), y_seq_future.to(device), y_stds.to(device)

            batch_size = y_seq_past.shape[0]
            past_len = y_seq_past.shape[1]
            pred_len = y_seq_future.shape[1]
            tgt_len = past_len + pred_len
            tgt_size = y_seq_future.shape[2]

            if self.cfg['model'] in ['FusionModel', 'Hymod', 'Sac', 'RR', 'Tank', "Xaj", "LSTM", "Transformer", "GRU", "TCN", "MLP", "CNN"]:
                # get model predictions
                train_x_mean, train_y_mean = data_loader.dataset.get_means()
                train_x_std, train_y_std = data_loader.dataset.get_stds()
                y_hat_tci, y_hat_ep = model(x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean, train_y_std,return_states=False)
                # TEST:noNorm
                y_hat = torch.cat((y_hat_tci, y_hat_ep), dim=2)
                y_hat_tci_future = y_hat_tci[:, -pred_len:, :]  #
                y_hat_ep_future = y_hat_ep[:, -pred_len:, :]  #
            # elif self.cfg['model'] in ['RR']:
            #
            #     dec_inputs = torch.zeros((batch_size, tgt_len, tgt_size)).to(device)
            #     dec_inputs[:, :-pred_len, :] = y_seq_past
            #     y_hat_tci, y_hat_ep = model(x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean, train_y_std)
            #     # TEST:noNorm
            #     y_hat = torch.cat((y_hat_tci, y_hat_ep), dim=2)
            #     y_hat_tci_future = y_hat_tci[:, -pred_len:, :]  #
            #     y_hat_ep_future = y_hat_ep[:, -pred_len:, :]  #


            # calculate loss
            if type(loss_func).__name__ == "NSELoss":
                y_stds = y_stds.to(device)
                if self.cfg["loss_all"]:
                    # 全部天数进行loss
                    # y_true = torch.cat((y_seq_past, y_seq_future), dim=1)

                    loss_pred_tci = loss_func(y_hat_tci[:, -pred_len:, :], y_seq_future[:, :, 0:1], y_stds[:, 0:1])
                    loss_pred_ep = loss_func(y_hat_ep[:, -pred_len:, :], y_seq_future[:, :, 1:2], y_stds[:, 1:2])

                    loss_past_tci = loss_func(y_hat_tci[:, :past_len, :], y_seq_past[:, :, 0:1], y_stds[:, 0:1])
                    loss_past_ep = loss_func(y_hat_ep[:, :past_len, :], y_seq_past[:, :, 1:2], y_stds[:, 1:2])

                    loss = loss_pred_tci * 1.0 + loss_past_tci * 1.0 + loss_pred_ep * 0.1 + loss_past_ep * 0.1
                else:
                    # 仅预测天进行loss
                    # TEST-加权！！！
                    # print("y_stds.shape", y_stds.shape)  # TEST
                    if self.cfg['sub_model'] == 'nn_pro_loss':
                        raise NotImplementedError("已被取消")
                    elif self.cfg['sub_model'] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.cfg[
                        'sub_model'] == 'lstm' or self.cfg[
                        "model"] in ["Trm", "LSTM", "Transformer", "GRU", "TCN", "MLP", "CNN", "RRS", "RR", "Xaj"]:
                        # test-3:不反归一化or在sac里面归一化
                        loss_tci = loss_func(y_hat_tci[:, -pred_len:, :], y_seq_future[:, :, 0:1], y_stds[:, 0:1])
                        loss_ep = loss_func(y_hat_ep[:, -pred_len:, :], y_seq_future[:, :, 1:2], y_stds[:, 1:2])

                        # loss = loss_tci * 0.9 + loss_ep * 0.1  # TODO: 0.9-0.1
                        # loss = loss_tci * 1.0 + loss_ep * 0.1  # TODO: 1-0.1
                        loss = loss_tci * 1.0 + loss_ep * 0.0  # TODO: 1-0
                        # loss = loss_tci * 1.0 + loss_ep * 1.0  # TODO: 1-1
                    else:
                        loss_tci = loss_func(y_hat_tci[:, -pred_len:, :], y_seq_future[:, :, 0:1], y_stds[:, 0:1])
                        loss_ep = loss_func(y_hat_ep[:, -pred_len:, :], y_seq_future[:, :, 1:2], y_stds[:, 1:2])
                        # loss = loss_tci * 0.9 + loss_ep * 0.1
                        loss = loss_tci * 1.0 + loss_ep * 0.1
                        if 'ep' in self.cfg['sub_model']:  # TODO：TEST:后面记得去掉
                            loss = loss_ep

            else:  # NOTE：MSE
                if self.cfg["loss_all"]:
                    raise NotImplementedError("还未考虑")
                else:
                    if self.cfg['sub_model'] == 'nn_pro_loss':
                        raise NotImplementedError("已被取消")
                    elif self.cfg['sub_model'] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.cfg[
                        'sub_model'] == 'lstm' or self.cfg[
                        "model"] in ["Trm", "LSTM", "Transformer", "GRU", "TCN", "MLP", "CNN", "RRS", "RR"]:
                        # test-3:不反归一化or在sac里面归一化
                        loss_tci = loss_func(y_hat_tci[:, -pred_len:, :], y_seq_future[:, :, 0:1])
                        loss_ep = loss_func(y_hat_ep[:, -pred_len:, :], y_seq_future[:, :, 1:2])

                        loss = loss_tci * 1.0 + loss_ep * 0.0  # TODO: 1-0
                    else:
                        loss_tci = loss_func(y_hat_tci[:, -pred_len:, :], y_seq_future[:, :, 0:1])
                        loss_ep = loss_func(y_hat_ep[:, -pred_len:, :], y_seq_future[:, :, 1:2])
                        loss = loss_tci * 1.0 + loss_ep * 0.0  # TODO

            # calculate gradients
            loss.backward()

            # update the weights
            optimizer.step()

            # calculate mean loss
            cnt += 1
            loss_mean = loss_mean + (loss.item() - loss_mean) / cnt  # Welford’s method
        scheduler.step()
        print('loss_all:', self.cfg["loss_all"])
        return loss_mean

    def train(self, cfg):
        if self.cfg['stage'] == 'train':
            self.setup_train()
            # saving dir
            saving_root = cfg['run_dir'] / 'train'
            if not saving_root.is_dir():
                saving_root.mkdir()
            log_file = saving_root / "log_train.csv"
        # elif self.cfg['stage'] == 'finetune':
        #     self.setup_finetune()
        #     best_epoch = "(max_nse)*.pkl"  # 选vali最优
        #     # load model
        #     best_path = list(self.run_cfg['train_dir'].glob(f"{best_epoch}"))
        #     self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))
        #     # saving dir
        #     saving_root = self.cfg['finetune_dir']
        #     log_file = saving_root / "log_train.csv"
        else:
            raise NotImplementedError("wrong")

        train_data, train_loader = self._get_data(cfg=self.cfg, stage='train')
        vali_data, vali_loader = self._get_data(cfg=self.cfg, stage='val')

        # "type" chose in [none, warm_up, cos_anneal, exp_decay]  # TODO
        if cfg["warm_up"]:
            scheduler_paras = {"scheduler_type": "warm_up", "warm_up_epochs": cfg['epochs'] * 0.25, "decay_rate": 0.99}
        else:
            scheduler_paras = {"scheduler_type": "none"}
        optimizer, scheduler = self._select_optimizer(scheduler_paras)
        loss_func = self._select_criterion(self.cfg['loss'])

        print(f"----------------train------------------------\n"
              f"Parameters count:{count_parameters(self.model)}")

        with open(log_file, "wt") as f:
            f.write(f"parameters_count:{count_parameters(self.model)}\n")
            f.write("epoch,train_loss_iterated,train_mse,val_mse,train_nse,val_nse\n")

        mse_log = BestModelLog(self.model, saving_root, "min_mse", high_better=False)
        nse_log = BestModelLog(self.model, saving_root, "max_nse", high_better=True)
        nse_log2 = BestModelLog(self.model, saving_root, "max_nse_train", high_better=True)
        # newest_log = BestModelLog(model, saving_root, "newest", high_better=True)
        epoch_log = BestModelLog(self.model, saving_root, "epoch", high_better=True, log_all=False)  # NOTE:不再存储所有的epoch

        t1 = time.time()
        for i in range(cfg['epochs']):
            print(f"Training progress: {i} / {cfg['epochs']}")
            train_loss_iterated = self.train_epoch(self.model, train_loader, optimizer, scheduler, loss_func,
                                                   self.device)
            print("train_loss_iterated", train_loss_iterated)  # TEST

            #  NOTE:注释后可以加速训练
            mse_train, nse_train = self.vali_train(self.model, train_loader, self.device)
            mse_train = 0.0
            nse_train = 0.0
            mse_val, nse_val = self.vali(self.model, vali_loader, self.device)
            # mse_train, nse_train = mse_val, nse_val  # NOTE: no val train
            # mse_val, nse_val = self.vali_train(self.model, vali_loader, self.device)

            print(f"train mse:{mse_train},train nse: {nse_train}\n"
                  f"val mse:{mse_val},val nse: {nse_val}\n"
                  f"------------------------------------")

            # mse_val, nse_val = mse_val[0], nse_val[0]  # TEST: loss分开算了，这里选径流最好
            with open(log_file, "at") as f:
                f.write(f"{i},{train_loss_iterated},{mse_train},{mse_val},{nse_train},{nse_val}\n")
            mse_log.update(self.model, mse_val[0], i)
            nse_log.update(self.model, nse_val[0], i)
            # nse_log2.update(self.model, nse_train[0], i)  #ADD:12月26号为了加速注释了
            epoch_log.update(self.model, i, i)

            # 最后一个epoch简易验证测试集
            if i == (cfg['epochs'] - 1):
                test_data, test_loader = self._get_data(cfg=self.cfg, stage='test')
                mse_test, nse_test = self.vali(self.model, test_loader, self.device)
                print("last epochs:")
                print(f"test mse:{mse_test},test nse: {nse_test}\n"
                      f"------------------------------------")

        t2 = time.time()
        print(f"Training used time:{t2 - t1}")

        return self.model

    def test(self, cfg):
        '''
        实际是test_single，就是利用全站点训练了一个模型，然后在每个站点上面测试
        '''
        # run_cfg = self.read_cfg()

        self.cfg['test_dir'] = Path(self.run_cfg['test_dir'])
        self.cfg['data_dir'] = Path(self.run_cfg['data_dir'])

        test_data_dict, test_loader_dict = self._get_data(cfg=self.cfg, stage='test', single=True)
        # print("test_loader_dict.keys():", list(test_loader_dict.keys()))  # ★★加上这个★★

        # 可以选择多个训练模型进行test，这边节省时间，仅选择(max_nse)*.pkl
        # best_epochs = ["(max_nse)*.pkl", "(max_nse_train)*.pkl", "(min_mse)*.pkl", "(epoch)_*.pkl"]  # 选vali最优
        best_epochs = ["(max_nse)*.pkl"]  # 选vali最优
        # best_epochs = ["(min_mse)*.pkl"]

        for best_epoch in best_epochs:
            # if self.cfg['finetune_name'] is not None:
            #     p = self.run_cfg['finetune_dir'] / self.cfg['finetune_name']
            #     best_path = list(p.glob(f"{best_epoch}"))
            # else:
            if self.cfg['finetune_name'] is None:  # 普通测试的读取模型代码
                best_path = list(self.run_cfg['train_dir'].glob(f"{best_epoch}"))
                print(best_path[0])

                self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))

            mse = nn.MSELoss()

            test_result = pd.DataFrame(columns=['basin', 'nse_tci', 'mse_tci', 'nse_ep', 'mse_ep'])
            #tci_result_everyDay = pd.DataFrame(columns=['basin', 'pred_day', 'nse_tci', 'mse_tci'])
            tci_result_everyDay = pd.DataFrame(columns=['basin', 'pred_day', 'nse_tci', 'mse_tci', 'kge_tci', 'bias_tci','tpe_tci'])

            self.model.eval()
            with torch.no_grad():
                for basin, test_loader in test_loader_dict.items():#NOTE:origin，united
                # for full_index in test_data_dict:  # NOTE:yr_s and separated
                #     basin = full_index  # NOTE:yr_s
                #     test_loader = test_loader_dict[full_index]  # NOTE:yr_s

                    if self.cfg['finetune_name'] is not None:  # finetune后测试的读取模型代码
                        p = self.run_cfg['finetune_dir'] / self.cfg['finetune_name'] / basin
                        best_path = list(p.glob(f"{best_epoch}"))
                        if len(best_path) == 0:
                            continue
                        self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))

                    basin_pred_tci = []
                    basin_pred_ep = []
                    basin_obs = []

                    for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ in test_loader:
                        x_seq, x_seq_mark, y_seq_past, y_seq_future = \
                            x_seq.to(self.device), x_seq_mark.to(self.device), y_seq_past.to(self.device), \
                                y_seq_future.to(self.device)

                        past_len = y_seq_past.shape[1]
                        pred_len = y_seq_future.shape[1]
                        assert pred_len == self.run_cfg["pred_len"]

                        # pred runoff
                        if self.cfg['sub_model'] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.cfg[
                            'sub_model'] == 'lstm' or self.cfg['model'] in ['FusionModel', 'Hymod', 'Sac', 'RR', 'Tank', "Xaj", "LSTM", "Transformer", "GRU", "TCN", "MLP", "CNN"]:
                            train_x_mean, train_y_mean = test_loader.dataset.get_means()
                            train_x_std, train_y_std = test_loader.dataset.get_stds()

                            y_hat_tci, y_hat_ep = self.model(x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean,
                                                             train_y_std)
                        else:
                            y_hat_tci, y_hat_ep = self.model(x_seq, x_seq_mark)  # TEST:noNorm

                        y_hat_tci_future = y_hat_tci[:, -pred_len:, :]
                        y_hat_ep_future = y_hat_ep[:, -pred_len:, :]

                        # batch数据汇总
                        basin_pred_tci.append(y_hat_tci_future)
                        basin_pred_ep.append(y_hat_ep_future)
                        basin_obs.append(y_seq_future)  # NOTE：这里是用train的mean和std还原的obs，可能不太准确

                    #TEST:现在var_plus输出的也是归一化后的数据了
                    # NOTE:model输出数据,归一化还原
                    basin_tci_all = torch.cat(basin_pred_tci)
                    basin_ep_all = torch.cat(basin_pred_ep)
                    basin_pred_all = torch.cat((basin_tci_all, basin_ep_all), dim=2).cpu().numpy()


                    basin_tci_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 0:1]
                    basin_ep_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 1:2]

                    # 原始数据
                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in cfg['forcing_type']:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()  # NOTE：这里是用train的mean和std还原的obs，可能不太准确
                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]
                    else:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()  # NOTE：这里是用train的mean和std还原的obs，可能不太准确

                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]

                    # 存预测和原始数据
                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in self.cfg['forcing_type']:
                        # 计算数据样本数量
                        data_length = len(basin_obs_tci_all.reshape(-1, pred_len).tolist())

                        # 创建对应的日期索引
                        start_date = pd.to_datetime(test_loader.dataset.start_dates[2]) + pd.Timedelta(days=past_len)
                        pd_range = pd.date_range(start=start_date, periods=data_length, freq='D')

                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=pd_range)
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        date_index = date_index[past_len:len(date_index) - pred_len + 1]

                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=date_index)

                    # bestepoch在window中无法使用，需要进行替换，通过将 * 替换成其他的即可
                    # 由于我们仅测试一个bestepoch，所以这边不需要进行区分
                    # best_epoch = best_epoch.replace('*',"_")
                    # basin_dir = self.cfg["test_dir"] / f"detail_{best_epoch}" / basin
                    basin_dir = self.cfg["test_dir"] / 'basins' / basin


                    if not os.path.isdir(basin_dir):
                        basin_dir.mkdir(parents=True)


                    predict_result.to_csv(basin_dir / f"{basin}_data.txt",
                                          encoding="utf-8", sep=',', index_label="start_date")

                    # 每个basin的损失函数
                    nse_value = np.array([calc_nse(basin_obs_tci_all, basin_tci_all)[0],
                                          calc_nse(basin_obs_ep_all, basin_ep_all)[0]])  # TEST,loss分开
                    mse_value = np.array(
                        [calc_mse(basin_tci_all, basin_obs_tci_all)[0],
                         calc_mse(basin_ep_all, basin_obs_ep_all)[0]])
                    print(nse_value, mse_value)  # TEST
                    element = pd.DataFrame({'basin': [basin],'nse_tci': [nse_value[0]], 'mse_tci': [mse_value[0]],
                                            'nse_ep': [nse_value[1]], 'mse_ep': [mse_value[1]]})
                    test_result = pd.concat([test_result, element])

                    # 在新的panda库中append方法已经被弃用
                    # test_result = test_result.append([{'basin': [basin],
                    #                                                'nse_tci': [nse_value[0]], 'mse_tci': [mse_value[0]],
                    #                                                'nse_ep': [nse_value[1]], 'mse_ep': [mse_value[1]]}])

                    # 上面是7天均值，下面这个是7天分开：
                    id = [[], []]
                    for i in range(1, pred_len + 1):
                        id[0].append(basin)
                        id[1].append(f'day{i}')
                    nse_value_everyDay = np.array(calc_nse(basin_obs_tci_all, basin_tci_all)[1])
                    mse_value_everyDay = np.array(calc_mse(basin_obs_tci_all, basin_tci_all)[1])
                    bias_value_everyDay = np.array(calc_bias(basin_obs_tci_all, basin_tci_all)[1])
                    kge_value_everyDay = np.array(calc_kge(basin_obs_tci_all, basin_tci_all)[1])
                    tpe_value_everyDay = np.array(calc_tpe(basin_obs_tci_all, basin_tci_all,0.02)[1])
                    # tci_result_everyDay = tci_result_everyDay.append(pd.DataFrame({'basin': id[0],
                    #                                                                'pred_day': id[1],
                    #                                                                'nse_tci': nse_value_everyDay.flatten(),
                    #                                                                'mse_tci': mse_value_everyDay.flatten()}))
                    tci_result_everyDay = pd.concat([tci_result_everyDay, pd.DataFrame({'basin': id[0],
                                                                                   'pred_day': id[1],
                                                                                   'nse_tci': nse_value_everyDay.flatten(),
                                                                                   'mse_tci': mse_value_everyDay.flatten(),
                                                                                   'bias_tci': bias_value_everyDay.flatten(),
                                                                                    'kge_tci': kge_value_everyDay.flatten(),
                                                                                    'tpe_tci': tpe_value_everyDay.flatten()})])


                # 存损失函数
                print(test_result)  # TEST
                test_result.to_csv(self.cfg["test_dir"] / f"loss_data_{best_epoch}.txt", encoding="utf-8", sep=',',
                                   index_label='basin')
                tci_result_everyDay.to_csv(self.cfg["test_dir"] / f"loss_data_everyDay_{best_epoch}.txt",
                                           encoding="utf-8", sep=',', index_label='basin')

                results_value = test_result.values
                tci_nse = results_value[:, 1]
                tci_mse = results_value[:, 2]
                ep_nse = results_value[:, 3]
                ep_mse = results_value[:, 4]
                with open(self.cfg["test_dir"] / f"test_statistics_{best_epoch}.txt", 'w+') as f:
                    f.write("tci:\n")
                    f.write(f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n")
                    f.write(f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
                    f.write("ep:\n")
                    f.write(f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n")
                    f.write(f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")

                # tci_result_everyDay_value = tci_result_everyDay.values
                # tci_nse = tci_result_everyDay_value[:, 1]
                # tci_mse = tci_result_everyDay_value[:, 2]
                # with open(self.cfg["test_dir"] / f"test_statistics_everyDay_{best_epoch}.txt", 'w+') as f:
                #     f.write("tci:\n")
                #     f.write(f"nse_median:{np.median(tci_nse, axis=0)},nse_mean:{np.mean(tci_nse, axis=0)}\n")
                #     f.write(f"mse_median:{np.median(tci_mse, axis=0)},mse_mean:{np.mean(tci_mse, axis=0)}\n")
                # tci_nse_mean = tci_result_everyDay.groupby('pred_day').mean()
                # 修复方案2：自动过滤数值列（无需知道列名）
                # 替换exp_main.py第591行附近的报错代码
                # 1. 校验分组列是否存在（提前暴露问题）
                # ==================== 统一修复代码 ====================
                # 1. 基础校验：确保pred_day列存在
                if 'pred_day' not in tci_result_everyDay.columns:
                    raise ValueError(f"DataFrame中无'pred_day'列！当前列：{tci_result_everyDay.columns.tolist()}")

                # 2. 方式1：手动指定数值指标列（精准可控，推荐）
                # 适合列名固定的场景，避免自动筛选的意外问题
                numeric_metric_cols = ['nse_tci', 'mse_tci', 'nse_ep', 'mse_ep']
                # 过滤出DataFrame中实际存在的列（避免列名写错/缺失报错）
                numeric_metric_cols = [col for col in numeric_metric_cols if col in tci_result_everyDay.columns]

                # 3. 组合最终要保留的列：分组列 + 数值指标列
                # （pred_day是分组依据，必须保留；指标列是要计算均值/中位数的列）
                target_cols = ['pred_day'] + numeric_metric_cols
                # 去重（防止pred_day重复出现在列表中）
                target_cols = list(dict.fromkeys(target_cols))

                # 4. 统一执行所有聚合操作（一次筛选，多次复用）
                # 均值计算（修复原mean报错）
                tci_nse_mean = tci_result_everyDay[target_cols].groupby('pred_day').mean()
                # 中位数计算（修复median报错）
                tci_nse_median = tci_result_everyDay[target_cols].groupby('pred_day').median()
                # tci_nse_median = tci_result_everyDay.groupby('pred_day').median()
                # df = pd.DataFrame(columns=['pred_day', 'statistics', 'nse_tci', 'mse_tci'])
                test = pd.concat([tci_nse_mean, tci_nse_median]).reset_index(drop=False)
                s = []
                for i in range(1, pred_len + 1):
                    s.append('mean')
                for i in range(1, pred_len + 1):
                    s.append('median')
                test.insert(0, 'statistics', s)
                test.set_index(['statistics', 'pred_day'], inplace=True)
                test.to_csv(self.cfg["test_dir"] / f"test_statistics_everyDay_{best_epoch}.txt", encoding="utf-8",
                            sep=',')

        return



    def finetune_single(self, cfg):
        supported_models = {'LSTM', 'GRU', 'Transformer', 'MLP', 'CNN'}
        if cfg['model'] not in supported_models:
            raise ValueError(f"Per-basin finetuning supports {sorted(supported_models)}, got {cfg['model']!r}")
        if cfg.get('finetune_mode') != 'single':
            raise ValueError("Use --finetune_mode single for per-basin finetuning")

        self.setup_finetune()
        run_cfg = self.read_cfg()
        pretrained_path = next(run_cfg['train_dir'].glob("(max_nse)*.pkl"), None)
        if pretrained_path is None:
            raise FileNotFoundError(f"No pretrained NSE checkpoint in {run_cfg['train_dir']}")

        # stage='train'
        #     → 训练划分
        #     → 计算并保存训练集均值、标准差
        #     → 用于参数更新

        # stage='val'，配置中的 stage 临时设为 'test'
        #     → 读取上述训练集均值、标准差
        #     → 验证划分
        #     → 用于验证和选择最优模型
        train_dataset, _ = self._get_data(cfg=self.cfg, stage='train')
        val_cfg = dict(self.cfg)
        val_cfg['stage'] = 'test'
        val_dataset, _ = self._get_data(cfg=val_cfg, stage='val')
        if train_dataset.basins_ls != val_dataset.basins_ls:
            raise ValueError("Training and validation basin order does not match")

        models = importlib.import_module("models")
        Model = getattr(models, cfg["model"])
        loss_func = self._select_criterion(self.cfg['loss'])

        for basin_index, basin in enumerate(train_dataset.basins_ls):
            print(f"----------------finetune {basin}------------------------")
            train_indices = range(train_dataset.index_ls[basin_index], train_dataset.index_ls[basin_index + 1])
            val_indices = range(val_dataset.index_ls[basin_index], val_dataset.index_ls[basin_index + 1])
            train_loader = DataLoader(
                _BasinSubset(train_dataset, train_indices),
                batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'],
                shuffle=True,
                drop_last=cfg['drop_last'],
            )
            val_loader = DataLoader(
                _BasinSubset(val_dataset, val_indices),
                batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'],
                shuffle=False,
                drop_last=False,
            )

            self.model = Model(run_cfg).to(self.device)
            self.model.load_state_dict(torch.load(pretrained_path, map_location=self.device))
            scheduler_paras = (
                {"scheduler_type": "warm_up", "warm_up_epochs": cfg['epochs'] * 0.25, "decay_rate": 0.99}
                if cfg['warm_up'] else {"scheduler_type": "none"}
            )
            optimizer, scheduler = self._select_optimizer(scheduler_paras)

            saving_root = self.cfg['finetune_dir'] / basin
            saving_root.mkdir()
            log_file = saving_root / "log_train.csv"
            with log_file.open("wt") as f:
                f.write(f"parameters_count:{count_parameters(self.model)}\n")
                f.write("epoch,train_loss_iterated,val_mse,val_nse\n")

            mse_log = BestModelLog(self.model, saving_root, "min_mse", high_better=False)
            nse_log = BestModelLog(self.model, saving_root, "max_nse", high_better=True)
            epoch_log = BestModelLog(self.model, saving_root, "epoch", high_better=True, log_all=False)

            t1 = time.time()
            for epoch in range(cfg['epochs']):
                train_loss = self.train_epoch(self.model, train_loader, optimizer, scheduler, loss_func, self.device)
                val_mse, val_nse = self.vali(
                    self.model, val_loader, self.device, aggregate_batches=True
                )
                with log_file.open("at") as f:
                    f.write(f"{epoch},{train_loss},{val_mse[0]},{val_nse[0]}\n")
                mse_log.update(self.model, val_mse[0], epoch)
                nse_log.update(self.model, val_nse[0], epoch)
                epoch_log.update(self.model, epoch, epoch)
                print(f"{basin} epoch {epoch}: train_loss={train_loss}, val_nse={val_nse[0]}")
            print(f"{basin} finetuning used time: {time.time() - t1}")

        return self.model


    def finetune(self, cfg):
        if cfg['model'] in {'LSTM', 'GRU', 'Transformer', 'MLP', 'CNN'}:
            return self.finetune_single(cfg)

        self.setup_finetune()
        models = importlib.import_module("models")
        Model = getattr(models, cfg["model"])

        best_epoch = "(max_nse)*.pkl"  # 选vali最优
        # best_epoch = "(epoch)_198*.pkl"  # 自定义
        run_cfg = self.read_cfg()
        best_path = list(run_cfg['train_dir'].glob(f"{best_epoch}"))
        print(best_path)

        basins_list = pd.read_csv(self.run_cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()
        # basins_list = pd.read_csv(self.cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()
        for i, basin in enumerate(basins_list):
            train_data, train_loader = self._get_data_finetune(cfg=self.cfg, stage='train', basin=basin)
            vali_data, vali_loader = self._get_data_finetune(cfg=self.cfg, stage='val', basin=basin)
            test_data, test_loader = self._get_data_finetune(cfg=self.cfg, stage='test', basin=basin)

            self.model = Model(self.run_cfg).to(self.device)
            self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))
            # "type" chose in [none, warm_up, cos_anneal, exp_decay]  # TODO
            if cfg["warm_up"]:
                scheduler_paras = {"scheduler_type": "warm_up", "warm_up_epochs": cfg['epochs'] * 0.25,
                                   "decay_rate": 0.99}
            else:
                scheduler_paras = {"scheduler_type": "none"}
            optimizer, scheduler = self._select_optimizer(scheduler_paras)
            loss_func = self._select_criterion(self.cfg['loss'])

            print(f"----------------train------------------------\n"
                  f"Parameters count:{count_parameters(self.model)}")
            saving_root = cfg['run_dir'] / 'finetune' / basin
            if not saving_root.is_dir():
                saving_root.mkdir()
            log_file = saving_root / "log_train.csv"
            with open(log_file, "wt") as f:
                f.write(f"parameters_count:{count_parameters(self.model)}\n")
                f.write("epoch,train_loss_iterated,train_mse,val_mse,train_nse,val_nse\n")

            mse_log = BestModelLog(self.model, saving_root, "min_mse", high_better=False)
            nse_log = BestModelLog(self.model, saving_root, "max_nse", high_better=True)
            # newest_log = BestModelLog(model, saving_root, "newest", high_better=True)
            epoch_log = BestModelLog(self.model, saving_root, "epoch", high_better=True,
                                     log_all=False)  # NOTE:不再存储所有的epoch

            t1 = time.time()
            for i in range(cfg['epochs']):
                print(f"Training progress: {i} / {cfg['epochs']}")
                train_loss_iterated = self.train_epoch(self.model, train_loader, optimizer, scheduler, loss_func,
                                                       self.device)
                print("train_loss_iterated", train_loss_iterated)  # TEST
                # mse_train, nse_train is not need to be calculated (via eval_model function),
                # and you can comment the next line to speed up
                mse_train, nse_train = '', ''
                mse_train, nse_train = self.vali_train(self.model, train_loader, self.device)  # NOTE:注释后可以加速训练
                if basin not in ['02125000', '06154410', '06291500', '12383500', '12388400']:
                    mse_val, nse_val = self.vali(self.model, vali_loader, self.device)
                else:
                    mse_val, nse_val = mse_train, nse_train
                    print("no val!!!")
                # mse_val, nse_val = self.vali_train(self.model, vali_loader, self.device)

                print(f"train mse:{mse_train},train nse: {nse_train}\n"
                      f"val mse:{mse_val},val nse: {nse_val}\n"
                      f"------------------------------------")

                mse_val, nse_val = mse_val[0], nse_val[0]  # TEST: loss分开算了，这里选径流最好
                with open(log_file, "at") as f:
                    f.write(f"{i},{train_loss_iterated},{mse_train},{mse_val},{nse_train},{nse_val}\n")
                mse_log.update(self.model, mse_val, i)
                nse_log.update(self.model, nse_val, i)
                epoch_log.update(self.model, i, i)

                # 最后一个epoch简易验证测试集
                if i == (cfg['epochs'] - 1):
                    mse_test, nse_test = self.vali(self.model, test_loader, self.device)
                    print("last epochs:")
                    print(f"test mse:{mse_test},test nse: {nse_test}\n"
                          f"------------------------------------")

            t2 = time.time()
            print(f"Training used time:{t2 - t1}")

        return self.model

    def finetune_test(self, cfg):
        '''
        实际是test_single
        实际是test_single
        实际是test_single
        '''
        models = importlib.import_module("models")
        Model = getattr(models, cfg["model"])

        mse = nn.MSELoss()

        best_epoch = "(max_nse)*.pkl"  # 选vali最优
        # best_epoch = "(epoch)_198*.pkl"  # 自定义
        basins_list = pd.read_csv(self.run_cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()

        # basins_list = pd.read_csv(self.cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()
        for i, basin in enumerate(basins_list):
            print(f"----------------finetune_test: {basin}------------------------")
            test_data, test_loader = self._get_data_finetune(cfg=self.cfg, stage='test', basin=basin)

            best_path = list((self.finetune_cfg['finetune_dir'] / basin).glob(f"{best_epoch}"))
            print(best_path)
            self.model = Model(self.run_cfg).to(self.device)
            self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))

            test_result = pd.DataFrame(columns=['basin', 'nse_tci', 'mse_tci', 'nse_ep', 'mse_ep'])

            self.model.eval()
            with torch.no_grad():
                basin_pred_tci = []
                basin_pred_ep = []
                for x_seq, x_seq_mark, y_seq_past, y_seq_future, static_values, _ in test_loader:
                    x_seq, x_seq_mark, y_seq_past, y_seq_future, static_values = \
                        x_seq.to(self.device), x_seq_mark.to(self.device), y_seq_past.to(self.device), \
                            y_seq_future.to(self.device), static_values.to(self.device)

                    past_len = y_seq_past.shape[1]
                    pred_len = y_seq_future.shape[1]
                    assert pred_len == self.run_cfg["pred_len"]

                    # pred runoff
                    # if self.run_cfg["sub_model"] == 'var_plus' or self.run_cfg["sub_model"] == "var_plus_cycle" \
                    #         or self.cfg['sub_model'] == 'lstm' or self.cfg["model"] in [
                    #     "Trm", "LSTM", "RRS", "RR"]:
                    if self.run_cfg["sub_model"] in ['var_plus', 'var_plus_s', 'var_plus_sp'] or self.run_cfg[
                        "sub_model"] == "var_plus_cycle" \
                            or self.cfg['sub_model'] == 'lstm' or self.cfg["model"] in [
                        "Trm", "LSTM", "RRS", "RR", 'Tank']:
                        train_x_mean, train_y_mean = test_loader.dataset.get_means()
                        train_x_std, train_y_std = test_loader.dataset.get_stds()
                        # print(train_x_mean, train_x_std)  # TEST
                        y_hat_tci, y_hat_ep = self.model(x_seq, x_seq_mark, train_x_mean, train_x_std, train_y_mean,
                                                         train_y_std)
                    else:
                        y_hat_tci, y_hat_ep = self.model(x_seq, x_seq_mark)  # TEST:noNorm
                    # y_hat_tci, y_hat_ep = self.model(x_seq, x_seq_mark)
                    y_hat_tci_future = y_hat_tci[:, -pred_len:, :]
                    y_hat_ep_future = y_hat_ep[:, -pred_len:, :]

                    # batch数据汇总
                    basin_pred_tci.append(y_hat_tci_future)
                    basin_pred_ep.append(y_hat_ep_future)
                    # basin_obs.append(y_seq_future) #NOTE：这里是用train的mean和std还原的obs，应该不太准确

                # model输出数据,归一化还原
                basin_tci_all = torch.cat(basin_pred_tci)
                basin_ep_all = torch.cat(basin_pred_ep)
                basin_pred_all = torch.cat((basin_tci_all, basin_ep_all), dim=2).cpu().numpy()

                basin_tci_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 0:1]
                basin_ep_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 1:2]

                # 原始数据
                # basin_obs_all = torch.cat(basin_obs)#NOTE：这里是用train的mean和std还原的obs，应该不太准确
                basin_obs_all = test_loader.dataset.y_origin[basin]
                basin_obs_all = basin_obs_all[past_len:len(basin_obs_all) - pred_len + 1]
                basin_obs_tci_all = basin_obs_all[:, 0:1].reshape(-1, 1, 1)
                basin_obs_ep_all = basin_obs_all[:, 1:2].reshape(-1, 1, 1)

                # 存预测和原始数据
                date_index = test_loader.dataset.date_index_dict[basin]
                date_index = date_index[past_len:len(date_index) - pred_len + 1]

                # print(basin_obs_tci_all.shape, basin_obs_ep_all.shape)  # TEST
                # print(basin_tci_all.shape, basin_ep_all.shape)  # TEST
                # print(date_index.shape)  # TEST

                predict_result = pd.DataFrame(
                    data={'obs_tci': basin_obs_tci_all.flatten(),
                          'pet': basin_obs_ep_all.flatten(),
                          'pred_tci': basin_tci_all.flatten(),
                          'pred_ep': basin_ep_all.flatten()},
                    index=date_index)
                # print(self.run_cfg) #TEST
                basin_dir = self.run_cfg["test_dir"] / "finetune" / f"detail_{best_epoch}" / basin
                if not os.path.isdir(basin_dir):
                    basin_dir.mkdir(parents=True)
                else:
                    raise "finetune_test exists!!!"
                predict_result.to_csv(basin_dir / f"{basin}_data.txt",
                                      encoding="utf-8", sep=',', index_label="start_date")

                # 每个basin的损失函数
                nse_value = np.array([calc_nse(basin_obs_tci_all, basin_tci_all)[0],
                                      calc_nse(basin_obs_ep_all, basin_ep_all)[0]])  # TEST,loss分开
                mse_value = np.array(
                    [calc_mse(basin_tci_all, basin_obs_tci_all)[0],
                     calc_mse(basin_ep_all, basin_obs_ep_all)[0]])
                print(nse_value, mse_value)  # TEST
                test_result = test_result.append(pd.DataFrame({'basin': [basin],
                                                               'nse_tci': [nse_value[0]], 'mse_tci': [mse_value[0]],
                                                               'nse_ep': [nse_value[1]], 'mse_ep': [mse_value[1]]}))
        # 存损失函数
        print(test_result)  # TEST
        test_result.to_csv(self.run_cfg["test_dir"] / "finetune" / f"loss_data_{best_epoch}.txt", encoding="utf-8",
                           sep=',')

        results_value = test_result.values
        tci_nse = results_value[:, 1]
        tci_mse = results_value[:, 2]
        ep_nse = results_value[:, 3]
        ep_mse = results_value[:, 4]
        with open(self.run_cfg["test_dir"] / "finetune" / f"test_statistics_{best_epoch}.txt", 'w+') as f:
            f.write("tci:\n")
            f.write(f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n")
            f.write(f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
            f.write("ep:\n")
            f.write(f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n")
            f.write(f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")

        print("---------tci---------\n"
              f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n",
              f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
        print("---------ep:---------\n"
              f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n",
              f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")
        return

    def train_single_pre(self, cfg):
        self.setup_train()

        basins_list = pd.read_csv(self.cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()
        # basins_list = pd.read_csv(self.cfg["basins_list_path"], header=None, dtype=str)[0].values.tolist()
        for i, basin in enumerate(basins_list):
            train_data, train_loader = self._get_data_finetune(cfg=self.cfg, stage='train', basin=basin)
            vali_data, vali_loader = self._get_data_finetune(cfg=self.cfg, stage='val', basin=basin)
            test_data, test_loader = self._get_data_finetune(cfg=self.cfg, stage='test', basin=basin)

            # "type" chose in [none, warm_up, cos_anneal, exp_decay]  # TODO
            if cfg["warm_up"]:
                scheduler_paras = {"scheduler_type": "warm_up", "warm_up_epochs": cfg['epochs'] * 0.25,
                                   "decay_rate": 0.99}
            else:
                scheduler_paras = {"scheduler_type": "none"}
            optimizer, scheduler = self._select_optimizer(scheduler_paras)
            loss_func = self._select_criterion(self.cfg['loss'])

            print(f"----------------train------------------------\n"
                  f"Parameters count:{count_parameters(self.model)}")
            saving_root = cfg['run_dir'] / 'train' / basin
            if not saving_root.is_dir():
                saving_root.mkdir()
            log_file = saving_root / "log_train.csv"
            with open(log_file, "wt") as f:
                f.write(f"parameters_count:{count_parameters(self.model)}\n")
                f.write("epoch,train_loss_iterated,train_mse,val_mse,train_nse,val_nse\n")

            mse_log = BestModelLog(self.model, saving_root, "min_mse", high_better=False)
            nse_log = BestModelLog(self.model, saving_root, "max_nse", high_better=True)
            nse_log2 = BestModelLog(self.model, saving_root, "max_nse_train", high_better=True)
            # newest_log = BestModelLog(model, saving_root, "newest", high_better=True)
            epoch_log = BestModelLog(self.model, saving_root, "epoch", high_better=True,
                                     log_all=False)  # NOTE:不再存储所有的epoch

            t1 = time.time()
            for i in range(cfg['epochs']):
                print(f"Training progress: {i} / {cfg['epochs']}")
                train_loss_iterated = self.train_epoch(self.model, train_loader, optimizer, scheduler, loss_func,
                                                       self.device)
                print("train_loss_iterated", train_loss_iterated)  # TEST
                # mse_train, nse_train is not need to be calculated (via eval_model function),
                # and you can comment the next line to speed up
                # mse_train, nse_train = '', ''
                # if self.cfg['sub_model'] == 'var_plus':
                #     mse_train, nse_train = self.vali(self.model, train_loader, self.device)  # NOTE:注释后可以加速训练
                # else:
                mse_train, nse_train = self.vali_train(self.model, train_loader, self.device)  # NOTE:注释后可以加速训练
                if basin not in ['02125000', '06154410', '06291500', '12383500', '12388400']:
                    mse_val, nse_val = self.vali(self.model, vali_loader, self.device)
                else:
                    mse_val, nse_val = mse_train, nse_train
                # mse_val, nse_val = self.vali_train(self.model, vali_loader, self.device)

                print(f"train mse:{mse_train},train nse: {nse_train}\n"
                      f"val mse:{mse_val},val nse: {nse_val}\n"
                      f"------------------------------------")

                # mse_val, nse_val = mse_val[0], nse_val[0]  # TEST: loss分开算了，这里选径流最好
                with open(log_file, "at") as f:
                    f.write(f"{i},{train_loss_iterated},{mse_train},{mse_val},{nse_train},{nse_val}\n")
                mse_log.update(self.model, mse_val[0], i)
                nse_log.update(self.model, nse_val[0], i)
                nse_log2.update(self.model, nse_train[0], i)
                epoch_log.update(self.model, i, i)

                # 最后一个epoch简易验证测试集
                if i == (cfg['epochs'] - 1):
                    mse_test, nse_test = self.vali(self.model, test_loader, self.device)
                    print("last epochs:")
                    print(f"test mse:{mse_test},test nse: {nse_test}\n"
                          f"------------------------------------")

            t2 = time.time()
            print(f"Training used time:{t2 - t1}")

        return self.model


    # 计算统计权重，考虑观测误差和预测观测不确定性，输出一个0-max_weight之间的权重值，用于后续的同化结果融合。
    def _compute_statistical_blend_weight(
        self,
        free_mean: torch.Tensor,
        forecast_mean: torch.Tensor,
        obs_val: torch.Tensor,
        obs_spread: float,
        obs_error_std: float,
        max_weight: float = 0.7,
    ):
        """
        Compute a conservative statistical blending weight from the relative
        observation likelihoods of free-run and EnKF forecast.

        When both branches explain the observation equally well, the returned
        weight is 0. This keeps free-run as the baseline expert and only lets
        EnKF contribute when it has a clear statistical advantage.
        """
        # 安全校验，确保输入的观测误差和预测观测不确定性都有合理的下限，避免数值不稳定。
        obs_spread = max(float(obs_spread), 1e-6)
        obs_error_std = max(float(obs_error_std), 1e-6)

        device = forecast_mean.device
        dtype = forecast_mean.dtype
        obs_scale = torch.tensor(obs_error_std, device=device, dtype=dtype)
        spread_scale = torch.tensor(obs_spread, device=device, dtype=dtype)

        # 计算一个共享的尺度参数，综合考虑观测误差和预测观测不确定性，确保在两者都较小时也有一个合理的尺度。
        shared_scale = torch.sqrt(
            obs_scale ** 2 + torch.clamp(spread_scale, min=0.25 * obs_scale) ** 2
        )

        # 计算free-run预测和forecast残差的标准化值，反映它们与观测值的相对偏离程度。
        free_standardized_residual = torch.abs(obs_val - free_mean) / (shared_scale + 1e-9)
        forecast_standardized_residual = torch.abs(obs_val - forecast_mean) / (shared_scale + 1e-9)

        # 计算一个对数似然比（logit），反映forecast相对于free-run在解释观测方面的相对优势。
        likelihood_logit = torch.clamp(
            0.5 * (free_standardized_residual ** 2 - forecast_standardized_residual ** 2),
            min=-6.0,
            max=6.0,
        )
        forecast_win_probability = torch.sigmoid(likelihood_logit)
        blend_weight = max_weight * torch.clamp(
            2.0 * forecast_win_probability - 1.0,
            min=0.0,
            max=1.0,
        )

        return (
            float(blend_weight.item()),
            float(likelihood_logit.item()),
            float(free_standardized_residual.item()),
            float(forecast_standardized_residual.item()),
        )

    

    def _build_basin_time_index(self, test_loader, basin, past_len, pred_len, sample_count, warmup_steps=0):
        if sample_count <= 0:
            return pd.Index([], name="start_date")

        if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in self.cfg['forcing_type']:
            start_date = (
                pd.to_datetime(test_loader.dataset.start_dates[2])
                + pd.Timedelta(days=past_len + warmup_steps)
            )
            return pd.date_range(start=start_date, periods=sample_count, freq='D', name="start_date")

        date_index = pd.to_datetime(test_loader.dataset.date_index_dict[basin])
        start_idx = past_len + warmup_steps
        end_idx = len(date_index) - pred_len + 1
        basin_index = pd.Index(date_index[start_idx:end_idx], name="start_date")
        if len(basin_index) == sample_count:
            return basin_index

        if len(basin_index) > sample_count:
            return basin_index[:sample_count]

        fallback_start = basin_index.min() if len(basin_index) > 0 else pd.Timestamp("2000-01-01")
        return pd.date_range(start=fallback_start, periods=sample_count, freq='D', name="start_date")

    def _rescale_runoff_series(self, dataset, runoff_series):
        runoff_series = np.asarray(runoff_series, dtype=np.float32).reshape(-1)
        if runoff_series.size == 0:
            return runoff_series

        runoff_feature = runoff_series.reshape(-1, 1, 1)
        dummy_pet = np.zeros_like(runoff_feature)
        merged_feature = np.concatenate([runoff_feature, dummy_pet], axis=2)
        rescaled_feature = dataset.local_rescale(merged_feature, variable='output')
        return rescaled_feature[:, :, 0].reshape(-1)

    def _plot_basin_runoff_diagnostics(self, basin, basin_dir, diagnostics_df):
        if diagnostics_df.empty:
            return

        fig, axes = plt.subplots(
            2, 1, figsize=(18, 8), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]}
        )

        # 上图只保留观测、free-run 和纯 forecast 分支，方便直接判断
        # forecast 相比 free-run 为什么会偏离观测。
        axes[0].plot(diagnostics_df.index, diagnostics_df['obs_tci'], color='black', linewidth=1.2, label='obs')
        axes[0].plot(diagnostics_df.index, diagnostics_df['free_tci'], color='#1f77b4', linewidth=0.9, alpha=0.9, label='free-run')
        axes[0].plot(diagnostics_df.index, diagnostics_df['forecast_tci'], color='#ff7f0e', linewidth=0.8, alpha=0.8, label='forecast')
        axes[0].set_ylabel('Runoff (mm/day)')
        axes[0].set_title(f'{basin} runoff diagnostics: free-run vs forecast')
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc='upper right', ncol=3)

        # 下图展示 blend_weight，以及 forecast 相对 free-run 的误差改善，
        # 便于定位 forecast 在哪些时段优于或劣于 free-run。
        axes[1].plot(
            diagnostics_df.index,
            diagnostics_df['blend_weight'].fillna(0.0),
            color='#2ca02c',
            linewidth=0.9,
            label='blend_weight'
        )
        axes[1].plot(
            diagnostics_df.index,
            diagnostics_df['delta_err_forecast'].fillna(0.0),
            color='#9467bd',
            linewidth=0.8,
            alpha=0.85,
            label='free_err-forecast_err'
        )
        axes[1].axhline(0.0, color='gray', linewidth=0.8, alpha=0.7)
        axes[1].set_ylabel('Weight / Improvement')
        axes[1].set_xlabel('Date')
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc='upper right', ncol=2)

        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(basin_dir / f"{basin}_runoff_diagnostics.png", dpi=180, bbox_inches='tight')
        plt.close(fig)

    def _save_basin_runoff_diagnostics(self, basin, basin_dir, time_index, dataset, diagnostics_records):
        diagnostics_df = pd.DataFrame(diagnostics_records)
        if diagnostics_df.empty:
            return diagnostics_df

        if len(diagnostics_df) != len(time_index):
            min_len = min(len(diagnostics_df), len(time_index))
            diagnostics_df = diagnostics_df.iloc[:min_len].copy()
            time_index = time_index[:min_len]

        diagnostics_df.index = pd.to_datetime(time_index)
        diagnostics_df.index.name = "start_date"

        # 测试阶段诊断量先按归一化空间保存；这里统一反归一化，
        # 让绘图和统计汇总共用同一套数据口径。
        norm_to_rescaled_cols = [
            ('obs_tci_norm', 'obs_tci'),
            ('obs_assim_used_tci_norm', 'obs_assim_used_tci'),
            ('free_tci_norm', 'free_tci'),
            ('forecast_tci_norm', 'forecast_tci'),
            ('final_tci_norm', 'final_tci'),
        ]
        for src_col, dst_col in norm_to_rescaled_cols:
            diagnostics_df[dst_col] = self._rescale_runoff_series(dataset, diagnostics_df[src_col].to_numpy())

        # 同时保留分支级误差和最终融合误差，后续汇总时才能区分：
        # “forecast 相对 free-run 的变化”和“final 相对 free-run 的变化”。
        diagnostics_df['free_abs_err'] = np.abs(diagnostics_df['obs_tci'] - diagnostics_df['free_tci'])
        diagnostics_df['forecast_abs_err'] = np.abs(diagnostics_df['obs_tci'] - diagnostics_df['forecast_tci'])
        diagnostics_df['final_abs_err'] = np.abs(diagnostics_df['obs_tci'] - diagnostics_df['final_tci'])
        diagnostics_df['delta_err_forecast'] = diagnostics_df['free_abs_err'] - diagnostics_df['forecast_abs_err']
        diagnostics_df['delta_err_final'] = diagnostics_df['free_abs_err'] - diagnostics_df['final_abs_err']
        diagnostics_df['free_bias'] = diagnostics_df['free_tci'] - diagnostics_df['obs_tci']
        diagnostics_df['obs_percentile'] = diagnostics_df['obs_tci'].rank(pct=True, method='average')
        diagnostics_df['flow_regime'] = pd.cut(
            diagnostics_df['obs_percentile'],
            bins=[0.0, 0.3, 0.7, 1.0],
            labels=['low', 'mid', 'high'],
            include_lowest=True
        )
        diagnostics_df['weight_bin'] = pd.cut(
            diagnostics_df['blend_weight'].fillna(0.0),
            bins=[-1e-6, 0.2, 0.4, 0.6, 0.8],
            labels=['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8'],
            include_lowest=True
        )
        diagnostics_df['free_bias_direction'] = np.where(
            diagnostics_df['free_tci'] <= diagnostics_df['obs_tci'],
            'free_under',
            'free_over'
        )
        diagnostics_df['forecast_better_than_free'] = (diagnostics_df['delta_err_forecast'] > 1e-8).astype(int)
        diagnostics_df['final_better_than_free'] = (diagnostics_df['delta_err_final'] > 1e-8).astype(int)
        diagnostics_df['final_worse_than_free'] = (diagnostics_df['delta_err_final'] < -1e-8).astype(int)

        diagnostics_df.to_csv(
            basin_dir / f"{basin}_runoff_diagnostics.csv",
            encoding="utf-8",
            sep=','
        )
        self._plot_basin_runoff_diagnostics(basin, basin_dir, diagnostics_df)
        return diagnostics_df

    def _write_runoff_diagnostics_summary(self, basin_diagnostics, test_dir):
        if not basin_diagnostics:
            return

        per_basin_rows = []
        combined_frames = []

        for basin, basin_df in basin_diagnostics.items():
            basin_eval_df = basin_df[basin_df['enkf_updated'] == 1].copy()
            if basin_eval_df.empty:
                basin_eval_df = basin_df.copy()

            per_basin_rows.append({
                'basin': basin,
                'n_steps_all': int(len(basin_df)),
                'n_steps_assimilated': int((basin_df['enkf_updated'] == 1).sum()),
                'mean_obs_tci': float(basin_eval_df['obs_tci'].mean()),
                'mean_free_abs_err': float(basin_eval_df['free_abs_err'].mean()),
                'mean_forecast_abs_err': float(basin_eval_df['forecast_abs_err'].mean()),
                'mean_final_abs_err': float(basin_eval_df['final_abs_err'].mean()),
                'mean_delta_err_forecast': float(basin_eval_df['delta_err_forecast'].mean()),
                'mean_delta_err_final': float(basin_eval_df['delta_err_final'].mean()),
                'median_delta_err_final': float(basin_eval_df['delta_err_final'].median()),
                'forecast_better_ratio': float(basin_eval_df['forecast_better_than_free'].mean()),
                'final_better_ratio': float(basin_eval_df['final_better_than_free'].mean()),
                'final_worse_ratio': float(basin_eval_df['final_worse_than_free'].mean()),
                'mean_blend_weight': float(basin_eval_df['blend_weight'].mean()),
                'median_blend_weight': float(basin_eval_df['blend_weight'].median()),
                'high_flow_better_ratio': float(
                    basin_eval_df.loc[basin_eval_df['flow_regime'] == 'high', 'final_better_than_free'].mean()
                ) if (basin_eval_df['flow_regime'] == 'high').any() else np.nan,
                'low_flow_better_ratio': float(
                    basin_eval_df.loc[basin_eval_df['flow_regime'] == 'low', 'final_better_than_free'].mean()
                ) if (basin_eval_df['flow_regime'] == 'low').any() else np.nan,
            })

            basin_export_df = basin_df.reset_index().copy()
            basin_export_df.insert(0, 'basin', basin)
            combined_frames.append(basin_export_df)

        combined_df = pd.concat(combined_frames, ignore_index=True)
        combined_eval_df = combined_df[combined_df['enkf_updated'] == 1].copy()
        if combined_eval_df.empty:
            combined_eval_df = combined_df.copy()

        per_basin_summary = pd.DataFrame(per_basin_rows).sort_values(by='basin')
        per_basin_summary.to_csv(
            test_dir / "runoff_diagnostics_summary_by_basin.csv",
            encoding="utf-8",
            sep=',',
            index=False
        )

        combined_df.to_csv(
            test_dir / "runoff_diagnostics_all_basins.csv",
            encoding="utf-8",
            sep=',',
            index=False
        )

        regime_summary = combined_eval_df.groupby('flow_regime', observed=False).agg(
            n_steps=('final_better_than_free', 'size'),
            final_better_ratio=('final_better_than_free', 'mean'),
            final_worse_ratio=('final_worse_than_free', 'mean'),
            mean_delta_err_forecast=('delta_err_forecast', 'mean'),
            mean_delta_err_final=('delta_err_final', 'mean'),
            median_delta_err_final=('delta_err_final', 'median'),
            mean_blend_weight=('blend_weight', 'mean'),
            mean_free_abs_err=('free_abs_err', 'mean'),
            mean_forecast_abs_err=('forecast_abs_err', 'mean'),
            mean_final_abs_err=('final_abs_err', 'mean'),
        ).reset_index()
        regime_summary.to_csv(
            test_dir / "runoff_diagnostics_summary_by_flow_regime.csv",
            encoding="utf-8",
            sep=',',
            index=False
        )

        weight_summary = combined_eval_df.groupby('weight_bin', observed=False).agg(
            n_steps=('final_better_than_free', 'size'),
            final_better_ratio=('final_better_than_free', 'mean'),
            mean_delta_err_forecast=('delta_err_forecast', 'mean'),
            mean_delta_err_final=('delta_err_final', 'mean'),
            mean_obs_tci=('obs_tci', 'mean'),
            mean_free_abs_err=('free_abs_err', 'mean'),
            mean_forecast_abs_err=('forecast_abs_err', 'mean'),
            mean_final_abs_err=('final_abs_err', 'mean'),
        ).reset_index()
        weight_summary.to_csv(
            test_dir / "runoff_diagnostics_summary_by_weight_bin.csv",
            encoding="utf-8",
            sep=',',
            index=False
        )

        bias_summary = combined_eval_df.groupby('free_bias_direction').agg(
            n_steps=('final_better_than_free', 'size'),
            final_better_ratio=('final_better_than_free', 'mean'),
            mean_delta_err_final=('delta_err_final', 'mean'),
            mean_blend_weight=('blend_weight', 'mean'),
            mean_free_bias=('free_bias', 'mean'),
        ).reset_index()
        bias_summary.to_csv(
            test_dir / "runoff_diagnostics_summary_by_bias_direction.csv",
            encoding="utf-8",
            sep=',',
            index=False
        )

        with open(test_dir / "runoff_diagnostics_summary.txt", 'w+', encoding='utf-8') as f:
            f.write(f"basin_count:{len(basin_diagnostics)}\n")
            f.write(f"total_steps_all:{len(combined_df)}\n")
            f.write(f"total_steps_assimilated:{len(combined_eval_df)}\n")
            f.write(f"mean_free_abs_err:{combined_eval_df['free_abs_err'].mean()}\n")
            f.write(f"mean_forecast_abs_err:{combined_eval_df['forecast_abs_err'].mean()}\n")
            f.write(f"mean_final_abs_err:{combined_eval_df['final_abs_err'].mean()}\n")
            f.write(f"forecast_better_ratio:{combined_eval_df['forecast_better_than_free'].mean()}\n")
            f.write(f"final_better_ratio:{combined_eval_df['final_better_than_free'].mean()}\n")
            f.write(f"final_worse_ratio:{combined_eval_df['final_worse_than_free'].mean()}\n")
            f.write(f"mean_delta_err_forecast:{combined_eval_df['delta_err_forecast'].mean()}\n")
            f.write(f"mean_delta_err_final:{combined_eval_df['delta_err_final'].mean()}\n")
            f.write(f"median_delta_err_final:{combined_eval_df['delta_err_final'].median()}\n")
            f.write(f"mean_blend_weight:{combined_eval_df['blend_weight'].mean()}\n")
            f.write(f"median_blend_weight:{combined_eval_df['blend_weight'].median()}\n")

    def _compute_adaptive_obs_error_std(
        self,
        obs_val_norm: torch.Tensor,
        obs_spread_norm: float,
        train_y_mean: torch.Tensor,
        train_y_std: torch.Tensor,
        relative_obs_error_std: float,
    ):
        
        y_std = max(float(train_y_std[0].item()), 1e-6)
        y_mean = float(train_y_mean[0].item())
        # 当前观测在同化时是归一化值，这里先恢复到原尺度，
        # 再按“相对观测值的误差比例”构造基础观测误差。
        obs_val_orig = float(obs_val_norm.item()) * y_std + y_mean

        # 在原始流量尺度上使用相对误差，
        # 并设置一个较小的绝对下限，这样在接近零的径流情况下观测方差不会塌缩
        base_obs_error_std_orig = max(
            abs(obs_val_orig) * float(relative_obs_error_std),
            0.05 * y_std,
        )
        # 再映射回归一化空间，后续 EnKF 扰动观测和统计权重都在这个尺度下工作。
        normalized_obs_error_std = base_obs_error_std_orig / y_std

        # 之后计算上下限时，既考虑基于观测值的相对误差，也考虑基于预测不确定性的误差
        obs_error_floor = max(0.12 * normalized_obs_error_std, 1e-5)
        obs_error_ceiling = max(1.2 * normalized_obs_error_std, obs_error_floor * 4.0)
        adaptive_obs_error_std = max(
            0.45 * normalized_obs_error_std,
            obs_error_floor,
            0.08 * float(obs_spread_norm),
        )
        adaptive_obs_error_std = min(adaptive_obs_error_std, obs_error_ceiling)

        return adaptive_obs_error_std, normalized_obs_error_std, obs_error_floor, obs_error_ceiling

    def _estimate_basin_fixed_xaj_params(self, test_loader):
        """
        Use the trained Transformer-XAJ once to derive a basin-level XAJ
        parameter set, then freeze this set for the mechanistic XAJ+EnKF branch.
        """
        train_x_mean, train_y_mean = test_loader.dataset.get_means()
        train_x_std, train_y_std = test_loader.dataset.get_stds()
        params_chunks = []

        for x_seq, x_seq_mark, _, _, _, _ in test_loader:
            x_seq = x_seq.to(self.device)
            x_seq_mark = x_seq_mark.to(self.device)
            _, _, calibrated_params = self.model(
                x_seq,
                x_seq_mark,
                train_x_mean,
                train_x_std,
                train_y_mean,
                train_y_std,
                return_params=True,
            )
            params_chunks.append(calibrated_params.detach())

        if not params_chunks:
            raise RuntimeError("测试集为空，无法率定固定XAJ参数")

        # Shape: (pred_len, all_samples, 15) -> (pred_len, 1, 15).
        # pred_len>1 时保留各预见期自己的参数均值；pred_len=1 时就是一套流域参数。
        return torch.cat(params_chunks, dim=1).mean(dim=1, keepdim=True)

    def _save_fixed_xaj_params(self, basin_dir, basin, fixed_params):
        param_names = [
            "K", "B", "IM", "UM", "LM", "DM", "C", "SM", "EX",
            "KI", "KG", "CS", "L", "CI", "CG"
        ]
        params_np = fixed_params.detach().cpu().numpy()
        rows = []
        for lead_idx in range(params_np.shape[0]):
            row = {"basin": basin, "pred_day": f"day{lead_idx + 1}"}
            row.update({name: float(params_np[lead_idx, 0, i]) for i, name in enumerate(param_names)})
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            basin_dir / f"{basin}_fixed_xaj_params.csv",
            encoding="utf-8",
            sep=",",
            index=False,
        )
    

    # 新增加的lstm模型的残差数据同化
    def method_lstm_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.02,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.01,
        bias_init_std: float = 0.05,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
    ):
        """Run the baseline LSTM with the online residual-bias EnKF."""
        return self._method_sequence_bias_enkf(
            cfg=cfg,
            expected_model='LSTM',
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
            bias_rho=bias_rho,
            bias_process_std=bias_process_std,
            bias_init_std=bias_init_std,
            bias_max_abs=bias_max_abs,
            innovation_clip=innovation_clip,
        )

    def method_gru_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.02,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.01,
        bias_init_std: float = 0.05,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
    ):
        """Run the baseline GRU with the online residual-bias EnKF."""
        return self._method_sequence_bias_enkf(
            cfg=cfg,
            expected_model='GRU',
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
            bias_rho=bias_rho,
            bias_process_std=bias_process_std,
            bias_init_std=bias_init_std,
            bias_max_abs=bias_max_abs,
            innovation_clip=innovation_clip,
        )

    def method_transformer_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.02,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.01,
        bias_init_std: float = 0.05,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
    ):
        """Run the baseline Transformer with the online residual-bias EnKF."""
        return self._method_sequence_bias_enkf(
            cfg=cfg,
            expected_model='Transformer',
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
            bias_rho=bias_rho,
            bias_process_std=bias_process_std,
            bias_init_std=bias_init_std,
            bias_max_abs=bias_max_abs,
            innovation_clip=innovation_clip,
        )

    def method_mlp_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.02,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.01,
        bias_init_std: float = 0.05,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
    ):
        """Run the MLP baseline with the online residual-bias EnKF."""
        return self._method_sequence_bias_enkf(
            cfg=cfg,
            expected_model='MLP',
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
            bias_rho=bias_rho,
            bias_process_std=bias_process_std,
            bias_init_std=bias_init_std,
            bias_max_abs=bias_max_abs,
            innovation_clip=innovation_clip,
        )

    def method_cnn_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.02,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.01,
        bias_init_std: float = 0.05,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
    ):
        """Run the CNN baseline with the online residual-bias EnKF."""
        return self._method_sequence_bias_enkf(
            cfg=cfg,
            expected_model='CNN',
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
            bias_rho=bias_rho,
            bias_process_std=bias_process_std,
            bias_init_std=bias_init_std,
            bias_max_abs=bias_max_abs,
            innovation_clip=innovation_clip,
        )

    def _method_sequence_bias_enkf(
        self,
        cfg,
        expected_model,
        n_ensemble,
        obs_error_std,
        warmup_steps,
        bias_rho,
        bias_process_std,
        bias_init_std,
        bias_max_abs,
        innovation_clip,
    ):
        if self.cfg['model'] != expected_model:
            raise ValueError(
                f"Bias EnKF requires model={expected_model!r}, got {self.cfg['model']!r}"
            )
        trained_with_runoff = bool(self.run_cfg.get('use_runoff', False))
        testing_with_runoff = bool(cfg.get('use_runoff', False))
        if trained_with_runoff != testing_with_runoff:
            raise ValueError(
                f"{expected_model} train/test runoff settings must match: "
                f"trained use_runoff={trained_with_runoff}, tested use_runoff={testing_with_runoff}"
            )

        return self.method_bias_enkf(
            cfg=cfg,
            n_ensemble=int(cfg.get('enkf_n_ensemble', n_ensemble)),
            obs_error_std=float(cfg.get('enkf_obs_error_std', obs_error_std)),
            warmup_steps=warmup_steps,
            bias_rho=float(cfg.get('enkf_bias_rho', bias_rho)),
            bias_process_std=float(cfg.get('enkf_bias_process_std', bias_process_std)),
            bias_init_std=float(cfg.get('enkf_bias_init_std', bias_init_std)),
            bias_max_abs=float(cfg.get('enkf_bias_max_abs', bias_max_abs)),
            innovation_clip=float(cfg.get('enkf_innovation_clip', innovation_clip)),
            eval_stage=cfg.get('enkf_eval_split', 'test'),
        )

    def method_bias_enkf(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.05,
        warmup_steps: int = 0,
        bias_rho: float = 0.97,
        bias_process_std: float = 0.02,
        bias_init_std: float = 0.01,
        bias_max_abs: float = 3.0,
        innovation_clip: float = 4.0,
        eval_stage: str = 'test',
    ):
        """
        Bias-only EnKF on top of a model free-run.

        The hydrological model is left untouched.  The filter only estimates an
        online residual state b_t in normalized runoff space:

            q_final_t = q_free_t + b_t
            b_t = rho * b_{t-1} + process_noise

        Current observations update the bias ensemble for the next time step, so
        this remains a strict online test rather than current-step correction.
        """
        model_name = self.run_cfg.get('model', self.cfg.get('model', 'unknown'))
        finetune_name = self.cfg.get('finetune_name')
        print(
            f"开始测试: model={model_name}, "
            f"finetune={finetune_name or 'none'}, "
            f"checkpoint_source={'per-basin finetune' if finetune_name else 'shared pretrained'}"
        )
        print("开始模型 free-run + 在线残差Bias EnKF 测试...")
        print(
            f"集合成员数: {n_ensemble}, 观测误差标准差: {obs_error_std}, "
            f"评估划分: {eval_stage}, 预热期步数: {warmup_steps}, "
            "AR(1) 参数由各流域训练集残差标定"
        )

        if eval_stage not in {'val', 'test'}:
            raise ValueError(f"Unsupported EnKF evaluation split: {eval_stage}")
        output_dir = Path(self.run_cfg['test_dir'])
        if eval_stage == 'val':
            output_dir = output_dir / 'validation' / f"train_ar1_obs{obs_error_std:g}_n{n_ensemble}"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.cfg['test_dir'] = output_dir
        self.cfg['data_dir'] = Path(self.run_cfg['data_dir'])
        _, test_loader_dict = self._get_data(cfg=self.cfg, stage=eval_stage, single=True)
        train_cfg = dict(self.cfg)
        train_cfg['stage'] = self.run_cfg.get('stage', 'test')
        train_cfg['data_dir'] = Path(self.run_cfg['data_dir'])
        train_datasets, _ = self._get_data(cfg=train_cfg, stage='train', single=True)

        def update_bias_ensemble(
            bias_ensemble,
            free_mean,
            obs_val,
            obs_error_std_norm,
        ):
            obs_error_std_norm = max(float(obs_error_std_norm), 1e-6)
            simulated_obs = free_mean.detach() + bias_ensemble
            obs_perturbed = obs_val.detach() + torch.randn_like(bias_ensemble) * obs_error_std_norm

            bias_mean = bias_ensemble.mean()
            obs_mean = simulated_obs.mean()
            bias_anomaly = bias_ensemble - bias_mean
            obs_anomaly = simulated_obs - obs_mean
            denom = max(n_ensemble - 1, 1)
            p_xy = torch.sum(bias_anomaly * obs_anomaly) / denom
            p_yy = torch.sum(obs_anomaly * obs_anomaly) / denom + obs_error_std_norm ** 2
            kalman_gain = torch.clamp(p_xy / (p_yy + 1e-9), min=0.0, max=1.0)

            innovation = obs_perturbed - simulated_obs
            innovation_std = torch.sqrt(torch.as_tensor(p_yy, device=bias_ensemble.device) + 1e-9)
            innovation = torch.clamp(
                innovation,
                min=-innovation_clip * innovation_std,
                max=innovation_clip * innovation_std,
            )

            bias_ensemble = bias_ensemble + kalman_gain * innovation
            return torch.clamp(bias_ensemble, min=-bias_max_abs, max=bias_max_abs)
        #=================#

        best_epochs = ["(max_nse)*.pkl"]
        for best_epoch in best_epochs:
            if self.cfg['finetune_name'] is None:
                best_path = list(self.run_cfg['train_dir'].glob(f"{best_epoch}"))
                if len(best_path) == 0:
                    raise FileNotFoundError(f"未找到模型文件: {self.run_cfg['train_dir']}/{best_epoch}")
                print(f"加载模型: {best_path[0]}")
                self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))

            test_result = pd.DataFrame(columns=['basin', 'nse_tci', 'mse_tci', 'nse_ep', 'mse_ep'])
            branch_result = pd.DataFrame(columns=[
                'basin',
                'free_nse_tci', 'bias_enkf_nse_tci', 'final_nse_tci',
                'free_mse_tci', 'bias_enkf_mse_tci', 'final_mse_tci',
                'mean_bias_norm', 'std_bias_norm',
            ])
            tci_result_everyDay = pd.DataFrame(
                columns=['basin', 'pred_day', 'nse_tci', 'mse_tci', 'kge_tci', 'bias_tci', 'tpe_tci']
            )

            self.model.eval()
            with torch.no_grad():
                for basin, test_loader in test_loader_dict.items():
                    print(f"\n处理流域: {basin}")
                    if self.cfg['finetune_name'] is not None:
                        basin_checkpoint_dir = (
                            self.run_cfg['finetune_dir'] / self.cfg['finetune_name'] / basin
                        )
                        basin_checkpoints = list(basin_checkpoint_dir.glob(f"{best_epoch}"))
                        if not basin_checkpoints:
                            raise FileNotFoundError(
                                f"No finetuned checkpoint for {basin} in {basin_checkpoint_dir}"
                            )
                        print(f"[{model_name}][{basin}] 加载微调权重: {basin_checkpoints[0]}")
                        self.model.load_state_dict(
                            torch.load(basin_checkpoints[0], map_location=self.device)
                        )
                    train_x_mean, train_y_mean = test_loader.dataset.get_means()
                    train_x_std, train_y_std = test_loader.dataset.get_stds()

                    train_dataset = train_datasets[basin]
                    train_loader = DataLoader(
                        train_dataset, batch_size=1, shuffle=False, drop_last=False,
                        num_workers=0,
                    )
                    training_residuals = []
                    for train_batch in train_loader:
                        if len(train_batch) != 6:
                            raise ValueError(
                                "Training-set AR calibration requires the six-field "
                                "sequence dataset used by online Bias-EnKF"
                            )
                        train_x, train_x_mark, _, train_y_future, _, _ = train_batch
                        train_x = train_x.to(self.device)
                        train_x_mark = train_x_mark.to(self.device)
                        train_y_future = train_y_future.to(self.device)
                        train_free, _ = self.model(
                            train_x, train_x_mark, train_x_mean, train_x_std,
                            train_y_mean, train_y_std,
                        )
                        training_residuals.append(
                            float((train_y_future[0, 0, 0] - train_free[0, -self.run_cfg['pred_len'], 0]).item())
                        )
                    

                    # 对于每个流域一个自定义的AR(1)参数，使用训练集残差来标定。这里可以选择使用训练集残差的自相关系数和标准差作为AR(1)参数，也可以直接使用用户指定的bias_rho和bias_process_std。
                    # basin_rho_fit, basin_process_std_fit = fit_residual_ar1(training_residuals)
                    # print(
                    #     f"[{basin}] 训练集 AR(1) 标定: rho={basin_rho_fit:.4f}, "
                    #     f"process_std={basin_process_std_fit:.6f}"
                    # )
                    basin_rho_fit = bias_rho
                    basin_process_std_fit = bias_process_std


                    basin_pred_tci = []
                    basin_pred_ep = []
                    basin_free_tci = []
                    basin_obs = []
                    basin_bias_mean = []
                    basin_bias_std = []
                    basin_rho = []
                    basin_process_std = []

                    bias_ensemble = torch.randn(
                        n_ensemble, device=self.device, dtype=torch.float32
                    ) * bias_init_std

                    total_time_step = 0
                    past_len = self.run_cfg["past_len"]
                    pred_len = self.run_cfg["pred_len"]

                    for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ in test_loader:
                        x_seq = x_seq.to(self.device)
                        x_seq_mark = x_seq_mark.to(self.device)
                        y_seq_future = y_seq_future.to(self.device)
                        current_time_step = total_time_step + 1

                        past_len = y_seq_past.shape[1]
                        pred_len = y_seq_future.shape[1]
                        assert pred_len == self.run_cfg["pred_len"]

                        free_tci, free_ep = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                        )
                        free_tci_future = free_tci[:, -pred_len:, :]
                        free_ep_future = free_ep[:, -pred_len:, :]
                        free_mean = free_tci_future[:, 0, 0].mean()

                        step_rho = basin_rho_fit
                        step_process_std = basin_process_std_fit

                        bias_ensemble = step_rho * bias_ensemble
                        if step_process_std > 0:
                            bias_ensemble = bias_ensemble + torch.randn_like(bias_ensemble) * step_process_std
                        bias_ensemble = torch.clamp(
                            bias_ensemble, min=-bias_max_abs, max=bias_max_abs
                        )
                        applied_bias = bias_ensemble.mean()
                        final_tci = free_tci_future + applied_bias
                        final_ep = free_ep_future

                        obs_val = y_seq_future[0, 0, 0].float().to(self.device)
                        obs_spread = float(bias_ensemble.std(unbiased=False).item())
                        y_std = max(float(train_y_std[0].item()), 1e-6)
                        obs_val_orig = float(obs_val.item()) * y_std + float(train_y_mean[0].item())
                        adaptive_obs_error_std = bias_observation_error_std(
                            observation=obs_val_orig,
                            train_std=y_std,
                            relative_std=obs_error_std,
                        )
                        bias_ensemble = update_bias_ensemble(
                            bias_ensemble=bias_ensemble,
                            free_mean=free_mean,
                            obs_val=obs_val,
                            obs_error_std_norm=adaptive_obs_error_std,
                        )
                        total_time_step = current_time_step
                        if total_time_step > warmup_steps:
                            basin_pred_tci.append(final_tci)
                            basin_pred_ep.append(final_ep)
                            basin_free_tci.append(free_tci_future)
                            basin_obs.append(y_seq_future)
                            basin_bias_mean.append(float(applied_bias.item()))
                            basin_bias_std.append(obs_spread)
                            basin_rho.append(step_rho)
                            basin_process_std.append(step_process_std)

                        # if current_time_step % 100 == 0:
                        #     free_err = abs(float(obs_val.item()) - float(free_mean.item()))
                        #     final_err = abs(float(obs_val.item()) - float(final_tci[:, 0, 0].mean().item()))
                        #     print(
                        #         f"  [{basin}] bias_step={current_time_step:04d}, "
                        #         f"obs={obs_val.item():.4f}, "
                        #         f"free={free_mean.item():.4f}, "
                        #         f"bias={applied_bias.item():.4f}, "
                        #         f"final={final_tci[:, 0, 0].mean().item():.4f}, "
                        #         f"free_err={free_err:.4f}, final_err={final_err:.4f}, "
                        #         f"bias_std={obs_spread:.4f}, obs_err={adaptive_obs_error_std:.4f}"
                        #     )

                    if not basin_pred_tci:
                        print(f"  {basin}: warmup_steps 过长，没有可评估样本，跳过")
                        continue

                    print(f"测试天数为: {total_time_step}")
                    basin_tci_norm = torch.cat(basin_pred_tci)
                    basin_ep_norm = torch.cat(basin_pred_ep)
                    basin_free_tci_norm = torch.cat(basin_free_tci)
                    basin_obs_norm = torch.cat(basin_obs)

                    final_pred_norm = torch.cat((basin_tci_norm, basin_ep_norm), dim=2).cpu().numpy()
                    free_pred_norm = torch.cat((basin_free_tci_norm, basin_ep_norm), dim=2).cpu().numpy()
                    basin_obs_all = basin_obs_norm.cpu().numpy()

                    basin_tci_all = test_loader.dataset.local_rescale(final_pred_norm, variable='output')[:, :, 0:1]
                    basin_ep_all = test_loader.dataset.local_rescale(final_pred_norm, variable='output')[:, :, 1:2]
                    basin_free_tci_all = test_loader.dataset.local_rescale(free_pred_norm, variable='output')[:, :, 0:1]
                    basin_obs_tci_all = test_loader.dataset.local_rescale(basin_obs_all, variable='output')[:, :, 0:1]
                    basin_obs_ep_all = test_loader.dataset.local_rescale(basin_obs_all, variable='output')[:, :, 1:2]

                    data_length = len(basin_obs_tci_all.reshape(-1, pred_len).tolist())
                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in self.cfg['forcing_type']:
                        date_split_idx = {'train': 0, 'val': 1, 'test': 2}[eval_stage]
                        start_date = (
                            pd.to_datetime(test_loader.dataset.start_dates[date_split_idx])
                            + pd.Timedelta(days=past_len + warmup_steps)
                        )
                        pd_range = pd.date_range(start=start_date, periods=data_length, freq='D')
                    else:
                        date_index = pd.to_datetime(test_loader.dataset.date_index_dict[basin])
                        pd_range = date_index[past_len + warmup_steps:past_len + warmup_steps + data_length]

                    predict_result = pd.DataFrame(
                        data={
                            'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                            'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                            'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                            'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist(),
                            'free_tci': basin_free_tci_all.reshape(-1, pred_len).tolist(),
                            'bias_norm': basin_bias_mean,
                            'bias_std_norm': basin_bias_std,
                            'bias_rho': basin_rho,
                            'bias_process_std': basin_process_std,
                        },
                        index=pd_range,
                    )

                    basin_dir = self.cfg["test_dir"] / 'basins' / basin
                    if not os.path.isdir(basin_dir):
                        basin_dir.mkdir(parents=True)
                    predict_result.to_csv(
                        basin_dir / f"{basin}_data.txt",
                        encoding="utf-8",
                        sep=',',
                        index_label="start_date"
                    )
                #     #==========#
                #     # ============================================================
                #     # 绘图：EnKF vs free vs obs
                #     # ============================================================
                #     import matplotlib.pyplot as plt
                #     import matplotlib.dates as mdates
                #     import numpy as np

                #     # 取第 1 天预测作为逐日序列（pred_len 的第 0 天）
                #     # 形状: [T, pred_len, 1] -> [T]
                #     obs_day1  = basin_obs_tci_all.reshape(-1, pred_len)[:, 0]
                #     pred_day1 = basin_tci_all.reshape(-1, pred_len)[:, 0]
                #     free_day1 = basin_free_tci_all.reshape(-1, pred_len)[:, 0]

                #     # 对齐时间长度
                #     T = min(len(pd_range), len(obs_day1), len(pred_day1), len(free_day1))
                #     dates = pd_range[:T]
                #     obs_day1  = obs_day1[:T]
                #     pred_day1 = pred_day1[:T]
                #     free_day1 = free_day1[:T]

                #     # ---------- 图1：全时段折线图 ----------
                #     fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                #                             gridspec_kw={'height_ratios': [3, 1]})

                #     ax = axes[0]
                #     ax.plot(dates, obs_day1,  color='black', lw=1.6, label='obs_tci (真实值)')
                #     ax.plot(dates, free_day1, color='tab:blue', lw=1.2, alpha=0.8, label='free_tci (不加EnKF)')
                #     ax.plot(dates, pred_day1, color='tab:red',  lw=1.2, alpha=0.9, label='pred_tci (EnKF)')
                #     ax.set_ylabel('TCI')
                #     ax.set_title(f'Basin {basin}  |  EnKF vs free vs obs  (day-1 forecast)')
                #     ax.legend(loc='upper right')
                #     ax.grid(alpha=0.3)

                #     # 下图画 bias_norm
                #     ax2 = axes[1]
                #     ax2.plot(dates, basin_bias_mean[:T], color='tab:green', lw=1.0, label='bias_norm')
                #     ax2.axhline(0, color='gray', ls='--', lw=0.8)
                #     ax2.set_ylabel('bias_norm')
                #     ax2.set_xlabel('Date')
                #     ax2.legend(loc='upper right')
                #     ax2.grid(alpha=0.3)

                #     ax2.xaxis.set_major_locator(mdates.YearLocator())
                #     ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
                #     plt.tight_layout()
                #     plt.savefig(basin_dir / f"{basin}_timeseries_enkf_vs_free.png", dpi=150)
                #     plt.close()

                #     # ---------- 图2：峰值段放大图 ----------
                #     # 自动找 obs 的前 5 个局部峰值
                #     from scipy.signal import find_peaks
                #     peaks, _ = find_peaks(obs_day1, distance=30, prominence=0.5)
                #     # 按峰值高度排序，取前 5 个
                #     peaks = peaks[np.argsort(obs_day1[peaks])[::-1]][:5]
                #     peaks = np.sort(peaks)

                #     if len(peaks) > 0:
                #         n = len(peaks)
                #         fig, axes = plt.subplots(n, 1, figsize=(14, 3*n), sharex=False)
                #         if n == 1:
                #             axes = [axes]

                #         for i, p in enumerate(peaks):
                #             lo = max(0, p - 30)
                #             hi = min(T, p + 30)
                #             ax = axes[i]
                #             ax.plot(dates[lo:hi], obs_day1[lo:hi],  'k-',  lw=1.8, label='obs')
                #             ax.plot(dates[lo:hi], free_day1[lo:hi], 'b--', lw=1.3, label='free (不加EnKF)')
                #             ax.plot(dates[lo:hi], pred_day1[lo:hi], 'r-',  lw=1.5, label='pred (EnKF)')
                #             ax.axvline(dates[p], color='gray', ls=':', lw=1)

                #             obs_p  = obs_day1[p]
                #             free_p = free_day1[p]
                #             pred_p = pred_day1[p]
                #             ax.set_title(
                #                 f'Peak {i+1} @ {dates[p].date()}  |  '
                #                 f'obs={obs_p:.3f}, free={free_p:.3f} (err={abs(free_p-obs_p):.3f}), '
                #                 f'pred={pred_p:.3f} (err={abs(pred_p-obs_p):.3f})'
                #             )
                #             ax.set_ylabel('TCI')
                #             ax.legend(loc='upper right')
                #             ax.grid(alpha=0.3)

                #         plt.tight_layout()
                #         plt.savefig(basin_dir / f"{basin}_peaks_zoom.png", dpi=150)
                #         plt.close()

                #     # ---------- 图3：峰值误差柱状图 ----------
                #     if len(peaks) > 0:
                #         obs_p  = obs_day1[peaks]
                #         free_p = free_day1[peaks]
                #         pred_p = pred_day1[peaks]

                #         err_free = np.abs(free_p - obs_p)
                #         err_pred = np.abs(pred_p - obs_p)

                #         x = np.arange(len(peaks))
                #         width = 0.35

                #         plt.figure(figsize=(max(8, 2*len(peaks)), 5))
                #         plt.bar(x - width/2, err_free, width, label='free (不加EnKF)', color='tab:blue', alpha=0.8)
                #         plt.bar(x + width/2, err_pred, width, label='pred (EnKF)',     color='tab:red',  alpha=0.8)
                #         plt.xticks(x, [d.strftime('%Y-%m-%d') for d in dates[peaks]], rotation=45)
                #         plt.ylabel('Peak absolute error')
                #         plt.title(f'Basin {basin}  |  Peak error: EnKF vs free')
                #         plt.legend()
                #         plt.grid(alpha=0.3, axis='y')
                #         plt.tight_layout()
                #         plt.savefig(basin_dir / f"{basin}_peak_error_bar.png", dpi=150)
                #         plt.close()
                # # ============================================================
                    #==========#
                    nse_value = np.array([
                        calc_nse(basin_obs_tci_all, basin_tci_all)[0],
                        calc_nse(basin_obs_ep_all, basin_ep_all)[0],
                    ])
                    mse_value = np.array([
                        calc_mse(basin_tci_all, basin_obs_tci_all)[0],
                        calc_mse(basin_ep_all, basin_obs_ep_all)[0],
                    ])
                    free_nse_tci = calc_nse(basin_obs_tci_all, basin_free_tci_all)[0]
                    free_mse_tci = calc_mse(basin_free_tci_all, basin_obs_tci_all)[0]

                    print(nse_value, mse_value)

                    test_result = pd.concat([
                        test_result,
                        pd.DataFrame({
                            'basin': [basin],
                            'nse_tci': [nse_value[0]],
                            'mse_tci': [mse_value[0]],
                            'nse_ep': [nse_value[1]],
                            'mse_ep': [mse_value[1]],
                        })
                    ])
                    branch_result = pd.concat([
                        branch_result,
                        pd.DataFrame({
                            'basin': [basin],
                            'free_nse_tci': [free_nse_tci],
                            'bias_enkf_nse_tci': [nse_value[0]],
                            'final_nse_tci': [nse_value[0]],
                            'free_mse_tci': [free_mse_tci],
                            'bias_enkf_mse_tci': [mse_value[0]],
                            'final_mse_tci': [mse_value[0]],
                            'mean_bias_norm': [float(np.mean(basin_bias_mean))],
                            'std_bias_norm': [float(np.std(basin_bias_mean))],
                        })
                    ])

                    if not predict_result.empty:
                        basin_start_time = predict_result.index.min()
                        basin_end_time = predict_result.index.max()
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        basin_start_time = date_index.min()
                        basin_end_time = date_index.max()
                    start_str = basin_start_time.strftime('%Y-%m-%d')
                    end_str = basin_end_time.strftime('%Y-%m-%d')
                    print("=" * 50)
                    print(f"【流域 {basin} statistical strict 测试时间范围】")
                    print(f"开始时间：{start_str}")
                    print(f"结束时间：{end_str}")
                    print("=" * 50)

                    id = [[], []]
                    for i in range(1, pred_len + 1):
                        id[0].append(basin)
                        id[1].append(f'day{i}')
                    tci_result_everyDay = pd.concat([
                        tci_result_everyDay,
                        pd.DataFrame({
                            'basin': id[0],
                            'pred_day': id[1],
                            'nse_tci': np.array(calc_nse(basin_obs_tci_all, basin_tci_all)[1]).flatten(),
                            'mse_tci': np.array(calc_mse(basin_obs_tci_all, basin_tci_all)[1]).flatten(),
                            'bias_tci': np.array(calc_bias(basin_obs_tci_all, basin_tci_all)[1]).flatten(),
                            'kge_tci': np.array(calc_kge(basin_obs_tci_all, basin_tci_all)[1]).flatten(),
                            'tpe_tci': np.array(calc_tpe(basin_obs_tci_all, basin_tci_all, 0.02)[1]).flatten(),
                        })
                    ])

            print(test_result)
            test_result.to_csv(
                self.cfg["test_dir"] / f"loss_data_{best_epoch}.txt",
                encoding="utf-8",
                sep=',',
                index_label='basin'
            )
            branch_result.to_csv(
                self.cfg["test_dir"] / f"branch_loss_data_{best_epoch}.txt",
                encoding="utf-8",
                sep=',',
                index=False
            )
            tci_result_everyDay.to_csv(
                self.cfg["test_dir"] / f"loss_data_everyDay_{best_epoch}.txt",
                encoding="utf-8",
                sep=',',
                index_label='basin'
            )

            results_value = test_result.values
            if len(results_value) > 0:
                tci_nse = results_value[:, 1]
                tci_mse = results_value[:, 2]
                ep_nse = results_value[:, 3]
                ep_mse = results_value[:, 4]
                with open(self.cfg["test_dir"] / f"test_statistics_{best_epoch}.txt", 'w+') as f:
                    f.write("tci:\n")
                    f.write(f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n")
                    f.write(f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
                    f.write("ep:\n")
                    f.write(f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n")
                    f.write(f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")

            if not tci_result_everyDay.empty:
                numeric_metric_cols = [
                    col for col in ['nse_tci', 'mse_tci', 'bias_tci', 'kge_tci', 'tpe_tci']
                    if col in tci_result_everyDay.columns
                ]
                target_cols = ['pred_day'] + numeric_metric_cols
                tci_nse_mean = tci_result_everyDay[target_cols].groupby('pred_day').mean()
                tci_nse_median = tci_result_everyDay[target_cols].groupby('pred_day').median()
                test = pd.concat([tci_nse_mean, tci_nse_median]).reset_index(drop=False)
                s = ['mean' for _ in range(pred_len)] + ['median' for _ in range(pred_len)]
                test.insert(0, 'statistics', s)
                test.set_index(['statistics', 'pred_day'], inplace=True)
                test.to_csv(
                    self.cfg["test_dir"] / f"test_statistics_everyDay_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=','
                )

        return

    # 最新的方法，在 test_with_ensemble_assimilation 的基础上增加了统计权重计算，并将其应用于同化结果的融合
    def method(
        self,
        cfg,
        n_ensemble: int = 100,
        obs_error_std: float = 0.05,
        warmup_steps: int = 0,
    ):
        return self.method_bias_enkf(
            cfg=cfg,
            n_ensemble=n_ensemble,
            obs_error_std=obs_error_std,
            warmup_steps=warmup_steps,
        )

        """
        当前实验使用的主 EnKF 测试路径。

        每个时间步都保留两条 runoff 预测分支：free-run 和 ensemble forecast，
        再根据它们和当前观测的一致性计算统计权重，对两条预测分支做融合。
        EnKF 更新本身仍然只负责状态传播，不直接生成当前步 runoff。
        """
        print("开始集合数据同化统计权重测试...")
        print(f"集合成员数: {n_ensemble}, 观测误差标准差: {obs_error_std}, 预热期步数: {warmup_steps}")
        
        # 保存输出图像开关
        save_runoff_diagnostics = False
        # 在线融合：当前步输出使用上一时刻已经形成的权重。
        use_forecast_only_output = False

        self.cfg['test_dir'] = Path(self.run_cfg['test_dir'])
        self.cfg['data_dir'] = Path(self.run_cfg['data_dir'])

        _, test_loader_dict = self._get_data(cfg=self.cfg, stage='test', single=True)

        # 生成径流日志图像
        def make_runoff_diagnostic_record(
            time_step,
            phase,
            obs_tci_norm,
            free_tci_norm,
            forecast_tci_norm,
            final_tci_norm,
        ):
            return {
                'time_step': time_step,
                'phase': phase,
                'enkf_updated': 0,
                'obs_tci_norm': float(obs_tci_norm),
                'obs_assim_used_tci_norm': float(obs_tci_norm),
                'free_tci_norm': float(free_tci_norm),
                'forecast_tci_norm': float(forecast_tci_norm),
                'final_tci_norm': float(final_tci_norm),
                'blend_weight': 0.0,
                'likelihood_logit': np.nan,
                'free_residual_z': np.nan,
                'forecast_residual_z': np.nan,
                'obs_error_std_norm': np.nan,
                'obs_spread_norm': np.nan,
                'next_blend_weight': np.nan,
            }

        best_epochs = ["(max_nse)*.pkl"]
        for best_epoch in best_epochs:
            if self.cfg['finetune_name'] is None:
                best_path = list(self.run_cfg['train_dir'].glob(f"{best_epoch}"))
                print(f"加载模型: {best_path[0]}")
                self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))
 

            test_result = pd.DataFrame(columns=['basin', 'nse_tci', 'mse_tci', 'nse_ep', 'mse_ep'])
            tci_result_everyDay = pd.DataFrame(
                columns=['basin', 'pred_day', 'nse_tci', 'mse_tci', 'kge_tci', 'bias_tci', 'tpe_tci'])
            basin_diagnostics = {}

            self.model.eval()

            #========================测试开始==================#
            with torch.no_grad():
                for basin_idx, (basin, test_loader) in enumerate(test_loader_dict.items()):
                    print(f"\n处理流域: {basin}")
                    basin_pred_tci = []
                    basin_pred_ep = []
                    basin_obs = []
                    diagnostics_records = []

                    # 读取均值（mean）和标准差（std）用于后续的归一化处理和EnKF参数设置
                    train_x_mean, train_y_mean = test_loader.dataset.get_means()
                    train_x_std, train_y_std = test_loader.dataset.get_stds()

                    # 归一化的观测误差标准差计算，确保与训练数据的尺度相匹配
                    if n_ensemble < 20:
                        init_spread_factor = 0.25 # 初始扩散因子
                        forecast_inflation = 1.18 # 预报阶段的协方差膨胀因子，较小的ensemble需要更强的膨胀来保持多样性
                        analysis_inflation = 1.08 # 分析阶段的协方差膨胀因子，较小的ensemble同样需要更强的膨胀来补偿样本不足带来的过拟合风险
                    elif n_ensemble < 50:
                        init_spread_factor = 0.18
                        forecast_inflation = 1.10
                        analysis_inflation = 1.05
                    else:
                        init_spread_factor = 0.12
                        forecast_inflation = 1.05
                        analysis_inflation = 1.02

                    # 初始化EnKF的默认状态，如果模型自举失败则使用这些默认值。
                    if self.cfg['model'] == "Tank":
                        model_type = 'Tank'
                        fallback_initial_states = torch.tensor(
                            [[5.0, 10.0, 15.0, 20.0]], device=self.device
                        )
                    elif self.cfg['model'] == "Xaj":
                        model_type = 'XAJ'
                        fallback_initial_states = torch.tensor(
                            [[5.0, 37.5, 45.0, 5.0, 0.1, 0.1, 0.1]], device=self.device
                        )
                    else:
                        raise NotImplementedError(
                            f"test_with_ensemble_assimilation_statistical_weight 目前仅支持 Xaj/Tank，收到: {self.cfg['model']}"
                        )

                    data_iter = iter(test_loader)
                    try:
                        first_batch = next(data_iter)
                    except StopIteration:
                        print(f"  {basin}: 测试集为空，跳过")
                        continue

                    #==================1.利用模型自举获取初始状态并初始化EnKF================#

                    # 处理第一个批次的数据，进行模型自举以获取初始状态
                    x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ = first_batch
                    x_seq = x_seq.to(self.device)
                    x_seq_mark = x_seq_mark.to(self.device)
                    y_seq_past = y_seq_past.to(self.device)
                    y_seq_future = y_seq_future.to(self.device)

                    past_len = y_seq_past.shape[1]
                    pred_len = y_seq_future.shape[1]
                    assert pred_len == self.run_cfg["pred_len"]

                    try:
                        first_pred_tci, first_pred_ep, bootstrap_states = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            return_states=True,
                        )
                        initial_states = bootstrap_states.mean(dim=0, keepdim=True).detach()
                    except Exception as e:
                        print(f"  {basin}: 自举状态失败，退回默认初值，原因: {e}")
                        initial_states = fallback_initial_states
                        first_pred_tci, first_pred_ep = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                        )

                    first_pred_tci_future = first_pred_tci[:, -pred_len:, :]
                    first_pred_ep_future = first_pred_ep[:, -pred_len:, :]
                    first_obs_val = y_seq_future[0, 0, 0].float().to(self.device)

                    # 用来计算出适应性观测误差标准差的输入值，确保EnKF在初始状态下就有一个合理的观测误差设定，避免过度信任初始预测或观测。
                    (
                        _,
                        first_normalized_obs_error_std,
                        first_obs_error_floor,
                        _,
                    ) = self._compute_adaptive_obs_error_std(
                        obs_val_norm=first_obs_val,
                        obs_spread_norm=0.0,
                        train_y_mean=train_y_mean,
                        train_y_std=train_y_std,
                        relative_obs_error_std=obs_error_std,
                    )

                    enkf = EnKF_XAJ(
                        n_ensemble=n_ensemble,
                        state_dim=initial_states.shape[1],
                        model_type=model_type,
                        covariance_inflation=forecast_inflation,
                        min_obs_error_std=first_obs_error_floor,
                        innovation_clip=4.0,
                        state_increment_limit=4.0,
                    )
                    enkf.initialize_ensemble(initial_states, spread_factor=init_spread_factor)
                    if model_type == 'XAJ' and initial_states.shape[1] == 7:
                        # fr 是由产流过程诊断出的面积比例，直接用径流观测更新它容易把非线性产流结构推坏。
                        enkf.update_state_mask = [
                            idx for idx, state_name in enumerate(enkf.state_names)
                            if state_name != 'fr'
                        ]
                    print(
                        f"  {basin}: 统计权重EnKF初始化完成，模型类型={model_type}, "
                        f"state_dim={initial_states.shape[1]}, "
                        f"同化状态={['all'] if enkf.update_state_mask is None else [enkf.state_names[idx] for idx in enkf.update_state_mask]}, "
                        f"初始状态均值={initial_states.squeeze(0).cpu().numpy().round(4)}"
                    )

                    total_time_step = 0
                    # 在线版：当前步只能使用上一时刻已经可用的融合权重。
                    current_blend_weight = 0.0

                    #==============2.设计批处理函数提高效率================#

                    # 批量处理ensemble预测的函数
                    # 从传播后的状态集合出发，对所有集合成员运行当前 forcing 窗口。
                    def run_ensemble_model(x_batch, x_mark_batch, ensemble_states):
                        ensemble_size = ensemble_states.shape[0]
                        x_seq_ensemble = x_batch.repeat(ensemble_size, 1, 1)
                        x_seq_mark_ensemble = x_mark_batch.repeat(ensemble_size, 1, 1)
                        y_hat_tci, y_hat_ep, final_states = self.model(
                            x_seq_ensemble,
                            x_seq_mark_ensemble,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            initial_states=ensemble_states,
                            return_states=True,
                        )
                        return (
                            y_hat_tci[:, -pred_len:, :].unsqueeze(1),
                            y_hat_ep[:, -pred_len:, :].unsqueeze(1),
                            final_states,
                        )

                    total_time_step += 1

                    # 统计画图需要的信息，但不直接参与同化计算，避免对核心循环性能造成影响。
                    if total_time_step > warmup_steps:
                        basin_pred_tci.append(first_pred_tci_future)
                        basin_pred_ep.append(first_pred_ep_future)
                        basin_obs.append(y_seq_future)
                        if save_runoff_diagnostics:
                            diagnostics_records.append(
                                make_runoff_diagnostic_record(
                                    time_step=total_time_step,
                                    phase='bootstrap_free_run',
                                    obs_tci_norm=y_seq_future[0, 0, 0].item(),
                                    free_tci_norm=first_pred_tci_future[:, 0, 0].mean().item(),
                                    forecast_tci_norm=first_pred_tci_future[:, 0, 0].mean().item(),
                                    final_tci_norm=first_pred_tci_future[:, 0, 0].mean().item(),
                                )
                            )

                    #==================3.核心循环：每个时间步的预测、同化和统计权重计算================#
                    
                    # 核心训练过程
                    for x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ in data_iter:
                        x_seq = x_seq.to(self.device)
                        x_seq_mark = x_seq_mark.to(self.device)
                        y_seq_past = y_seq_past.to(self.device)
                        y_seq_future = y_seq_future.to(self.device)
                        current_time_step = total_time_step + 1

                        past_len = y_seq_past.shape[1]
                        pred_len = y_seq_future.shape[1]
                        assert pred_len == self.run_cfg["pred_len"]

                        # 分支 A：当前步的确定性 free-run。
                        free_tci, free_ep, free_states = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            return_states=True,
                        )
                        free_tci_future = free_tci[:, -pred_len:, :]
                        free_ep_future = free_ep[:, -pred_len:, :]

                        # 分支 B：用上一步传播而来的状态集合生成当前步 forecast。
                        batch_tci_tensor, batch_ep_tensor, forecasted_states = run_ensemble_model(
                            x_seq,
                            x_seq_mark,
                            enkf.state_ensemble,
                        )
                        batch_tci_mean = batch_tci_tensor.mean(dim=0)
                        batch_ep_mean = batch_ep_tensor.mean(dim=0)

                        # 在线融合：当前步输出使用上一时刻已经形成的权重，
                        # 不能使用当前时刻观测决定当前时刻的组合方式。
                        applied_blend_weight = 1.0 if use_forecast_only_output else current_blend_weight
                        final_tci_mean = (
                            (1.0 - applied_blend_weight) * free_tci_future
                            + applied_blend_weight * batch_tci_mean
                        )
                        final_ep_mean = (
                            (1.0 - applied_blend_weight) * free_ep_future
                            + applied_blend_weight * batch_ep_mean
                        )

                        enkf.state_ensemble = forecasted_states
                        enkf.inflate_ensemble(inflation_factor=forecast_inflation)

                        # 两条预测分支都生成后，再用当前观测更新后验状态；
                        # 随后为当前步的两条 runoff 分支计算 blend_weight。
                        diagnostic_record = None
                        if save_runoff_diagnostics:
                            diagnostic_record = make_runoff_diagnostic_record(
                                time_step=current_time_step,
                                phase='assimilation',
                                obs_tci_norm=y_seq_future[0, 0, 0].item(),
                                free_tci_norm=free_tci_future[:, 0, 0].mean().item(),
                                forecast_tci_norm=batch_tci_mean[:, 0, 0].mean().item(),
                                final_tci_norm=final_tci_mean[:, 0, 0].mean().item(),
                            )
                        try:
                            # 获取真实观测值（obs_val）和集合模拟观测值（ensemble_sim_obs）
                            obs_val = y_seq_future[0, 0, 0].float().to(self.device)
                            ensemble_sim_obs = batch_tci_tensor[:, 0, 0, 0].reshape(-1).to(self.device)

                            # 计算集合模拟观测的均值和标准差，并进行必要的调整以确保数值稳定性
                            forecast_mean = ensemble_sim_obs.mean()
                            obs_spread = float(ensemble_sim_obs.std(unbiased=False).item())
                            # 防止集合塌陷，添加随机噪声以保持观测空间的多样性
                            if obs_spread < 1e-6:
                                ensemble_sim_obs = ensemble_sim_obs + torch.randn_like(ensemble_sim_obs) * max(
                                    first_normalized_obs_error_std * 0.1, 1e-4
                                )
                                obs_spread = float(ensemble_sim_obs.std(unbiased=False).item())
                                forecast_mean = ensemble_sim_obs.mean()

                            # 计算自适应的观测误差标准差，先按当前观测原值的相对比例构造基础误差，
                            # 再结合集合模拟观测的 spread 做上下限约束。
                            (
                                adaptive_obs_error_std,
                                _,
                                obs_error_floor,
                                obs_error_ceiling,
                            ) = self._compute_adaptive_obs_error_std(
                                obs_val_norm=obs_val,
                                obs_spread_norm=obs_spread,
                                train_y_mean=train_y_mean,
                                train_y_std=train_y_std,
                                relative_obs_error_std=obs_error_std,
                            )
                            adaptive_obs_error_std = min(
                                max(adaptive_obs_error_std, obs_error_floor),
                                obs_error_ceiling,
                            )

                            enkf.update(
                                obs_val,                                # 真实z观测值
                                ensemble_sim_obs,                       # 集合模拟的z观测值
                                adaptive_obs_error_std,                 # 自适应的观测误差标准差    
                                obs_error_floor=obs_error_floor,        # 观测误差下限
                                covariance_inflation=forecast_inflation,# 预报阶段的协方差膨胀因子
                                innovation_clip=4.0,                    # 创新项裁剪阈值
                                state_increment_limit=2.5,              # 状态增量限制阈值
                            )
                            enkf.inflate_ensemble(inflation_factor=analysis_inflation)

                            # 后验状态只留给下一步传播；
                            # 当前步 runoff 仍然来自下面两条预测分支的融合。
                            analysis_state_ensemble = enkf.state_ensemble.clone()

                            # 扰动观测只用于随机 EnKF 分析更新；
                            # 当前步权重已经在进入本步前确定，这里基于 y_t 计算的是
                            # 下一步要使用的在线融合权重。
                            obs_used = obs_val

                            stat_blend_weight, likelihood_logit, free_residual, forecast_residual = self._compute_statistical_blend_weight(
                                free_mean=free_tci_future[:, 0, 0].mean(),
                                forecast_mean=forecast_mean,
                                obs_val=obs_used,
                                obs_spread=obs_spread,
                                obs_error_std=adaptive_obs_error_std,
                            )
                            next_blend_weight = stat_blend_weight

                            if save_runoff_diagnostics:
                                diagnostic_record.update({
                                    'enkf_updated': 1,
                                    'obs_assim_used_tci_norm': float(obs_used.item()),
                                    'forecast_tci_norm': float(forecast_mean.item()),
                                    'final_tci_norm': float(final_tci_mean[:, 0, 0].mean().item()),
                                    'blend_weight': float(applied_blend_weight),
                                    'next_blend_weight': float(next_blend_weight),
                                    'likelihood_logit': float(likelihood_logit),
                                    'free_residual_z': float(free_residual),
                                    'forecast_residual_z': float(forecast_residual),
                                    'obs_error_std_norm': float(adaptive_obs_error_std),
                                    'obs_spread_norm': float(obs_spread),
                                })

                            enkf.state_ensemble = analysis_state_ensemble.clone()
                            enkf._apply_constraints(add_jitter=True)
                            current_blend_weight = float(next_blend_weight)

                            if current_time_step % 100 == 0:
                                print(
                                    f"  [{basin}] stat_step={current_time_step:04d}, "
                                    f"obs={obs_val.item():.4f}, "
                                    f"free={free_tci_future[:, 0, 0].mean().item():.4f}, "
                                    f"forecast={forecast_mean.item():.4f}, "
                                    f"final_tci={final_tci_mean[:, 0, 0].mean().item():.4f}, "
                                    f"logit={likelihood_logit:.2f}, "
                                    f"z_free={free_residual:.2f}, "
                                    f"z_forecast={forecast_residual:.2f}, "
                                    f"blend_weight={applied_blend_weight:.2f}, "
                                    f"next_blend_weight={float(next_blend_weight):.2f}"
                                )
                        except Exception as e:
                            print(f"Warning: Statistical EnKF Update Step failed at step {current_time_step}: {e}")
                            if save_runoff_diagnostics:
                                diagnostic_record.update({
                                    'phase': 'fallback_forecast_only',
                                    'final_tci_norm': float(final_tci_mean[:, 0, 0].mean().item()),
                                })

                        total_time_step = current_time_step
                        if total_time_step > warmup_steps:
                            basin_pred_tci.append(final_tci_mean)
                            basin_pred_ep.append(final_ep_mean)
                            basin_obs.append(y_seq_future)
                            if save_runoff_diagnostics:
                                diagnostics_records.append(diagnostic_record)

                    #==========================end=======================#
                    # 后面就是正常的统计计算出来的结果以及计算nse和mse
                    print(f"测试天数为:", total_time_step)
                    basin_tci_all = torch.cat(basin_pred_tci)
                    basin_ep_all = torch.cat(basin_pred_ep)
                    basin_pred_all = torch.cat((basin_tci_all, basin_ep_all), dim=2).cpu().numpy()

                    basin_tci_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 0:1]
                    basin_ep_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 1:2]

                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in cfg['forcing_type']:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()
                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]
                    else:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()
                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]

                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in self.cfg['forcing_type']:
                        data_length = len(basin_obs_tci_all.reshape(-1, pred_len).tolist())
                        start_date = (
                                pd.to_datetime(test_loader.dataset.start_dates[2])
                                + pd.Timedelta(days=past_len + warmup_steps)
                        )
                        pd_range = pd.date_range(
                            start=start_date,
                            periods=data_length,
                            freq='D'
                        )

                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=pd_range)
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        date_index = date_index[past_len:len(date_index) - pred_len + 1]
                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=date_index)

                    basin_dir = self.cfg["test_dir"] / 'basins' / basin
                    if not os.path.isdir(basin_dir):
                        basin_dir.mkdir(parents=True)
                    predict_result.to_csv(
                        basin_dir / f"{basin}_data.txt",
                        encoding="utf-8",
                        sep=',',
                        index_label="start_date"
                    )
                    if save_runoff_diagnostics:
                        basin_time_index = self._build_basin_time_index(
                            test_loader=test_loader,
                            basin=basin,
                            past_len=past_len,
                            pred_len=pred_len,
                            sample_count=len(diagnostics_records),
                            warmup_steps=warmup_steps,
                        )
                        basin_diagnostics_df = self._save_basin_runoff_diagnostics(
                            basin=basin,
                            basin_dir=basin_dir,
                            time_index=basin_time_index,
                            dataset=test_loader.dataset,
                            diagnostics_records=diagnostics_records,
                        )
                        if not basin_diagnostics_df.empty:
                            basin_diagnostics[basin] = basin_diagnostics_df

                    nse_value = np.array([
                        calc_nse(basin_obs_tci_all, basin_tci_all)[0],
                        calc_nse(basin_obs_ep_all, basin_ep_all)[0]
                    ])
                    mse_value = np.array(
                        [calc_mse(basin_tci_all, basin_obs_tci_all)[0],
                         calc_mse(basin_ep_all, basin_obs_ep_all)[0]]
                    )
                    print(nse_value, mse_value)
                    element = pd.DataFrame({
                        'basin': [basin],
                        'nse_tci': [nse_value[0]],
                        'mse_tci': [mse_value[0]],
                        'nse_ep': [nse_value[1]],
                        'mse_ep': [mse_value[1]]
                    })
                    test_result = pd.concat([test_result, element])

                    if not predict_result.empty:
                        basin_start_time = predict_result.index.min()
                        basin_end_time = predict_result.index.max()
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        basin_start_time = date_index.min()
                        basin_end_time = date_index.max()
                    start_str = basin_start_time.strftime('%Y-%m-%d')
                    end_str = basin_end_time.strftime('%Y-%m-%d')
                    print("=" * 50)
                    print(f"【流域 {basin} statistical strict 测试时间范围】")
                    print(f"开始时间：{start_str}")
                    print(f"结束时间：{end_str}")
                    print("=" * 50)

                    id = [[], []]
                    for i in range(1, pred_len + 1):
                        id[0].append(basin)
                        id[1].append(f'day{i}')
                    nse_value_everyDay = np.array(calc_nse(basin_obs_tci_all, basin_tci_all)[1])
                    mse_value_everyDay = np.array(calc_mse(basin_obs_tci_all, basin_tci_all)[1])
                    bias_value_everyDay = np.array(calc_bias(basin_obs_tci_all, basin_tci_all)[1])
                    kge_value_everyDay = np.array(calc_kge(basin_obs_tci_all, basin_tci_all)[1])
                    tpe_value_everyDay = np.array(calc_tpe(basin_obs_tci_all, basin_tci_all, 0.02)[1])
                    tci_result_everyDay = pd.concat([
                        tci_result_everyDay,
                        pd.DataFrame({
                            'basin': id[0],
                            'pred_day': id[1],
                            'nse_tci': nse_value_everyDay.flatten(),
                            'mse_tci': mse_value_everyDay.flatten(),
                            'bias_tci': bias_value_everyDay.flatten(),
                            'kge_tci': kge_value_everyDay.flatten(),
                            'tpe_tci': tpe_value_everyDay.flatten()
                        })
                    ])

                if save_runoff_diagnostics:
                    self._write_runoff_diagnostics_summary(basin_diagnostics, self.cfg["test_dir"])
                print(test_result)
                test_result.to_csv(
                    self.cfg["test_dir"] / f"loss_data_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=',',
                    index_label='basin'
                )
                tci_result_everyDay.to_csv(
                    self.cfg["test_dir"] / f"loss_data_everyDay_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=',',
                    index_label='basin'
                )

                results_value = test_result.values
                tci_nse = results_value[:, 1]
                tci_mse = results_value[:, 2]
                ep_nse = results_value[:, 3]
                ep_mse = results_value[:, 4]
                with open(self.cfg["test_dir"] / f"test_statistics_{best_epoch}.txt", 'w+') as f:
                    f.write("tci:\n")
                    f.write(f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n")
                    f.write(f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
                    f.write("ep:\n")
                    f.write(f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n")
                    f.write(f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")

                if 'pred_day' not in tci_result_everyDay.columns:
                    raise ValueError(f"DataFrame中无'pred_day'列！当前列：{tci_result_everyDay.columns.tolist()}")

                numeric_metric_cols = ['nse_tci', 'mse_tci', 'nse_ep', 'mse_ep']
                numeric_metric_cols = [col for col in numeric_metric_cols if col in tci_result_everyDay.columns]
                target_cols = ['pred_day'] + numeric_metric_cols
                target_cols = list(dict.fromkeys(target_cols))
                tci_nse_mean = tci_result_everyDay[target_cols].groupby('pred_day').mean()
                tci_nse_median = tci_result_everyDay[target_cols].groupby('pred_day').median()
                test = pd.concat([tci_nse_mean, tci_nse_median]).reset_index(drop=False)
                s = []
                for i in range(1, pred_len + 1):
                    s.append('mean')
                for i in range(1, pred_len + 1):
                    s.append('median')
                test.insert(0, 'statistics', s)
                test.set_index(['statistics', 'pred_day'], inplace=True)
                test.to_csv(
                    self.cfg["test_dir"] / f"test_statistics_everyDay_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=','
                )

        return

    # 最新的方法，在 test_with_ensemble_assimilation 的基础上增加了统计权重计算，并将其应用于同化结果的融合
    def lixian(
            self,
            cfg,
            n_ensemble: int = 100,
            obs_error_std: float = 0.05,
            warmup_steps: int = 0,
    ):
        """
        当前实验使用的主 EnKF 测试路径。

        每个时间步都保留两条 runoff 预测分支：free-run 和 ensemble forecast，
        再根据它们和当前观测的一致性计算统计权重，对两条预测分支做融合。
        EnKF 更新本身仍然只负责状态传播，不直接生成当前步 runoff。
        """
        print("开始集合数据同化统计权重测试...")
        print(f"集合成员数: {n_ensemble}, 观测误差标准差: {obs_error_std}, 预热期步数: {warmup_steps}")
        save_runoff_diagnostics = False

        self.cfg['test_dir'] = Path(self.run_cfg['test_dir'])
        self.cfg['data_dir'] = Path(self.run_cfg['data_dir'])

        test_data_dict, test_loader_dict = self._get_data(cfg=self.cfg, stage='test', single=True)

        best_epochs = ["(max_nse)*.pkl"]
        for best_epoch in best_epochs:
            if self.cfg['finetune_name'] is None:
                best_path = list(self.run_cfg['train_dir'].glob(f"{best_epoch}"))
                print(f"加载模型: {best_path[0]}")
                self.model.load_state_dict(torch.load(best_path[0], map_location=self.device))

            test_result = pd.DataFrame(columns=['basin', 'nse_tci', 'mse_tci', 'nse_ep', 'mse_ep'])
            tci_result_everyDay = pd.DataFrame(
                columns=['basin', 'pred_day', 'nse_tci', 'mse_tci', 'kge_tci', 'bias_tci', 'tpe_tci'])
            basin_diagnostics = {}

            self.model.eval()

            # ========================测试开始==================#
            with torch.no_grad():
                for basin, test_loader in test_loader_dict.items():
                    print(f"\n处理流域: {basin}")

                    basin_pred_tci = []
                    basin_pred_ep = []
                    basin_obs = []
                    diagnostics_records = []

                    # 读取均值（mean）和标准差（std）用于后续的归一化处理和EnKF参数设置
                    train_x_mean, train_y_mean = test_loader.dataset.get_means()
                    train_x_std, train_y_std = test_loader.dataset.get_stds()

                    # 归一化的观测误差标准差计算，确保与训练数据的尺度相匹配
                    normalized_obs_error_std = obs_error_std / max(float(train_y_std[0].item()), 1e-6)
                    # 观测误差下限（floor）和上限（ceiling）的设置，确保在不同数据尺度下都有合理的误差范围
                    obs_error_floor = max(0.12 * normalized_obs_error_std, 1e-5)
                    obs_error_ceiling = max(1.2 * normalized_obs_error_std, obs_error_floor * 4.0)

                    if n_ensemble < 20:
                        init_spread_factor = 0.25  # 初始扩散因子
                        forecast_inflation = 1.18  # 预报阶段的协方差膨胀因子，较小的ensemble需要更强的膨胀来保持多样性
                        analysis_inflation = 1.08  # 分析阶段的协方差膨胀因子，较小的ensemble同样需要更强的膨胀来补偿样本不足带来的过拟合风险
                    elif n_ensemble < 50:
                        init_spread_factor = 0.18
                        forecast_inflation = 1.10
                        analysis_inflation = 1.05
                    else:
                        init_spread_factor = 0.12
                        forecast_inflation = 1.05
                        analysis_inflation = 1.02

                    # 初始化EnKF的默认状态，如果模型自举失败则使用这些默认值。
                    if self.cfg['model'] == "Tank":
                        model_type = 'Tank'
                        fallback_initial_states = torch.tensor(
                            [[5.0, 10.0, 15.0, 20.0]], device=self.device
                        )
                    elif self.cfg['model'] == "Xaj":
                        model_type = 'XAJ'
                        fallback_initial_states = torch.tensor(
                            [[5.0, 37.5, 45.0, 5.0, 0.1, 0.1, 0.1]], device=self.device
                        )
                    else:
                        raise NotImplementedError(
                            f"test_with_ensemble_assimilation_statistical_weight 目前仅支持 Xaj/Tank，收到: {self.cfg['model']}"
                        )

                    data_iter = iter(test_loader)
                    try:
                        first_batch = next(data_iter)
                    except StopIteration:
                        print(f"  {basin}: 测试集为空，跳过")
                        continue

                    # ==================1.利用模型自举获取初始状态并初始化EnKF================#

                    # 处理第一个批次的数据，进行模型自举以获取初始状态
                    x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _ = first_batch
                    x_seq = x_seq.to(self.device)
                    x_seq_mark = x_seq_mark.to(self.device)
                    y_seq_past = y_seq_past.to(self.device)
                    y_seq_future = y_seq_future.to(self.device)

                    past_len = y_seq_past.shape[1]
                    pred_len = y_seq_future.shape[1]
                    assert pred_len == self.run_cfg["pred_len"]

                    try:
                        first_pred_tci, first_pred_ep, bootstrap_states = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            return_states=True,
                        )
                        initial_states = bootstrap_states.mean(dim=0, keepdim=True).detach()
                    except Exception as e:
                        print(f"  {basin}: 自举状态失败，退回默认初值，原因: {e}")
                        initial_states = fallback_initial_states
                        first_pred_tci, first_pred_ep = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                        )

                    first_pred_tci_future = first_pred_tci[:, -pred_len:, :]
                    first_pred_ep_future = first_pred_ep[:, -pred_len:, :]

                    enkf = EnKF_XAJ(
                        n_ensemble=n_ensemble,
                        state_dim=initial_states.shape[1],
                        model_type=model_type,
                        covariance_inflation=forecast_inflation,
                        min_obs_error_std=obs_error_floor,
                        innovation_clip=4.0,
                        state_increment_limit=4.0,
                    )
                    enkf.initialize_ensemble(initial_states, spread_factor=init_spread_factor)
                    print(
                        f"  {basin}: 统计权重EnKF初始化完成，模型类型={model_type}, "
                        f"state_dim={initial_states.shape[1]}, 初始状态均值={initial_states.squeeze(0).cpu().numpy().round(4)}"
                    )

                    total_time_step = 0

                    # ==============2.设计批处理函数提高效率================#

                    # 批量处理ensemble预测的函数
                    # 从传播后的状态集合出发，对所有集合成员运行当前 forcing 窗口。
                    def run_ensemble_model(x_batch, x_mark_batch, ensemble_states):
                        ensemble_size = ensemble_states.shape[0]
                        x_seq_ensemble = x_batch.repeat(ensemble_size, 1, 1)
                        x_seq_mark_ensemble = x_mark_batch.repeat(ensemble_size, 1, 1)
                        y_hat_tci, y_hat_ep, final_states = self.model(
                            x_seq_ensemble,
                            x_seq_mark_ensemble,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            initial_states=ensemble_states,
                            return_states=True,
                        )
                        return (
                            y_hat_tci[:, -pred_len:, :].unsqueeze(1),
                            y_hat_ep[:, -pred_len:, :].unsqueeze(1),
                            final_states,
                        )

                    total_time_step += 1

                    # 统计画图需要的信息，但不直接参与同化计算，避免对核心循环性能造成影响。
                    if total_time_step > warmup_steps:
                        basin_pred_tci.append(first_pred_tci_future)
                        basin_pred_ep.append(first_pred_ep_future)
                        basin_obs.append(y_seq_future)
                        if save_runoff_diagnostics:
                            diagnostics_records.append({
                                'time_step': total_time_step,
                                'phase': 'bootstrap_free_run',
                                'enkf_updated': 0,
                                'obs_tci_norm': float(y_seq_future[0, 0, 0].item()),
                                'obs_assim_used_tci_norm': float(y_seq_future[0, 0, 0].item()),
                                'free_tci_norm': float(first_pred_tci_future[:, 0, 0].mean().item()),
                                'forecast_tci_norm': float(first_pred_tci_future[:, 0, 0].mean().item()),
                                'final_tci_norm': float(first_pred_tci_future[:, 0, 0].mean().item()),
                                'blend_weight': 0.0,
                                'likelihood_logit': np.nan,
                                'free_residual_z': np.nan,
                                'forecast_residual_z': np.nan,
                                'obs_error_std_norm': np.nan,
                                'obs_spread_norm': np.nan,
                            })

                    # ==================3.核心循环：每个时间步的预测、同化和统计权重计算================#

                    # 核心训练过程
                    for batch_idx, (x_seq, x_seq_mark, y_seq_past, y_seq_future, _, _) in enumerate(data_iter, start=1):
                        x_seq = x_seq.to(self.device)
                        x_seq_mark = x_seq_mark.to(self.device)
                        y_seq_past = y_seq_past.to(self.device)
                        y_seq_future = y_seq_future.to(self.device)
                        current_time_step = total_time_step + 1

                        past_len = y_seq_past.shape[1]
                        pred_len = y_seq_future.shape[1]
                        assert pred_len == self.run_cfg["pred_len"]

                        # 分支 A：当前步的确定性 free-run。
                        free_tci, free_ep, free_states = self.model(
                            x_seq,
                            x_seq_mark,
                            train_x_mean,
                            train_x_std,
                            train_y_mean,
                            train_y_std,
                            return_states=True,
                        )
                        free_tci_future = free_tci[:, -pred_len:, :]
                        free_ep_future = free_ep[:, -pred_len:, :]

                        # 分支 B：用上一步传播而来的状态集合生成当前步 forecast。
                        batch_tci_tensor, batch_ep_tensor, forecasted_states = run_ensemble_model(
                            x_seq,
                            x_seq_mark,
                            enkf.state_ensemble,
                        )
                        batch_tci_mean = batch_tci_tensor.mean(dim=0)
                        batch_ep_mean = batch_ep_tensor.mean(dim=0)

                        enkf.state_ensemble = forecasted_states
                        enkf.inflate_ensemble(inflation_factor=forecast_inflation)

                        # 两条预测分支都生成后，再用当前观测更新后验状态；
                        # 随后为当前步的两条 runoff 分支计算 blend_weight。
                        diagnostic_record = None
                        if save_runoff_diagnostics:
                            diagnostic_record = {
                                'time_step': current_time_step,
                                'phase': 'assimilation',
                                'enkf_updated': 0,
                                'obs_tci_norm': float(y_seq_future[0, 0, 0].item()),
                                'obs_assim_used_tci_norm': float(y_seq_future[0, 0, 0].item()),
                                'free_tci_norm': float(free_tci_future[:, 0, 0].mean().item()),
                                'forecast_tci_norm': float(batch_tci_mean[:, 0, 0].mean().item()),
                                'final_tci_norm': float(batch_tci_mean[:, 0, 0].mean().item()),
                                'blend_weight': 0.0,
                                'likelihood_logit': np.nan,
                                'free_residual_z': np.nan,
                                'forecast_residual_z': np.nan,
                                'obs_error_std_norm': np.nan,
                                'obs_spread_norm': np.nan,
                            }
                        try:
                            # 获取真实观测值（obs_val）和集合模拟观测值（ensemble_sim_obs）
                            obs_val = y_seq_future[0, 0, 0].float().to(self.device)
                            ensemble_sim_obs = batch_tci_tensor[:, 0, 0, 0].reshape(-1).to(self.device)

                            # 计算集合模拟观测的均值和标准差，并进行必要的调整以确保数值稳定性
                            forecast_mean = ensemble_sim_obs.mean()
                            obs_spread = float(ensemble_sim_obs.std(unbiased=False).item())
                            # 防止集合塌陷，添加随机噪声以保持观测空间的多样性
                            if obs_spread < 1e-6:
                                ensemble_sim_obs = ensemble_sim_obs + torch.randn_like(ensemble_sim_obs) * max(
                                    normalized_obs_error_std * 0.1, 1e-4
                                )
                                obs_spread = float(ensemble_sim_obs.std(unbiased=False).item())
                                forecast_mean = ensemble_sim_obs.mean()

                            # 计算自适应的观测误差标准差，结合了预设的误差水平和集合模拟观测的分布特征，以更合理地反映当前时间步的观测不确定性。
                            adaptive_obs_error_std = max(
                                0.45 * normalized_obs_error_std,
                                obs_error_floor,
                                0.08 * obs_spread,
                            )
                            adaptive_obs_error_std = min(adaptive_obs_error_std, obs_error_ceiling)

                            enkf.update(
                                obs_val,  # 真实z观测值
                                ensemble_sim_obs,  # 集合模拟的z观测值
                                adaptive_obs_error_std,  # 自适应的观测误差标准差
                                obs_error_floor=obs_error_floor,  # 观测误差下限
                                covariance_inflation=forecast_inflation,  # 预报阶段的协方差膨胀因子
                                innovation_clip=4.0,  # 创新项裁剪阈值
                                state_increment_limit=2.5,  # 状态增量限制阈值
                            )
                            enkf.inflate_ensemble(inflation_factor=analysis_inflation)

                            # 后验状态只留给下一步传播；
                            # 当前步 runoff 仍然来自下面两条预测分支的融合。
                            analysis_state_ensemble = enkf.state_ensemble.clone()
                            analysis_state_mean = analysis_state_ensemble.mean(dim=0, keepdim=True)

                            # 使用真实观测而不是扰动观测均值，和当前主测试逻辑保持一致。
                            obs_used = obs_val

                            # 直接比较 free-run 和 forecast，对当前步输出计算融合权重。
                            blend_weight, likelihood_logit, free_residual, forecast_residual = self._compute_statistical_blend_weight(
                                free_mean=free_tci_future[:, 0, 0].mean(),
                                forecast_mean=forecast_mean,
                                obs_val=obs_used,
                                obs_spread=obs_spread,
                                obs_error_std=adaptive_obs_error_std,
                            )

                            # 观测空间里只融合 free-run 和 forecast 两条预测分支。
                            batch_tci_mean = (
                                    (1.0 - blend_weight) * free_tci_future
                                    + blend_weight * batch_tci_mean
                            )
                            batch_ep_mean = (
                                    (1.0 - blend_weight) * free_ep_future
                                    + blend_weight * batch_ep_mean
                            )

                            if save_runoff_diagnostics:
                                diagnostic_record.update({
                                    'enkf_updated': 1,
                                    'obs_assim_used_tci_norm': float(obs_used.item()),
                                    'forecast_tci_norm': float(forecast_mean.item()),
                                    'final_tci_norm': float(batch_tci_mean[:, 0, 0].mean().item()),
                                    'blend_weight': float(blend_weight),
                                    'likelihood_logit': float(likelihood_logit),
                                    'free_residual_z': float(free_residual),
                                    'forecast_residual_z': float(forecast_residual),
                                    'obs_error_std_norm': float(adaptive_obs_error_std),
                                    'obs_spread_norm': float(obs_spread),
                                })

                            # 下一步传播直接使用分析后的状态集合，避免再用统计权重把
                            # analysis state 拉回 forecast state，导致同化修正失效。
                            enkf.state_ensemble = analysis_state_ensemble.clone()
                            enkf._apply_constraints(add_jitter=True)

                            if current_time_step % 100 == 0:
                                print(
                                    f"  [{basin}] stat_step={current_time_step:04d}, "
                                    f"obs={obs_val.item():.4f}, "
                                    f"free={free_tci_future[:, 0, 0].mean().item():.4f}, "
                                    f"forecast={forecast_mean.item():.4f}, "
                                    f"final_tci={batch_tci_mean[:, 0, 0].mean().item():.4f}, "
                                    f"logit={likelihood_logit:.2f}, "
                                    f"z_free={free_residual:.2f}, "
                                    f"z_forecast={forecast_residual:.2f}, "
                                    f"blend_weight={blend_weight:.2f}"
                                )
                        except Exception as e:
                            print(f"Warning: Statistical EnKF Update Step failed at step {current_time_step}: {e}")
                            if save_runoff_diagnostics:
                                diagnostic_record.update({
                                    'phase': 'fallback_forecast_only',
                                    'final_tci_norm': float(batch_tci_mean[:, 0, 0].mean().item()),
                                })

                        total_time_step = current_time_step
                        if total_time_step > warmup_steps:
                            basin_pred_tci.append(batch_tci_mean)
                            basin_pred_ep.append(batch_ep_mean)
                            basin_obs.append(y_seq_future)
                            if save_runoff_diagnostics:
                                diagnostics_records.append(diagnostic_record)

                    # ==========================end=======================#
                    # 后面就是正常的统计计算出来的结果以及计算nse和mse
                    print(f"测试天数为:", total_time_step)
                    basin_tci_all = torch.cat(basin_pred_tci)
                    basin_ep_all = torch.cat(basin_pred_ep)
                    basin_pred_all = torch.cat((basin_tci_all, basin_ep_all), dim=2).cpu().numpy()

                    basin_tci_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 0:1]
                    basin_ep_all = test_loader.dataset.local_rescale(basin_pred_all, variable='output')[:, :, 1:2]

                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in cfg['forcing_type']:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()
                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]
                    else:
                        basin_obs_all = torch.cat(basin_obs).cpu().numpy()
                        basin_obs_tci_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 0:1]
                        basin_obs_ep_all = test_loader.dataset.local_rescale(
                            basin_obs_all, variable='output')[:, :, 1:2]

                    if self.cfg['forcing_type'] in ['united', 'separated'] or 'yr' in self.cfg['forcing_type']:
                        data_length = len(basin_obs_tci_all.reshape(-1, pred_len).tolist())
                        start_date = (
                                pd.to_datetime(test_loader.dataset.start_dates[2])
                                + pd.Timedelta(days=past_len + warmup_steps)
                        )
                        pd_range = pd.date_range(
                            start=start_date,
                            periods=data_length,
                            freq='D'
                        )

                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=pd_range)
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        date_index = date_index[past_len:len(date_index) - pred_len + 1]
                        predict_result = pd.DataFrame(
                            data={'obs_tci': basin_obs_tci_all.reshape(-1, pred_len).tolist(),
                                  'pet': basin_obs_ep_all.reshape(-1, pred_len).tolist(),
                                  'pred_tci': basin_tci_all.reshape(-1, pred_len).tolist(),
                                  'pred_ep': basin_ep_all.reshape(-1, pred_len).tolist()},
                            index=date_index)

                    basin_dir = self.cfg["test_dir"] / 'basins' / basin
                    if not os.path.isdir(basin_dir):
                        basin_dir.mkdir(parents=True)
                    predict_result.to_csv(
                        basin_dir / f"{basin}_data.txt",
                        encoding="utf-8",
                        sep=',',
                        index_label="start_date"
                    )
                    if save_runoff_diagnostics:
                        basin_time_index = self._build_basin_time_index(
                            test_loader=test_loader,
                            basin=basin,
                            past_len=past_len,
                            pred_len=pred_len,
                            sample_count=len(diagnostics_records),
                            warmup_steps=warmup_steps,
                        )
                        basin_diagnostics_df = self._save_basin_runoff_diagnostics(
                            basin=basin,
                            basin_dir=basin_dir,
                            time_index=basin_time_index,
                            dataset=test_loader.dataset,
                            diagnostics_records=diagnostics_records,
                        )
                        if not basin_diagnostics_df.empty:
                            basin_diagnostics[basin] = basin_diagnostics_df

                    nse_value = np.array([
                        calc_nse(basin_obs_tci_all, basin_tci_all)[0],
                        calc_nse(basin_obs_ep_all, basin_ep_all)[0]
                    ])
                    mse_value = np.array(
                        [calc_mse(basin_tci_all, basin_obs_tci_all)[0],
                         calc_mse(basin_ep_all, basin_obs_ep_all)[0]]
                    )
                    print(nse_value, mse_value)
                    element = pd.DataFrame({
                        'basin': [basin],
                        'nse_tci': [nse_value[0]],
                        'mse_tci': [mse_value[0]],
                        'nse_ep': [nse_value[1]],
                        'mse_ep': [mse_value[1]]
                    })
                    test_result = pd.concat([test_result, element])

                    if not predict_result.empty:
                        basin_start_time = predict_result.index.min()
                        basin_end_time = predict_result.index.max()
                    else:
                        date_index = test_loader.dataset.date_index_dict[basin]
                        basin_start_time = date_index.min()
                        basin_end_time = date_index.max()
                    start_str = basin_start_time.strftime('%Y-%m-%d')
                    end_str = basin_end_time.strftime('%Y-%m-%d')
                    print("=" * 50)
                    print(f"【流域 {basin} statistical strict 测试时间范围】")
                    print(f"开始时间：{start_str}")
                    print(f"结束时间：{end_str}")
                    print("=" * 50)

                    id = [[], []]
                    for i in range(1, pred_len + 1):
                        id[0].append(basin)
                        id[1].append(f'day{i}')
                    nse_value_everyDay = np.array(calc_nse(basin_obs_tci_all, basin_tci_all)[1])
                    mse_value_everyDay = np.array(calc_mse(basin_obs_tci_all, basin_tci_all)[1])
                    bias_value_everyDay = np.array(calc_bias(basin_obs_tci_all, basin_tci_all)[1])
                    kge_value_everyDay = np.array(calc_kge(basin_obs_tci_all, basin_tci_all)[1])
                    tpe_value_everyDay = np.array(calc_tpe(basin_obs_tci_all, basin_tci_all, 0.02)[1])
                    tci_result_everyDay = pd.concat([
                        tci_result_everyDay,
                        pd.DataFrame({
                            'basin': id[0],
                            'pred_day': id[1],
                            'nse_tci': nse_value_everyDay.flatten(),
                            'mse_tci': mse_value_everyDay.flatten(),
                            'bias_tci': bias_value_everyDay.flatten(),
                            'kge_tci': kge_value_everyDay.flatten(),
                            'tpe_tci': tpe_value_everyDay.flatten()
                        })
                    ])

                if save_runoff_diagnostics:
                    self._write_runoff_diagnostics_summary(basin_diagnostics, self.cfg["test_dir"])
                print(test_result)
                test_result.to_csv(
                    self.cfg["test_dir"] / f"loss_data_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=',',
                    index_label='basin'
                )
                tci_result_everyDay.to_csv(
                    self.cfg["test_dir"] / f"loss_data_everyDay_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=',',
                    index_label='basin'
                )

                results_value = test_result.values
                tci_nse = results_value[:, 1]
                tci_mse = results_value[:, 2]
                ep_nse = results_value[:, 3]
                ep_mse = results_value[:, 4]
                with open(self.cfg["test_dir"] / f"test_statistics_{best_epoch}.txt", 'w+') as f:
                    f.write("tci:\n")
                    f.write(f"nse_median:{np.median(tci_nse)},nse_mean:{np.mean(tci_nse)}\n")
                    f.write(f"mse_median:{np.median(tci_mse)},mse_mean:{np.mean(tci_mse)}\n")
                    f.write("ep:\n")
                    f.write(f"nse_median:{np.median(ep_nse)},nse_mean:{np.mean(ep_nse)}\n")
                    f.write(f"mse_median:{np.median(ep_mse)},mse_mean:{np.mean(ep_mse)}\n")

                if 'pred_day' not in tci_result_everyDay.columns:
                    raise ValueError(f"DataFrame中无'pred_day'列！当前列：{tci_result_everyDay.columns.tolist()}")

                numeric_metric_cols = ['nse_tci', 'mse_tci', 'nse_ep', 'mse_ep']
                numeric_metric_cols = [col for col in numeric_metric_cols if col in tci_result_everyDay.columns]
                target_cols = ['pred_day'] + numeric_metric_cols
                target_cols = list(dict.fromkeys(target_cols))
                tci_nse_mean = tci_result_everyDay[target_cols].groupby('pred_day').mean()
                tci_nse_median = tci_result_everyDay[target_cols].groupby('pred_day').median()
                test = pd.concat([tci_nse_mean, tci_nse_median]).reset_index(drop=False)
                s = []
                for i in range(1, pred_len + 1):
                    s.append('mean')
                for i in range(1, pred_len + 1):
                    s.append('median')
                test.insert(0, 'statistics', s)
                test.set_index(['statistics', 'pred_day'], inplace=True)
                test.to_csv(
                    self.cfg["test_dir"] / f"test_statistics_everyDay_{best_epoch}.txt",
                    encoding="utf-8",
                    sep=','
                )

        return
