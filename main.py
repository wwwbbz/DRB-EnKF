import argparse
from pathlib import Path
import pandas as pd
import os
from utils.tools import SeedMethods
from exp.exp_main import Exp_Main
from utils.utils import str_to_bool
# NOTE: 默认的seed
fix_seed = 1234

# fixed settings for all experiments
GLOBAL_SETTINGS = {
    # 注释掉的已经实现可输入参数
    # 'batch_size': 512,
    # 'dropout': 0.1,
    # 'epochs': 50,
    # 'n_heads': 4,
    # 'd_model': 64,
    'd_ff': 256,
    'hidden_size': 256,
    # 'learning_rate': 1e-3,
    # 'src_size': 5,  # 原5，united时候是7
    'tgt_size': 2,
    # 'static_size': 27,  # NOTE:[us:27,gb:22]
    # 'past_len': 1,
    # 'pred_len': 1,
}

# 使用kraxxx风格时候需要在这里设置时间
# 其他时候在下面加上'forcing_type':{}即可
DATE_CHOICE = {

    # NOTE: daymet date
    'daymet': {  # NOTE:上一行是原来的，下一行是hbv论文对比用的
        'train_start': pd.to_datetime("1980-10-01", format="%Y-%m-%d"),
        # 'train_start': pd.to_datetime("1994-10-01", format="%Y-%m-%d"), # TEST:daymet_1-15
        'train_end': pd.to_datetime("1995-09-30", format="%Y-%m-%d"),

        'val_start': pd.to_datetime("1995-10-01", format="%Y-%m-%d"),
        #'val_start': pd.to_datetime("2010-10-01", format="%Y-%m-%d"),  # NOTE：对比用
        'val_end': pd.to_datetime("2000-09-30", format="%Y-%m-%d"),
        # 'test_start': pd.to_datetime("1995-10-01", format="%Y-%m-%d"),
        # #'val_start': pd.to_datetime("2010-10-01", format="%Y-%m-%d"),  # NOTE：对比用
        # 'test_end': pd.to_datetime("2000-09-30", format="%Y-%m-%d"),
        #'val_end': pd.to_datetime("2014-09-30", format="%Y-%m-%d"),  # NOTE：对比用
        #'test_start': pd.to_datetime("2000-10-01", format="%Y-%m-%d"),
        'test_start': pd.to_datetime("2000-10-01", format="%Y-%m-%d"),
        #'test_start': pd.to_datetime("1995-10-01", format="%Y-%m-%d"),  # NOTE：对比用
        'test_end': pd.to_datetime("2014-09-30", format="%Y-%m-%d"),
        #'test_end': pd.to_datetime("2010-09-30", format="%Y-%m-%d"),  # NOTE：对比用

        # pub时间段划分
        # 'train_start': pd.to_datetime("1980-10-01", format="%Y-%m-%d"),
        # 'train_end': pd.to_datetime("2010-09-30", format="%Y-%m-%d"),
        # 'val_start': pd.to_datetime("2010-10-01", format="%Y-%m-%d"),
        # 'val_end': pd.to_datetime("2014-09-30", format="%Y-%m-%d"),
        # 'test_start': pd.to_datetime("2010-10-01", format="%Y-%m-%d"),
        # 'test_end': pd.to_datetime("2014-09-30", format="%Y-%m-%d"),
    },
    # NOTE: maurer_extended date
    'maurer_extended': {
        'train_start': pd.to_datetime("2001-10-01", format="%Y-%m-%d"),
        'train_end': pd.to_datetime("2008-09-30", format="%Y-%m-%d"),
        'val_start': pd.to_datetime("1999-10-01", format="%Y-%m-%d"),
        'val_end': pd.to_datetime("2001-09-30", format="%Y-%m-%d"),
        'test_start': pd.to_datetime("1989-10-01", format="%Y-%m-%d"),
        'test_end': pd.to_datetime("1999-09-30", format="%Y-%m-%d")
    },
    # NOTE: gb time
    'gb': {
        # NOTE:原来的
        # 'train_start': pd.to_datetime("1988-01-01", format="%Y-%m-%d"),
        # 'train_end': pd.to_datetime("1997-12-31", format="%Y-%m-%d"),
        # 'val_start': pd.to_datetime("1975-01-01", format="%Y-%m-%d"),  # error
        # # 'val_start': pd.to_datetime("1975-10-01", format="%Y-%m-%d"),
        # 'val_end': pd.to_datetime("1980-12-31", format="%Y-%m-%d"),  # error
        # # 'val_end': pd.to_datetime("1980-09-30", format="%Y-%m-%d"),
        # 'test_start': pd.to_datetime("1998-01-01", format="%Y-%m-%d"),
        # 'test_end': pd.to_datetime("2008-12-31", format="%Y-%m-%d"),

        # TEST:现在为了对比，用一样的时间
        'train_start': pd.to_datetime("1980-10-01", format="%Y-%m-%d"),
        'train_end': pd.to_datetime("1995-09-30", format="%Y-%m-%d"),
        'val_start': pd.to_datetime("2010-10-01", format="%Y-%m-%d"),
        'val_end': pd.to_datetime("2014-09-30", format="%Y-%m-%d"),
        'test_start': pd.to_datetime("1995-10-01", format="%Y-%m-%d"),
        'test_end': pd.to_datetime("2010-09-30", format="%Y-%m-%d"),
    },
    'united': {},
    'yr_u': {},
    'yr_s': {},
}


def get_args(
    model_default=None,
    sub_model_default=None,
    force_no_runoff=False,
    baseline=False,
):
    """Parse input arguments

    Returns
    -------
    dict
        Dictionary containing the run config.
    """
    parser = argparse.ArgumentParser()
    # NOTE:basic config
    parser.add_argument('--stage', type=str, required=True, choices=["train", "evaluate", "test", "finetune",
                                                                     "finetune_test", "train_single"])
    parser.add_argument('--model_id', type=str,
                        default='sequence_baseline' if baseline else None,
                        required=not baseline,
                        help='model id')
    parser.add_argument('--model', type=str, default=model_default,
                        required=model_default is None,
                        help='model name, options: [Tank, SAC,Trm,LSTM]')
    parser.add_argument('--sub_model', type=str, default=sub_model_default,
                        required=sub_model_default is None,
                        help='sub model of SAC model:[Ep]')
    parser.add_argument('--seed', type=int, required=False, default=fix_seed, help="Random seed")
    parser.add_argument('--run_dir', type=str,
                        help="For evaluation and test stage. Path to run directory.之前train保存的位置")
    parser.add_argument('--finetune_dir', type=str, default="",
                        help="finetune saving dir")
    parser.add_argument('--sh_file', type=str, default=str(Path(__file__).resolve()),
                        help="run .sh file")
    parser.add_argument('--local_run_dir', type=str, default='', help="run dir(local),default=''")
    parser.add_argument('--global_run_dir', type=str, default='', help="run dir(global),default=''")

    # NOTE:
    parser.add_argument('--learning_rate', type=float, default=1e-3, help="learning_rate")
    parser.add_argument('--dropout', type=float, default=0.1, help="dropout")
    parser.add_argument('--epochs', type=int, default=50, help="epochs")
    parser.add_argument('--past_len', type=int, default=15, help="past_len")
    parser.add_argument('--pred_len', type=int, default=1, help="pred_len")
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=4, help="n_heads")
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--src_size', type=int, default=5, help="also called dynamic_size")
    parser.add_argument('--static_size', type=int, default=27, help="static_size,[us:27,gb:22]")
    parser.add_argument('--use_static', type=str_to_bool, nargs='?', const=False, required=False,
                        help='whether to use static info')
    parser.add_argument('--encoder_num', type=int, default=2, help="")
    # parser.add_argument('--d_ff', type=int, default=256, help="")
    # parser.add_argument('--hidden_size', type=int, default=256, help="feedforward hidden size")
    # parser.add_argument('--tgt_size', type=int, default=2, help="")

    # NOTE:data loader
    parser.add_argument('--camels_root', type=str, default='inputs/CAMELS', help='CAMELS root dir')
    parser.add_argument('--forcing_type', type=str, default='daymet', help='Types of Meteorological Forcing Properties')
    parser.add_argument('--basins_list_path', type=str, default='data/basins_list/1.txt',
                        help='basins_list path')
    parser.add_argument('--freq', type=str, default='d',
                        help='freq for time features encoding, options:'
                             '[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly],'
                             ' you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--drop_last', type=str_to_bool, nargs='?', const=True,
                        required=False, default=False,
                        help='whether to drop the part that is less than a batch size')
    parser.add_argument('--use_runoff', type=str_to_bool, nargs='?', const=False,
                        required=not force_no_runoff, default=False if force_no_runoff else None,
                        help='whether to enable runoff in x')

    parser.add_argument('--dss_config_path', type=str, default='data/basins_list/1.txt',
                        help='path for camels dataset YAML configs')
    parser.add_argument('--dss_config_ds', nargs='+', default='"CAMELS-AUS" "CAMELS-BR" "CAMELS-GB"',
                        help='An array includes the specific region of the Camels dataset used, in the form of'
                             '["CAMELS-US"]. They must be provided under the path directory.')

    # NOTE:optimization
    parser.add_argument('--num_workers', type=int, default=12, help='data loader num workers')
    parser.add_argument('--loss', type=str, default='nse', help='loss function')
    parser.add_argument('--loss_all', type=str_to_bool, nargs='?', const=True,
                        required=False, default=False,
                        help='whether to enable calculate loss for all days')
    parser.add_argument('--use_var', type=str_to_bool, nargs='?', const=True,
                        required=False, default=False,
                        help='是否仅用parameter来学习参数')
    parser.add_argument('--warm_up', type=str_to_bool, nargs='?', const=True,
                        required=False, default=True,
                        help='whether to enable warm_up')
    parser.add_argument('--data_path', type=str, default='', help='use another datapath')

    # NOTE:GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true',
                        help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # NOTE:finetune and test
    parser.add_argument('--finetune_name', type=str, default=None, help='')
    parser.add_argument('--finetune_mode', type=str, default=None, help='')
    parser.add_argument('--test_name', type=str, default=None, help='')
    parser.add_argument('--test_mode', type=str, default=None, help='')
    parser.add_argument('--train_mode', type=str, default=None, help='')
    parser.add_argument('--enkf_eval_split', type=str, choices=['val', 'test'], default='test')
    parser.add_argument('--enkf_n_ensemble', type=int, default=100)
    parser.add_argument('--enkf_obs_error_std', type=float, default=0.02)
    parser.add_argument('--enkf_bias_rho', type=float, default=0.97)
    parser.add_argument('--enkf_bias_process_std', type=float, default=0.01)
    parser.add_argument('--enkf_bias_init_std', type=float, default=0.05)
    parser.add_argument('--enkf_bias_max_abs', type=float, default=3.0)
    parser.add_argument('--enkf_innovation_clip', type=float, default=4.0)

    cfg = vars(parser.parse_args())

    # Validation checks
    if (cfg["stage"] == "train") and (cfg["seed"] is None):
        # generate random seed for this run
        # cfg["seed"] = int(np.random.uniform(low=0, high=1e6))
        raise ValueError("need seed")

    if (cfg["stage"] in ["evaluate", "test"]) and (cfg["run_dir"] is None):
        raise ValueError("In evaluation stage a run directory (--run_dir) has to be specified")

    # combine global settings with user config
    cfg.update(GLOBAL_SETTINGS)

    # 这里相当于是已经固定时间了是吧
    cfg.update(DATE_CHOICE['daymet'])
    # if cfg['forcing_type'] in ['united', 'separated', 'yr_u', 'yr_s']:  # ADD
    #     pass
    # else:
    #     cfg.update(DATE_CHOICE[cfg['daymet']])

    # if cfg["stage"] == "train":
    #     # print config to terminal
    #     for key, val in cfg.items():
    #         print(f"{key}: {val}")

    # convert path to PosixPath object
    cfg["camels_root"] = Path(cfg["camels_root"])
    if cfg["run_dir"] is not None:
        cfg["run_dir"] = Path(cfg["run_dir"])
    return cfg





if __name__ == '__main__':
    # initializing
    print("pid:", os.getpid())

    cfg = get_args()
    print("cfg:\n", cfg)

    SeedMethods.seed_torch(seed=cfg['seed'])

    # initializing
    exp = Exp_Main(cfg)
    if cfg['stage'] == 'train':
        if cfg['train_mode'] == 'single':
            exp.train_single(cfg)

        # united 一般走下面的这个训练
        else:
            exp.train(cfg)
    elif cfg['stage'] == 'finetune':
        if cfg['model'] in ['LSTM', 'GRU', 'Transformer', 'MLP', 'CNN'] and cfg['finetune_mode'] == 'single':
            exp.finetune(cfg)
        else:
            raise ValueError(
                "Per-basin finetuning is supported for LSTM, GRU, Transformer, MLP and CNN "
                "with --finetune_mode single"
            )
    elif cfg['stage'] == 'test':
        if cfg['test_mode'] == 'single_enkf':
            if cfg['model'] == 'LSTM':
                exp.method_lstm_bias_enkf(cfg)
            elif cfg['model'] == 'GRU':
                exp.method_gru_bias_enkf(cfg)
            elif cfg['model'] == 'Transformer':
                exp.method_transformer_bias_enkf(cfg)
            elif cfg['model'] == 'MLP':
                exp.method_mlp_bias_enkf(cfg)
            elif cfg['model'] == 'CNN':
                exp.method_cnn_bias_enkf(cfg)
            else:
                raise ValueError(
                    "test_mode='single_enkf' is currently supported only for LSTM, GRU, Transformer, MLP and CNN"
                )
        elif cfg['test_mode'] == 'single':
            if cfg['model'] in ['LSTM', 'Transformer', 'GRU', 'TCN', 'MLP', 'CNN']:
                exp.test(cfg)
            else:
                # XAJ/Tank/SAC legacy test path with EnKF.
                #exp.test(cfg)
                exp.method(cfg)
        elif cfg['test_mode'] == 'calibrated_xaj_enkf':
            exp.test_with_calibrated_xaj_enkf_fusion(cfg)
        else:
            raise NotImplementedError("TestMode设置错误")
    # elif cfg['stage'] == 'finetune':
    #     if cfg['finetune_mode'] == 'all':
    #         exp.train(cfg)
    #     else:
    #         exp.finetune_single(cfg)
            # exp.finetune(cfg)
