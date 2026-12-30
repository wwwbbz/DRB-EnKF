import pandas as pd
import yaml
from pathlib import Path



# 旧版函数
# Legacy function for backward compatibility
def init_dss_cfg(find_root):
    """Legacy function that reads basin list from text file."""
    dss_cfg = dict()

    # 假设文件名为 'basins.txt'
    basin_list = []
    date_range = {
        "maurer": {
            "start_date" : pd.to_datetime("1980-01-01", format="%Y-%m-%d"),
            "end_date"   : pd.to_datetime("2008-12-31", format="%Y-%m-%d")
        },
        "daymet-dry": {
            "start_date": pd.to_datetime("1980-10-01", format="%Y-%m-%d"),
            "end_date": pd.to_datetime("2014-09-30", format="%Y-%m-%d")
        }
    }
    # 读取文件
    with open(find_root, 'r', encoding='utf-8') as file:
        basin_list = [int(line.strip()) for line in file.readlines()]
    # print("ForcingRunoffDaConUtil:  实际测试用的流域id:", basin_list)

    dss_cfg["basins"] = basin_list
    dss_cfg["start_date"] = date_range["daymet-dry"]["start_date"]
    dss_cfg["end_date"] = date_range["daymet-dry"]["end_date"]

    return dss_cfg
