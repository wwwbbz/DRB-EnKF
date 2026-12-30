import numpy as np


def fit_residual_ar1(residuals, rho_bounds=(0.0, 0.999)):
    """Fit an AR(1) residual process by least squares without destroying time steps."""
    values = np.asarray(residuals, dtype=np.float64).reshape(-1)
    
    # 1. 安全处理 NaN：用 0 填补，绝不能删除，否则时间错位
    # （或者如果在原始输入里有 NaN，你可以在上游先 fillna(0)）
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    
    if values.size < 3:
        raise ValueError("At least three residuals are required")
    
    # 2. 千万不要减均值（保持原始残差量级）
    # values = values - values.mean()  <-- 这行必须删掉！

    previous = values[:-1]
    current = values[1:]
    denominator = float(np.dot(previous, previous))
    
    # 3. 算 rho
    if denominator <= 1e-8: # 放宽一点极小值阈值
        rho = 0.0
    else:
        rho = float(np.dot(previous, current) / denominator)
    
    rho = float(np.clip(rho, *rho_bounds))
    
    # 4. 算创新项的标准差 (分母用无偏估计 N-1)
    innovations = current - rho * previous
    process_std = float(np.sqrt(np.sum(np.square(innovations)) / (len(innovations) - 1)))
    
    return rho, process_std