"""Past-only proton Alfvénicity/energy diagnostics, not hard driver rules.

Magnetic fluctuations use Alfvén-speed units with the SAME window's mean proton
density. Joint support is required, avoiding covariance from unequal missingness.
"""
import numpy as np
import pandas as pd

try:
    from .physics_eda import MP, MU0
except ImportError:
    from physics_eda import MP, MU0


def alfvenic_features(raw, endpoints):
    columns = ['Bx','By','Bz','Vx','Vy','Vz','Np','B']
    f = raw[['time', *columns]].copy()
    f['time'] = pd.to_datetime(f.time, utc=True).dt.tz_convert(None)
    f = f.sort_values('time').set_index('time')[columns].astype(float)
    if not f.index.is_unique: raise ValueError('Duplicate Alfvénicity timestamps')
    joint = np.isfinite(f).all(axis=1)&f.Np.gt(0)&f.B.gt(0)
    f = f.where(joint, np.nan)
    target = pd.DatetimeIndex(pd.to_datetime(endpoints, utc=True)).tz_convert(None)
    result = {}
    for highpass in [0, 15]:
        vector = f.drop(columns='Np')
        if highpass:
            running = vector.rolling('15min', min_periods=8, closed='right').mean()
            vector = vector-running
        for span in [30, 90, 180]:
            window = f'{span}min'
            count = vector.Bx.rolling(window, closed='right', min_periods=1).count().reindex(target).to_numpy()
            valid = count >= span*.5
            means, variances = {}, {}
            for name in vector:
                a = vector[name]
                means[name] = a.rolling(window, closed='right', min_periods=1).mean().reindex(target).to_numpy()
                square = (a*a).rolling(window, closed='right', min_periods=1).mean().reindex(target).to_numpy()
                variances[name] = np.maximum(0., square-means[name]**2)
            mean_density = f.Np.rolling(window, closed='right', min_periods=1).mean().reindex(target).to_numpy()
            factor = 1e-12/np.sqrt(MU0*MP*mean_density*1e6)  # nT -> km/s
            ev = sum(variances[name] for name in ['Vx','Vy','Vz'])
            magnetic_variance = sum(variances[name] for name in ['Bx','By','Bz'])
            eb = magnetic_variance*factor**2
            cross = np.zeros(len(target))
            for b, v in [('Bx','Vx'),('By','Vy'),('Bz','Vz')]:
                product = (vector[b]*vector[v]).rolling(window, closed='right', min_periods=1).mean().reindex(target).to_numpy()
                cross += (product-means[b]*means[v])*factor
            energy = ev+eb
            available = valid&np.isfinite(energy)&(energy > 1e-8)
            with np.errstate(divide='ignore', invalid='ignore'):
                sigma_c = np.clip(2*cross/energy, -1, 1)
                values = dict(sigma_c=sigma_c, abs_sigma_c=abs(sigma_c),
                    sigma_r=np.clip((ev-eb)/energy, -1, 1),
                    log_alfven_ratio=np.log1p(ev/np.maximum(eb, 1e-12)),
                    magnetic_compressibility=variances['B']/np.maximum(magnetic_variance,1e-12),
                    log_fluctuation_energy=np.log1p(energy))
            prefix = f'alfven_hp{highpass}_{span}'
            for name, a in values.items():
                result[prefix+':'+name] = np.where(available, a, np.nan).astype(np.float32)
            result[prefix+':joint_coverage'] = (count/span).astype(np.float32)
    out = pd.DataFrame(result, index=target)
    out.index.name = 'time'
    return out
