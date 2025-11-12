import numpy as np
import pandas as pd
# 1) Дані:синтетичний ряд
def make_synthetic_sales(n_days=365, trend=0.1, season_amp=10, noise=3,
                         promo_rate=0.2, holiday_rate=0.1, seed=40):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)

    # базовий тренд + тижнева сезонність + шум
    base = 50 + trend * t
    season = season_amp * np.sin(2*np.pi * t / 7)  # тиждень
    noise_vec = rng.normal(0, noise, size=n_days)

    sales = base + season + noise_vec
    sales = np.clip(sales, 0, None)

    promo = (rng.random(n_days) < promo_rate).astype(int)
    holiday = (rng.random(n_days) < holiday_rate).astype(int)

    # підсилюємо вплив промо/свят
    sales = sales * (1 + 0.2*promo + 0.1*holiday)

    df = pd.DataFrame({
        "date": dates,
        "sales": sales,
        "promo": promo,
        "holiday": holiday
    })
    return df
df = make_synthetic_sales(n_days=400)
df.head()
