from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd

import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

def engineer_features(df, site_id):

    site_df = df[df['site_id'] == site_id].copy()
    site_df = site_df.sort_values(
        ['cement_type', 'date']
    ).copy()

    for lag in [1, 3, 7]:
        site_df[f'lag_{lag}'] = (
            site_df.groupby(
                ['site_id', 'cement_type']
            )['consumed_tonnes'].shift(lag)
        )

    previous = (
        site_df.groupby(
            ['site_id', 'cement_type']
        )['consumed_tonnes'].shift(1)
    )

    site_df['rolling_mean_3'] = (
        previous.groupby(
            [site_df['site_id'], site_df['cement_type']]
        ).transform(lambda x: x.rolling(3).mean())
    )

    site_df['rolling_std_7'] = (
        previous.groupby(
            [site_df['site_id'], site_df['cement_type']]
        ).transform(lambda x: x.rolling(7).std())
    )
    previous.groupby(
        [site_df['site_id'], site_df['cement_type']]
    ).transform(lambda x: x.rolling(7).std())

    site_df['rain_x_pour'] = site_df['rain_mm'] * site_df['planned_pour_tonnes']
    site_df['temp_x_pour'] = site_df['avg_temp_c'] * site_df['planned_pour_tonnes']

    site_df['inventory_gap'] = site_df['opening_inventory_tonnes'] - site_df['deliveries_tonnes'] - site_df['planned_pour_tonnes']

    site_df['inventory_ratio'] = np.where(
    site_df['silo_capacity'] > 0, 
    site_df['opening_inventory_tonnes'] / site_df['silo_capacity'],
    np.nan
    )

    site_df.dropna(inplace=True)
    return site_df

def train_lgbm(site_df):
    features = ['planned_pour_tonnes', 'rain_mm', 'avg_temp_c',
       'lag_1', 'lag_3', 'lag_7', 'rolling_mean_3', 'rolling_std_7', 'rain_x_pour', 'temp_x_pour',
       'inventory_gap', 'inventory_ratio']

    x = site_df[features].copy()
    y = site_df['consumed_tonnes']

    split_index = int(len(site_df) * 0.8)

    x_train = x.iloc[:split_index].copy()
    x_test = x.iloc[split_index:].copy()

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

# Encode categorical columns
    for col in x_train.select_dtypes(
        include=['object', 'category', 'string']
    ).columns:

        x_train[col] = x_train[col].astype('category')

        x_test[col] = pd.Categorical(
            x_test[col],
            categories=x_train[col].cat.categories
        )

    lgbm = LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=10,
    random_state=42,
    verbosity=-1
)

    lgbm.fit(x_train, y_train)

    forecast = lgbm.predict(x_test)

    test_results = site_df.iloc[split_index:].copy()
    test_results['forecasted_consumption'] = forecast

    return lgbm, test_results

    forecast = np.maximum(forecast, 0)

    mae = mean_absolute_error(y_test, forecast)
    rmse = np.sqrt(mean_squared_error(y_test, forecast))

    actual = y_test.to_numpy()
    valid = actual != 0

    mape = (
        mean_absolute_percentage_error(
            actual[valid], forecast[valid]
        ) * 100
        if valid.any() else np.nan
    )

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

def simulate_inventory(test_results, site_meta, lead_time_days=2, buffer_rain_threshold=10, buffer_increase=0.10):
    df_sim = test_results[['consumed_tonnes', 'forecasted_consumption', 'rain_mm']].copy()
    df_sim["sim_inventory"] = 0.0
    df_sim["reorder_flag"] = False
    df_sim['buffer_applied'] = False
    df_sim["delivered_quantity"] = 0.0
    df_sim["unmet_demand"] = 0.0
    df_sim["recommended_delivery_date"] = pd.NaT
    df_sim["recommended_delivery_quantity"] = 0.0

    inventory = site_meta['initial_inventory']
    delivery_queue = {}

    silo_capacity = site_meta['silo_capacity']
    inventory = site_meta['initial_inventory']

    reorder_threshold = site_meta['reorder_threshold']
    target_inventory = site_meta['target_inventory']

    df_sim = test_results[
    ['date', 'site_id', 'cement_type',
     'forecasted_consumption', 'rain_mm']
].copy()

    df_sim = df_sim.rename(
    columns={'rain_mm': 'rain_forecast_mm'}
    )
    df_sim['date'] = pd.to_datetime(df_sim['date'])

    df_sim = df_sim.sort_values(
    ['site_id', 'cement_type', 'date']
).reset_index(drop=True)

    for i, row in df_sim.iterrows():

    today = row["date"]

    # Receive scheduled deliveries
    delivered = delivery_queue.pop(today, 0.0)
    inventory = min(capacity, inventory + delivered)

    df_sim.loc[i, "delivered_quantity"] = delivered

    # Apply forecasted consumption
    consumption = max(
        0, float(row["forecasted_consumption"])
    )

    unmet = max(0, consumption - inventory)
    inventory = max(0, inventory - consumption)

    df_sim.loc[i, "sim_inventory"] = inventory
    df_sim.loc[i, "unmet_demand"] = unmet

    # Reorder when inventory is low
    if inventory < threshold and not delivery_queue:

        delivery_date = today + pd.Timedelta(
            days=lead_time_days
        )

        delivery_qty = target_inventory - inventory
        if row['rain_forecast_mm'] > buffer_rain_threshold:
                    delivery_qty *= (1 + buffer_increase)
                    df_sim.loc[i, 'buffer_applied'] = True

        delivery_qty = max(0, capacity - inventory)

        delivery_queue[delivery_date] = delivery_qty

        df_sim.loc[i, "reorder_flag"] = True
        df_sim.loc[
            i, "recommended_delivery_date"
        ] = delivery_date.strftime('%Y-%m-%d')

        df_sim.loc[
            i, "recommended_delivery_quantity"
        ] = round(delivery_qty, 2)

    return df_sim

def run_pipeline(df, site_metadata):
    all_results = []

    for site_id in site_metadata:
        print(f"Processing for {site_id}...")

        site_df = engineer_features(df, site_id)

        lgbm, test_results = train_lgbm(site_df)

        sim_results = simulate_inventory(
            test_results,
            site_metadata[site_id]
        )

        sim_results['site_id'] = site_id

        all_results.append(
            sim_results.reset_index()
        )

    return pd.concat(all_results, ignore_index=True)

