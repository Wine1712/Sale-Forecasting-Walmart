# agent_core.py
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from statsmodels.tsa.statespace.sarimax import SARIMAX

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor


AGENT_CONFIG = {
    "DATA_DIR": "./data_set",          
    "WEATHER_PATH": None,           
    "USE_LOG_TARGET": True,

    "VAL_WEEKS": 16,
    "TEST_WEEKS": 16,
    "SEASONAL_PERIOD": 52,

    "RUN_SARIMAX": False,            # SARIMAX was bad in your output; keep off for UI demo
    "RUN_XGB": True,
    "RUN_LGB": True,
    "RUN_CAT": True,

    "TUNE_BOOSTING": False,          # keep fast for UI
    "TUNE_TRIALS": 20,
    "TS_CV_SPLITS": 4,

    "MODEL_SELECT_RULE": "MAPE_then_Acc10",

    "INVENTORY_SAFETY_STOCK_PCT": 0.10,
}


def to_sales_scale(arr, use_log):
    arr = np.asarray(arr)
    return np.expm1(arr) if use_log else arr

def mape(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100

def forecast_accuracy(y_true, y_pred, tolerance=0.10):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    lower = y_true*(1-tolerance); upper = y_true*(1+tolerance)
    return (((y_pred >= lower) & (y_pred <= upper)).mean() * 100)

def evaluate_regression(name, y_true_sales, y_pred_sales):
    mse = mean_squared_error(y_true_sales, y_pred_sales)
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true_sales, y_pred_sales),
        "RMSE": np.sqrt(mse),
        "MAPE_%": mape(y_true_sales, y_pred_sales),
        "Acc_10%": forecast_accuracy(y_true_sales, y_pred_sales, 0.10),
        "Acc_20%": forecast_accuracy(y_true_sales, y_pred_sales, 0.20),
        "R2": r2_score(y_true_sales, y_pred_sales),
    }

def add_yearweek_cols(df):
    df = df.copy()
    iso = df["Date"].dt.isocalendar()
    df["iso_year"] = iso.year.astype(int)
    df["iso_week"] = iso.week.astype(int)
    df["YearWeek"] = df["iso_year"].astype(str) + "-W" + df["iso_week"].astype(str).str.zfill(2)
    return df

def iso_yearweek_to_date(year: int, week: int):
    # Monday of ISO week
    return pd.to_datetime(f"{int(year)}-W{int(week):02d}-1", format="%G-W%V-%u")


class SalesForecastAgent:
    def __init__(self, config):
        self.cfg = config
        self.models = {}
        self.results_df = None
        self.best_model_name = None
        self.features = None
        self._data_cache = None

    def load_data(self):
        if self._data_cache is not None:
            return self._data_cache

        data_dir = self.cfg["DATA_DIR"]
        train = pd.read_csv(f"{data_dir}/train.csv")
        features = pd.read_csv(f"{data_dir}/features.csv")
        stores = pd.read_csv(f"{data_dir}/stores.csv")

        train["Date"] = pd.to_datetime(train["Date"])
        features["Date"] = pd.to_datetime(features["Date"])

        df = train.merge(features, on=["Store","Date","IsHoliday"], how="left")
        df = df.merge(stores, on="Store", how="left")

        if self.cfg["WEATHER_PATH"]:
            w = pd.read_csv(self.cfg["WEATHER_PATH"])
            w["Date"] = pd.to_datetime(w["Date"])
            df = df.merge(w, on=["Store","Date"], how="left")

        df["IsHoliday"] = df["IsHoliday"].astype(int)
        if "Type" in df.columns:
            df["Type"] = df["Type"].map({"A":0,"B":1,"C":2})

        self._data_cache = df
        return df

    def select_series(self, df, store, dept):
        d = df[(df["Store"]==store) & (df["Dept"]==dept)].copy()
        d = d.sort_values("Date").reset_index(drop=True)
        return d

    def make_features(self, d):
        use_log = self.cfg["USE_LOG_TARGET"]

        d = d.copy()
        d["y_raw"] = d["Weekly_Sales"].astype(float)
        d["y"] = np.log1p(d["y_raw"]) if use_log else d["y_raw"]

        d["year"] = d["Date"].dt.year
        d["month"] = d["Date"].dt.month
        d["weekofyear"] = d["Date"].dt.isocalendar().week.astype(int)
        d["quarter"] = d["Date"].dt.quarter
        d["t"] = np.arange(len(d))

        d["sin_week"] = np.sin(2*np.pi*d["weekofyear"]/52)
        d["cos_week"] = np.cos(2*np.pi*d["weekofyear"]/52)

        holiday_idx = np.where(d["IsHoliday"].values == 1)[0]
        if len(holiday_idx) > 0:
            d["dist_to_holiday"] = [np.min(np.abs(holiday_idx - i)) for i in range(len(d))]
        else:
            d["dist_to_holiday"] = 999

        for L in [1,2,4,8,52]:
            d[f"lag_{L}"] = d["y"].shift(L)

        for w in [4,12]:
            d[f"roll_mean_{w}"] = d["y"].shift(1).rolling(w).mean()
            d[f"roll_std_{w}"]  = d["y"].shift(1).rolling(w).std()

        d = d.dropna().reset_index(drop=True)

        for c in d.columns:
            if pd.api.types.is_numeric_dtype(d[c]):
                d[c] = d[c].replace([np.inf, -np.inf], np.nan)

        # Pandas 3+ compatible
        d = d.ffill().bfill()

        FEATURES = [
            "IsHoliday","dist_to_holiday",
            "Temperature","Fuel_Price","CPI","Unemployment",
            "Size","Type",
            "month","quarter","t","sin_week","cos_week",
            "lag_1","lag_2","lag_4","lag_8","lag_52",
            "roll_mean_4","roll_mean_12","roll_std_4","roll_std_12",
        ]
        FEATURES = [c for c in FEATURES if c in d.columns]

        base = set(FEATURES + ["Weekly_Sales","y","y_raw","Date","Store","Dept"])
        extra_numeric = []
        for c in d.columns:
            if c in base:
                continue
            if pd.api.types.is_numeric_dtype(d[c]):
                extra_numeric.append(c)
        FEATURES += extra_numeric

        self.features = FEATURES
        return d

    def split(self, d):
        val_weeks = self.cfg["VAL_WEEKS"]
        test_weeks = self.cfg["TEST_WEEKS"]
        n = len(d)
        test_start = n - test_weeks
        val_start = test_start - val_weeks
        return d.iloc[:val_start].copy(), d.iloc[val_start:test_start].copy(), d.iloc[test_start:].copy()

    def seasonal_naive(self, history_raw, steps):
        season = self.cfg["SEASONAL_PERIOD"]
        hist = np.asarray(history_raw)
        preds = []
        for i in range(steps):
            preds.append(hist[-season+i] if len(hist) >= season else hist[-1])
        return np.array(preds)

    def train_models(self, train_df, val_df):
        # 1) Build X/y FIRST
        X_train = train_df[self.features].copy()
        y_train = train_df["y"].values
        X_val = val_df[self.features].copy()

        # 2) Remove constant columns
        low_var = [c for c in X_train.columns if X_train[c].nunique() <= 1]
        if low_var:
            X_train = X_train.drop(columns=low_var)
            X_val   = X_val.drop(columns=low_var)
            self.features = [c for c in self.features if c not in low_var]

        # 3) Ridge
        ridge = Ridge(alpha=2.0, random_state=42)
        ridge.fit(X_train, y_train)
        self.models["Ridge"] = ridge

        # SARIMAX (optional)
        if self.cfg["RUN_SARIMAX"]:
            exog_cols = [c for c in ["IsHoliday","Temperature","Fuel_Price","CPI","Unemployment","dist_to_holiday"]
                         if c in train_df.columns]
            sar = SARIMAX(
                train_df["y"].values,
                exog=train_df[exog_cols].values if exog_cols else None,
                order=(1,0,1),
                seasonal_order=(1,1,0,52),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            self.models["SARIMAX"] = (sar, exog_cols)

        # Train on train+val for boosting
        X_trainval = pd.concat([train_df[self.features], val_df[self.features]], axis=0).copy()
        y_trainval = np.concatenate([train_df["y"].values, val_df["y"].values])

        if self.cfg["RUN_XGB"]:
            xgb_model = xgb.XGBRegressor(
                n_estimators=1200, learning_rate=0.03, max_depth=6,
                subsample=0.9, colsample_bytree=0.9, random_state=42
            )
            xgb_model.fit(X_trainval, y_trainval)
            self.models["XGBoost"] = xgb_model

        if self.cfg["RUN_LGB"]:
            lgb_model = lgb.LGBMRegressor(
                n_estimators=2000, learning_rate=0.03, num_leaves=63,
                min_child_samples=5, min_split_gain=0.0,
                subsample=0.9, colsample_bytree=0.9,
                random_state=42,
                verbose=-1
            )
            lgb_model.fit(X_trainval, y_trainval)
            self.models["LightGBM"] = lgb_model

        if self.cfg["RUN_CAT"]:
            cat_model = CatBoostRegressor(
                iterations=2500, learning_rate=0.03, depth=6,
                loss_function="RMSE", random_seed=42,
                verbose=0
            )
            cat_model.fit(X_trainval, y_trainval)
            self.models["CatBoost"] = cat_model

    def predict_model(self, name, obj, df_part):
        use_log = self.cfg["USE_LOG_TARGET"]
        if name == "SARIMAX":
            sar, exog_cols = obj
            pred = sar.forecast(
                steps=len(df_part),
                exog=df_part[exog_cols].values if exog_cols else None
            )
            return to_sales_scale(pred, use_log)

        pred = obj.predict(df_part[self.features])
        return to_sales_scale(pred, use_log)

    def evaluate_and_select(self, train_df, val_df, test_df):
        use_log = self.cfg["USE_LOG_TARGET"]

        y_test_sales = to_sales_scale(test_df["y"].values, use_log)

        results = []

        # baseline
        test_pred_naive = self.seasonal_naive(
            np.concatenate([train_df["y_raw"].values, val_df["y_raw"].values]),
            len(test_df)
        )
        results.append(evaluate_regression("SeasonalNaive (TEST)", test_df["y_raw"].values, test_pred_naive))

        preds_test = {"SeasonalNaive": test_pred_naive}

        # models
        for name, obj in self.models.items():
            test_pred = self.predict_model(name, obj, test_df)
            preds_test[name] = test_pred
            results.append(evaluate_regression(f"{name} (TEST)", y_test_sales, test_pred))

        results_df = pd.DataFrame(results)
        test_rows = results_df.copy()

        if self.cfg["MODEL_SELECT_RULE"] == "MAPE_then_Acc10":
            test_rows = test_rows.sort_values(["MAPE_%","Acc_10%"], ascending=[True, False])
        else:
            test_rows = test_rows.sort_values(["MAPE_%"], ascending=[True])

        best_name = test_rows.iloc[0]["Model"].replace(" (TEST)", "")
        self.best_model_name = best_name
        self.results_df = results_df

        return preds_test, test_rows
    
    def inventory_plan_next_month(self, test_df, pred_sales, safety_stock_pct=0.10):
        pred_sales = np.asarray(pred_sales)
        next_4w = float(pred_sales[-4:].sum())
        recommended = next_4w * (1 + safety_stock_pct)
        return {
            "next_4_weeks_forecast_sales": next_4w,
            "safety_stock_pct": float(safety_stock_pct),
            "recommended_inventory_level": float(recommended)
        }
    
    def _make_row_features_from_history(self, hist_df, current_row: dict):
        """
        Build a 1-row feature DataFrame for a future week using the last known history to compute lags/rolls.
        """
        dt = pd.to_datetime(current_row["Date"])
        weekofyear = int(dt.isocalendar().week)

        row = dict(current_row)
        row["month"] = dt.month
        row["quarter"] = (dt.month - 1) // 3 + 1
        row["t"] = int(hist_df["t"].iloc[-1] + 1) if "t" in hist_df.columns else int(len(hist_df))
        row["sin_week"] = np.sin(2*np.pi*weekofyear/52)
        row["cos_week"] = np.cos(2*np.pi*weekofyear/52)

        # dist_to_holiday (simple: distance to nearest holiday index in history)
        if "IsHoliday" in hist_df.columns and hist_df["IsHoliday"].sum() > 0:
            holiday_idx = np.where(hist_df["IsHoliday"].values == 1)[0]
            row["dist_to_holiday"] = int(np.min(np.abs(holiday_idx - len(hist_df))))
        else:
            row["dist_to_holiday"] = 999

        y_hist = hist_df["y"].values
        for L in [1,2,4,8,52]:
            row[f"lag_{L}"] = float(y_hist[-L]) if len(y_hist) >= L else float(y_hist[-1])

        def roll_mean(arr, w):
            if len(arr) < w: return float(np.mean(arr))
            return float(np.mean(arr[-w:]))

        def roll_std(arr, w):
            if len(arr) < 2: return 0.0
            if len(arr) < w: return float(np.std(arr, ddof=1))
            return float(np.std(arr[-w:], ddof=1))

        row["roll_mean_4"]  = roll_mean(y_hist, 4)
        row["roll_mean_12"] = roll_mean(y_hist, 12)
        row["roll_std_4"]   = roll_std(y_hist, 4)
        row["roll_std_12"]  = roll_std(y_hist, 12)

        one = pd.DataFrame([row])

        for c in one.columns:
            if pd.api.types.is_numeric_dtype(one[c]):
                one[c] = one[c].replace([np.inf, -np.inf], np.nan)
        one = one.ffill().bfill()

        # ensure all features exist
        for c in self.features:
            if c not in one.columns:
                one[c] = 0

        return one[self.features]
    
    def forecast_future(
        self,
        store: int,
        dept: int,
        start_year: int,
        start_week: int,
        horizon_weeks: int = 8,
        holiday_first_week: int | None = None,
        future_exog_df: pd.DataFrame | None = None,
    ):
        """
        Forecast future weeks beyond dataset end using the best model only.
        - start_year/start_week: ISO week start like 2011-W12
        - holiday_first_week: override IsHoliday for the FIRST forecast week (0/1) if provided
        - future_exog_df: optional CSV with Date (+Store optional) and exog columns like Temperature, CPI, etc.
        """
        df = self.load_data()
        one = self.select_series(df, store, dept)
        d = self.make_features(one)

        # Train models using last VAL_WEEKS as validation
        if len(d) > self.cfg["VAL_WEEKS"] + 10:
            tr = d.iloc[:-self.cfg["VAL_WEEKS"]].copy()
            va = d.iloc[-self.cfg["VAL_WEEKS"]:].copy()
        else:
            tr = d.iloc[:-1].copy()
            va = d.iloc[-1:].copy()

        self.models = {}
        self.train_models(tr, va)
        preds_tmp, rows_tmp = self.evaluate_and_select(tr, va, va)  # selection proxy
        best = self.best_model_name

        model_obj = self.models.get(best, None)

        start_date = iso_yearweek_to_date(start_year, start_week)

        # --- ensure forecasting is beyond dataset end ---
        last_date = pd.to_datetime(d["Date"].max())
        if start_date <= last_date:
            start_date = last_date + pd.Timedelta(weeks=1)

        future_dates = [start_date + pd.Timedelta(weeks=i) for i in range(horizon_weeks)]

        # prepare future exog
        fx = None
        if future_exog_df is not None and len(future_exog_df) > 0:
            fx = future_exog_df.copy()
            fx["Date"] = pd.to_datetime(fx["Date"])
            if "Store" in fx.columns:
                fx = fx[fx["Store"] == store].copy()
            fx = fx.set_index("Date")

        # last known exog fallback
        last = d.iloc[-1].to_dict()

        # columns to carry/expect
        exog_base = ["IsHoliday","Temperature","Fuel_Price","CPI","Unemployment","Size","Type"]
        extra_num = []
        for c in d.columns:
            if c in exog_base: 
                continue
            skip = (
                c in ["Weekly_Sales","y","y_raw","year","month","weekofyear","quarter","t",
                    "sin_week","cos_week","dist_to_holiday"]
                or c.startswith("lag_")
                or c.startswith("roll_")
            )
            if skip:
                continue
            if pd.api.types.is_numeric_dtype(d[c]):
                extra_num.append(c)

        hist = d.copy().sort_values("Date").reset_index(drop=True)
        preds_sales = []

        for i, dt in enumerate(future_dates):
            row = {"Date": dt, "Store": store, "Dept": dept}

            # fill exog from uploaded future file else carry-forward
            for c in exog_base + extra_num:
                if fx is not None and dt in fx.index and c in fx.columns:
                    row[c] = fx.loc[dt, c]
                else:
                    row[c] = last.get(c, 0)

            # override holiday for first future week
            if i == 0 and holiday_first_week is not None:
                row["IsHoliday"] = int(holiday_first_week)

            X_one = self._make_row_features_from_history(hist, row)

            if model_obj is None or best == "SeasonalNaive":
                pred_sales = float(self.seasonal_naive(hist["y_raw"].values, 1)[0])
            else:
                pred_y = float(model_obj.predict(X_one)[0])
                pred_sales = float(np.expm1(pred_y) if self.cfg["USE_LOG_TARGET"] else pred_y)

            preds_sales.append(pred_sales)

            # update history with predicted y values for next-step lags
            new = row.copy()
            new["y_raw"] = pred_sales
            new["y"] = float(np.log1p(pred_sales) if self.cfg["USE_LOG_TARGET"] else pred_sales)
            new["t"] = int(hist["t"].iloc[-1] + 1) if "t" in hist.columns else int(len(hist))
            hist = pd.concat([hist, pd.DataFrame([new])], ignore_index=True)

        out = pd.DataFrame({"Date": future_dates, "Predicted_Sales": preds_sales})
        out = add_yearweek_cols(out)

        return {"best_model": best, "future_forecast": out}

    def run(self, store=1, dept=1):
        df = self.load_data()
        one = self.select_series(df, store, dept)
        d = self.make_features(one)
        train_df, val_df, test_df = self.split(d)

        self.models = {}
        self.train_models(train_df, val_df)

        preds_test, test_rows = self.evaluate_and_select(train_df, val_df, test_df)

        best = self.best_model_name
        best_pred = preds_test.get(best, preds_test["SeasonalNaive"])

        plan = self.inventory_plan_next_month(
            test_df, best_pred,
            safety_stock_pct=self.cfg.get("INVENTORY_SAFETY_STOCK_PCT", 0.10)
        )

        return {
            "best_model": best,
            "test_rows_sorted": test_rows,
            "preds_test": preds_test,
            "test_df": test_df,
            "inventory_plan": plan,
        }