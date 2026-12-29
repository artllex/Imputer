# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

from sklearn.base import BaseEstimator, TransformerMixin
from autoimpute.imputations import MultipleImputer
from sklearn.feature_selection import RFE
from lightgbm import LGBMClassifier, LGBMRegressor
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import inspect
import io
import warnings
import datetime
import os
import logging
from typing import Optional
import base64
from autoimpute.visuals import plot_imp_dists, plot_imp_boxplots



class Imputer(BaseEstimator, TransformerMixin):
    def __init__(self, 
                 list_num_cols, 
                 list_cat_cols, 
                 imp_custom_mapping=None, 
                 n_iter=5, 
                 n_iter_pmm=1,
                 seed=42, 
                 max_rows=1000,
                 top_n_predictors=2,
                 verbose: bool = True,
                 save_plots: bool = True,
                 save_path: str = "reports/imputer.html"
                 ):
        self.list_num_cols = list_num_cols
        self.list_cat_cols = list_cat_cols
        self.imp_custom_mapping = imp_custom_mapping
        self.n_iter = n_iter
        self.n_iter_pmm = n_iter_pmm
        self.seed = seed
        self.max_rows = max_rows
        self.top_n_predictors = top_n_predictors
        self.verbose = verbose
        self.save_plots = save_plots
        self._base_save_path = save_path

        # internal
        self.strat_map = {}
        self.non_pmm_strat_map = {}
        self.pmm_strat_map = {}
        self.top_predictors_dict = {}
        self.imputer_non_pmm = None
        self.imputers_pmm_dict = {}
        self.fitted_pmm_results = {}
        self._timestamped_save_path = None
        self.html_content = (
            "<html><head><meta charset='utf-8'>"
            "<title>Raport Imputacji Braków Danych</title>"
            "<style>"
            "body { font-family: Arial, sans-serif; margin: 20px; }"
            ".column-section { margin-bottom: 50px; }"
            ".summary { margin-top: 20px; }"
            ".summary table { border-collapse: collapse; width: 100%; }"
            ".summary th, .summary td { border: 1px solid #dddddd; "
            "text-align: left; padding: 8px; }"
            ".summary th { background-color: #f2f2f2; }"
            "pre { background-color: #f8f8f8; padding: 10px; "
            "border: 1px solid #dddddd; white-space: pre-wrap; }"
            "table.plot-grid { width: 100%; }"
            "table.plot-grid td { padding: 10px; }"
            "table.plot-grid img, "
            ".plotly-figure { width: 100%; height: auto; }"
            "</style></head>"
            "<body><h1>Raport Stabilizacji Rozkładu</h1>"
        )
        warnings.filterwarnings(
            "ignore", category=UserWarning, module="autoimpute.visuals"
            )
        self.logger = logging.getLogger(__name__)
    @property
    def save_path(self):
        """
        Właściwość zwraca save_path z dołączonym timestampem.
        Dzięki temu oryginalny parametr nie jest modyfikowany,
        co umożliwia prawidłowe klonowanie obiektu.
        """
        if self._timestamped_save_path is None:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            base, ext = os.path.splitext(self._base_save_path)
            self._timestamped_save_path = f"{base}_{timestamp}{ext}"
        return self._timestamped_save_path
    
    def get_params(self, deep=True):
        """ 
        Nadpisuje get_params, by zwrócić oryginalną 
        wartość save_path, co umożliwi poprawne klonowanie obiektu.
        """
        params = super().get_params(deep=deep)
        params["save_path"] = self._base_save_path
        return params

    def fit(self, X, y=None):
        df = X.copy()
        self.X = df.copy()
        (
            self.strat_map,
            self.pmm_strat_map,
            self.non_pmm_strat_map,
            self.miss_df
        ) = self.prepare_imputer_strategies(df)

        # Fit imputer for non-PMM columns
        self.imputer_non_pmm = self._fit_non_pmm_imputer()

        # Fit PMM imputers per column
        self.top_predictors_dict = self._get_top_predictors_for_pmm_columns()
        self.imputers_pmm_dict, self.fitted_pmm_results = (
            self._fit_pmm_imputers()
            )

        return self

    def transform(self, X):
        df = X.copy()

        # Imputuj wartości nie-PMM
        df = self._transform_non_pmm_columns(df)

        # Imputuj wartości PMM
        df = self._transform_pmm_columns(df)

        if self.save_plots and self.save_path is not None:
            html_report = self.report_imputation(X)
            os.makedirs("reports", exist_ok=True)
            with open(self.save_path, "w", encoding="utf-8") as f:
                f.write(html_report)
            if self.verbose:
                self.logger.info("Raport HTML został zapisany " 
                                 "do pliku %s", self.save_path)
                self.logger.info("\n")
        return df
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def prepare_imputer_strategies(self, df):
        miss_df = df.copy()
        missing = df.columns[df.isna().any()].tolist()
        missing_num = [col for col in missing if col in self.list_num_cols]
        missing_cat = [col for col in missing if col in self.list_cat_cols]

        strat_map = {}
        for col in missing_num:
            strat_map[col] = "mean"
        for col in missing_cat:
            strat_map[col] = "mode"

        if isinstance(self.imp_custom_mapping, dict):
            for col, method in self.imp_custom_mapping.items():
                strat_map[col] = method

        valid_missing_cols = set(missing_num + missing_cat)
        strat_map = {col: method for col, method in strat_map.items() 
                     if col in valid_missing_cols}

        non_pmm_strat_map = {col: method for col, method in strat_map.items() 
                             if method != "pmm"}
        pmm_strat_map = {col: method for col, method in strat_map.items() 
                         if method == "pmm"}

        self.missing_table_ = Imputer.missing_data(df)
        return strat_map, pmm_strat_map, non_pmm_strat_map, miss_df

    def _fit_non_pmm_imputer(self):
        self.non_pmm_num_cols_ = [col for col in self.non_pmm_strat_map 
                                  if col in self.list_num_cols]
        self.non_pmm_cat_cols_ = [col for col in self.non_pmm_strat_map 
                                  if col in self.list_cat_cols]

        self.imputer_non_pmm_num = None
        self.imputer_non_pmm_cat = None

        if self.non_pmm_num_cols_:
            imp_num = MultipleImputer(
                strategy={col: self.non_pmm_strat_map[col] for col 
                          in self.non_pmm_num_cols_},
                n=self.n_iter,
                return_list=True,
                seed=self.seed
            )
            self.imputer_non_pmm_num = imp_num.fit(
                self.miss_df[self.non_pmm_num_cols_])

        if self.non_pmm_cat_cols_:
            imp_cat = MultipleImputer(
                strategy={col: self.non_pmm_strat_map[col] for col 
                          in self.non_pmm_cat_cols_},
                n=self.n_iter,
                return_list=True,
                seed=self.seed
            )
            self.imputer_non_pmm_cat = imp_cat.fit(
                self.miss_df[self.non_pmm_cat_cols_])

        return (self.imputer_non_pmm_num, self.imputer_non_pmm_cat)

    def _transform_non_pmm_columns(self, df):
        df_result = df.copy()

        # Imputacja numeryczna
        if self.non_pmm_num_cols_ and self.imputer_non_pmm_num:
            cols = [col for col in self.non_pmm_num_cols_ 
                    if col in df.columns]
            df_input = df[cols]
            result = self.imputer_non_pmm_num.transform(df_input)
            df_avg = sum([r[1][cols] for r in result]) / len(result)
            df_result[cols] = df_avg

        # Imputacja kategoryczna
        if self.non_pmm_cat_cols_ and self.imputer_non_pmm_cat:
            cols = [col for col in self.non_pmm_cat_cols_ 
                    if col in df.columns]
            df_input = df[cols]
            result = self.imputer_non_pmm_cat.transform(df_input)

            for col in cols:
                imputations = [r[1][col] for r in result]
                mode_series = (
                    self._majority_vote_across_iterations(imputations)
                    )
                mask_na = df_result[col].isna()
                df_result.loc[mask_na, col] = mode_series[mask_na]

        return df_result

    def _get_top_predictors_for_pmm_columns(self):
        top_predictors = {}
        for col in self.pmm_strat_map:
            df_model = self.miss_df.dropna(subset=[col])
            y = df_model[col]
            X = df_model.drop(columns=[col])

            is_binary = y.dropna().nunique() <= 2
            model = (
                LGBMClassifier(
                    random_state=self.seed,
                    force_col_wise=True,
                    is_unbalance=True,
                    n_estimators=50,
                    max_depth=6,
                    min_child_samples=300,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8
                )
                if is_binary else
                LGBMRegressor(
                    force_col_wise=True,
                    random_state=self.seed,
                    n_estimators=50,
                    max_depth=6,
                    min_child_samples=300,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8
                )
            )

            selector = RFE(
                estimator=model,
                step=1,
                n_features_to_select=min(self.top_n_predictors, X.shape[1]),
                verbose=0
            )
            selector.fit(X, y)
            selected = list(X.columns[selector.support_])
            top_predictors[col] = selected
        return top_predictors

    def _fit_pmm_imputers(self):
        imputers = {}
        fitted = {}
        for col, predictors in self.top_predictors_dict.items():
            strat = {col: 'pmm'}
            cols_needed = list(set([col] + predictors))
            df_sub = self.miss_df[cols_needed].copy()
            df_sample = df_sub.sample(n=min(self.max_rows, len(df_sub)), 
                                      random_state=self.seed)

            imp = MultipleImputer(
                strategy=strat,
                predictors={col: predictors},
                n=self.n_iter_pmm,
                return_list=True,
                seed=self.seed
            )
            fit_result = imp.fit(df_sample)
            imputers[col] = imp
            fitted[col] = fit_result
        return imputers, fitted
    
    def _transform_pmm_columns(self, df):
        result_pmm = {}
        for col, imputer in self.imputers_pmm_dict.items():
            predictors = self.top_predictors_dict[col]
            cols_needed = [col] + predictors
            df_sub = df[cols_needed].copy()
            fitted = self.fitted_pmm_results[col]
            imputed_versions = fitted.transform(df_sub)
            result_pmm[col] = imputed_versions
            avg_series = (sum([d[1][col] for d in imputed_versions]) 
                          / len(imputed_versions))
            mask_na = df[col].isna()
            df.loc[mask_na, col] = avg_series[mask_na]
        self.result_pmm = result_pmm
        return df
    
    def report_imputation(
            self, 
            df: pd.DataFrame, 
            output_filename: Optional[str] = None
            ) -> str:
        if output_filename is None:
            output_filename = self.save_path

        if not hasattr(self, "missing_table_"):
            self.missing_table_ = Imputer.missing_data(df)
        missing = self.missing_table_
        missing = missing[missing["Missing Count"] > 0]

        html_parts = [self.html_content]

        html_parts += self._generate_non_pmm_report(df, missing)
        html_parts += self.plot_pmm_distributions_by_iter()
        html_parts += self._generate_summary_table(df, missing)

        html_parts.append("</body></html>")
        return "\n".join(html_parts)

    def _generate_non_pmm_report(self, df, missing):
        html_parts = []

        # --- NUMERIC ---
        if self.imputer_non_pmm_num and self.non_pmm_num_cols_:
            cols = [col for col in self.non_pmm_num_cols_ if col in df.columns]
            result_num = self.imputer_non_pmm_num.transform(df[cols])

            for col in cols:
                miss_pct = (missing.at[col, "Missing Percentage [%]"] 
                            if col in missing.index else 0)
                strategy = self.non_pmm_strat_map.get(col, "N/A")
                html_parts += self._generate_numeric_plots(
                    col, df[col], result_num, self.imputer_non_pmm_num, 
                    miss_pct, strategy)
                html_parts.append("<hr>")

        # --- CATEGORICAL ---
        if self.imputer_non_pmm_cat and self.non_pmm_cat_cols_:
            cols = [col for col in self.non_pmm_cat_cols_ if col in df.columns]
            result_cat = self.imputer_non_pmm_cat.transform(df[cols])
            imputed_df_cat = result_cat[0][1]

            for col in cols:
                miss_pct = (missing.at[col, "Missing Percentage [%]"] 
                            if col in missing.index else 0)
                strategy = self.non_pmm_strat_map.get(col, "N/A")
                html_parts += self._generate_categorical_plots(
                    col, df[col], imputed_df_cat[col], miss_pct, strategy)
                html_parts.append("<hr>")

        return html_parts

    def plot_pmm_distributions_by_iter(self):
        import matplotlib.pyplot as plt
        import seaborn as sns
        import io
        import base64

        html_parts = []
        html_parts.append(
            "<div class='column-section'><h2>" 
            "Rozkłady imputacji PMM (iteracje + dane obserwowane)</h2>"
            )

        missing_perc_map = {}
        if hasattr(self, "missing_table_"):
            missing_perc_map = (self.missing_table_["Missing Percentage [%]"]
                                .to_dict())
            
        if not hasattr(self, "result_pmm"):
            return ["<p>Brak wyników imputacji PMM.</p>"]

        for col, imputed_versions in self.result_pmm.items():
            # --- KDE PLOT ---
            fig_kde, ax_kde = plt.subplots(figsize=(6, 2.5))
            miss_pct = missing_perc_map.get(col, 0)
            title_text = f"{col}, {miss_pct}%, pmm"
            ax_kde.set_title(title_text, fontsize=12)

            for i, (_, df_imp) in enumerate(imputed_versions):
                sns.kdeplot(df_imp[col], label=f"{col}_{i+1}", 
                            linewidth=2.5, alpha=0.7, ax=ax_kde)

            obs_values = None
            if hasattr(self, "X") and col in self.X.columns:
                observed = self.X[col]
                imputed_idx = set()
                for _, df_imp in imputed_versions:
                    imputed_idx.update(df_imp.index[df_imp[col].isna()])
                obs_values = (observed.drop(index=imputed_idx, errors="ignore")
                              .dropna())

                if not obs_values.empty:
                    counts, bins = np.histogram(obs_values, bins=50)
                    bin_centers = 0.5 * (bins[1:] + bins[:-1])
                    ax_kde.bar(bin_centers, counts / counts.max(), 
                               width=(bins[1] - bins[0]),
                            label="Observed", alpha=0.4, 
                            color="black", edgecolor="gray")

            ax_kde.set_xlabel("imputed")
            ax_kde.set_ylabel("Density")
            ax_kde.legend(loc='best', title=None)
            ax_kde.tick_params(axis='both', labelsize=10)
            ax_kde.xaxis.label.set_fontsize(10)
            ax_kde.yaxis.label.set_fontsize(10)
            for label in ax_kde.get_xticklabels():
                label.set_fontsize(8)
            legend = ax_kde.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(10)

            buf_kde = io.BytesIO()
            fig_kde.savefig(buf_kde, format="png", bbox_inches="tight")
            img_kde = base64.b64encode(buf_kde.getvalue()).decode("utf-8")
            buf_kde.close()
            plt.close(fig_kde)

            # --- BOXPLOT ---
            fig_box, ax_box = plt.subplots(figsize=(6, 2.5))
            ax_box.set_title("Boxplots", fontsize=12)

            box_records = []
            for i, (_, df_imp) in enumerate(imputed_versions):
                vals = df_imp[col].dropna()
                for val in vals:
                    box_records.append(
                        {"value": val, "source": f"{col}_{i+1}"})

            if obs_values is not None and not obs_values.empty:
                for val in obs_values:
                    box_records.append({"value": val, "source": "Observed"})

            df_box = pd.DataFrame(box_records)
            sns.boxplot(
                data=df_box, x="value", y="source", orient="h", ax=ax_box)

            ax_box.set_xlabel("imputed")
            ax_box.set_ylabel("")
            ax_box.tick_params(axis='both', labelsize=10)
            ax_box.xaxis.label.set_fontsize(10)
            ax_box.yaxis.label.set_fontsize(10)
            for label in ax_box.get_yticklabels():
                label.set_fontsize(8)

            buf_box = io.BytesIO()
            fig_box.savefig(buf_box, format="png", bbox_inches="tight")
            img_box = base64.b64encode(buf_box.getvalue()).decode("utf-8")
            buf_box.close()
            plt.close(fig_box)

            # --- HTML Layout with 2 side-by-side plots ---
            html_parts.append(f"""
            <div style="display: flex; justify-content: space-between; 
                              margin-bottom: 30px;">
                <div style="flex: 1; text-align: center; padding: 10px;">
                    <img src="data:image/png;base64,{img_kde}
                    " alt="PMM KDE - {col}" style="max-width: 100%;">
                </div>
                <div style="flex: 1; text-align: center; padding: 10px;">
                    <img src="data:image/png;base64,{img_box}
                    " alt="PMM Boxplot - {col}" style="max-width: 100%;">
                </div>
            </div>
            """)

        html_parts.append("</div>")
        return html_parts

    def _generate_numeric_plots(
            self, 
            col, 
            series, 
            result, 
            imputer, 
            miss_pct, 
            strategy
            ):
        html_parts = []

        plot_imp_dists(
            imp_col=col,
            d=result,
            mi=imputer,
            title=f"{col}, {miss_pct}%, {strategy}",
            separate_observed=False,
            hist_observed=True,
            figsize=(6, 2.5)
        )
        fig_dist = plt.gcf()
        if fig_dist._suptitle is not None:
            fig_dist._suptitle.set_fontsize(12)
        for ax in fig_dist.axes:
            ax.tick_params(axis='both', labelsize=10)
            ax.xaxis.label.set_fontsize(10)
            ax.yaxis.label.set_fontsize(10)
            for label in ax.get_xticklabels():
                label.set_fontsize(8)
            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(10)
        buf = io.BytesIO()
        fig_dist.savefig(buf, format='png', bbox_inches='tight')
        img_dist = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.close()
        plt.close(fig_dist)

        plot_imp_boxplots(
            imp_col=col,
            d=result,
            mi=imputer,
            title="Boxplots",
            figsize=(6, 2.5)
        )
        fig_box = plt.gcf()
        if fig_box._suptitle is not None:
            fig_box._suptitle.set_fontsize(12)
        for ax in fig_box.axes:
            ax.tick_params(axis='both', labelsize=10)
            ax.xaxis.label.set_fontsize(10)
            ax.yaxis.label.set_fontsize(10)
            for label in ax.get_xticklabels():
                label.set_fontsize(8)
            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(10)
        buf = io.BytesIO()
        fig_box.savefig(buf, format='png', bbox_inches='tight')
        img_box = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.close()
        plt.close(fig_box)

        html_parts.append(
            f"<h3>{col} (Missing: {miss_pct}%, Strategy: {strategy})</h3>")
        html_parts.append(f"""
        <div style="display: flex;">
            <div style="flex: 1; text-align: center; padding: 10px;">
                <img src="data:image/png;base64,
                          {img_dist}" alt="Dist for {col}">
            </div>
            <div style="flex: 1; text-align: center; padding: 10px;">
                <img src="data:image/png;base64,{img_box}" alt="Box for {col}">
            </div>
        </div>
        """)
        return html_parts

    def _generate_categorical_plots(
            self, 
            col, 
            orig_series, 
            imp_series, 
            miss_pct, 
            strategy
            ):
        html_parts = []

        fig_orig, ax_orig = plt.subplots(figsize=(6, 2.5))
        counts_orig = orig_series.astype(str).value_counts()
        ax_orig.bar(counts_orig.index, counts_orig.values, 
                    color='skyblue', edgecolor='black')
        ax_orig.set_title(f"Bar Plot (Przed) for {col}")
        ax_orig.title.set_fontsize(12)
        ax_orig.tick_params(axis='both', labelsize=10)
        ax_orig.xaxis.label.set_fontsize(10)
        ax_orig.yaxis.label.set_fontsize(10)
        for label in ax_orig.get_xticklabels():
            label.set_fontsize(8)
        buf = io.BytesIO()
        fig_orig.savefig(buf, format='png', bbox_inches='tight')
        img_orig = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.close()
        plt.close(fig_orig)

        fig_imp, ax_imp = plt.subplots(figsize=(6, 2.5))
        counts_imp = imp_series.astype(str).value_counts()
        ax_imp.bar(counts_imp.index, counts_imp.values, 
                   color='lightgreen', edgecolor='black')
        ax_imp.set_title(f"Bar Plot (Po) for {col}")
        ax_imp.title.set_fontsize(12)
        ax_imp.tick_params(axis='both', labelsize=10)
        ax_imp.xaxis.label.set_fontsize(10)
        ax_imp.yaxis.label.set_fontsize(10)
        for label in ax_imp.get_xticklabels():
            label.set_fontsize(8)
        buf = io.BytesIO()
        fig_imp.savefig(buf, format='png', bbox_inches='tight')
        img_imp = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.close()
        plt.close(fig_imp)

        html_parts.append(
            f"<h3>{col} (Missing: {miss_pct}%, Strategy: {strategy})</h3>")
        html_parts.append(f"""
        <div style="display: flex;">
            <div style="flex: 1; text-align: center; padding: 10px;">
                <img src="data:image/png;base64,
                          {img_orig}" alt="Bar przed {col}">
            </div>
            <div style="flex: 1; text-align: center; padding: 10px;">
                <img src="data:image/png;base64,{img_imp}" alt="Bar po {col}">
            </div>
        </div>
        """)
        return html_parts

    def _generate_summary_table(self, df, missing):
        html_parts = []
        missing_table = Imputer.missing_data(df)
        missing_table = missing_table[missing_table["Missing Count"] > 0]
        all_strategies = {**self.non_pmm_strat_map, **self.pmm_strat_map}
        missing_table["Strategy"] = missing_table.index.map(
            lambda x: all_strategies.get(x, "N/A")
        )
        missing_table = missing_table[
            ["Strategy", "Missing Percentage [%]", "Missing Count"]]

        html_parts.append(
            "<div class='summary'><h3>Podsumowanie braków danych</h3>")
        html_parts.append(missing_table.to_html(index=True, border=1))
        html_parts.append("</div>")
        return html_parts
    
    def get_feature_names_out(self, input_features=None):
        """
        Zwraca listę kolumn po transformacji — zakłada, że
        nazwy kolumn nie zmieniają się po imputacji.

        Parameters:
        ----------
        input_features : list or None
            Lista wejściowych nazw kolumn.

        Returns:
        -------
        np.ndarray
            Tablica nazw kolumn po transformacji.
        """
        if input_features is not None:
            return np.array(input_features)
        elif hasattr(self, "X"):
            return np.array(self.X.columns)
        else:
            raise AttributeError(
                "Nie można uzyskać nazw cech — brak input_features i self.X"
            )
    
    @staticmethod
    def missing_data(df: pd.DataFrame) -> pd.DataFrame:
        missing_percent = (df.isnull().mean() * 100).astype(int)
        missing_count = df.isnull().sum()
        missing_table = (
            pd.DataFrame({
                'Missing Percentage [%]': missing_percent,
                'Missing Count': missing_count
                })
        )
        return missing_table
    
    @staticmethod
    def check_missing_data(df: pd.DataFrame, df_name: str = None):
        if df_name is None:
            frame = inspect.currentframe().f_back
            for name, value in frame.f_globals.items():
                if value is df:
                    df_name = name
                    break
            else:
                df_name = 'DataFrame'
        
        missing = Imputer.missing_data(df)
        missing = (missing[missing['Missing Count'] > 0]
                   .sort_values(by='Missing Count', ascending=False))
        
        if not missing.empty:
            missing_columns = ', '.join(missing.index)
            message = ("Model cannot be created due to missing data in" 
                       f" {df_name} DataFrame.\n" 
                       f"Missing data in columns: {missing_columns}\n")
            print(message)
            return missing
        
        print(f"All OK: No missing data in '{df_name}' DataFrame.\n")
        return None
    
    @staticmethod
    def fill_missing_values(df):
        """
        Zamienia wartości NULL na 0 w kolumnach numerycznych.
        """
        df.fillna(
            {col: 0 for col 
             in df.select_dtypes(include=[np.number]).columns}, inplace=True
             )
        categorical_cols = (
            df.select_dtypes(include=['object', 'category']).columns
            )
        for col in categorical_cols:
            mode_value = df[col].mode()[0]
            df[col].fillna(mode_value, inplace=True)
        return df
    
    @staticmethod
    def fill_miss_tail_w_avg(
        df: pd.DataFrame, 
        cols: list, 
        date_col: str, 
        cutoff_date: Optional[str] = None
        ) -> pd.DataFrame:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        for col in cols:
            if col in df.columns:
                mean_val = df[col].mean()
                if cutoff_date is None:
                    missing_dates = df.loc[df[col].isna(), date_col]
                    if missing_dates.empty:
                        continue
                    current_cutoff = missing_dates.min()
                else:
                    current_cutoff = pd.to_datetime(cutoff_date)
                mask = df[date_col] <= current_cutoff
                df.loc[mask, col] = df.loc[mask, col].fillna(mean_val)
        return df
    
    @staticmethod
    def fill_miss_w_avg(df: pd.DataFrame, cols: list) -> pd.DataFrame:
        df = df.copy()
        for col in cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                mean_val = df[col].mean()
                df[col] = df[col].fillna(mean_val)
        return df
    
    @staticmethod
    def _majority_vote_across_iterations(
        imputations_list: list[pd.Series]
        ) -> pd.Series:
        """
        Dla podanej listy Series z wartościami 
        imputowanymi z kolejnych iteracji,
        zwraca Series z najczęściej występującą 
        wartością (mode) w wierszu.

        Parameters:
        imputations_list : list of pd.Series
            Lista Series z imputacjami (jedna na iterację).

        Returns:
        pd.Series
            Series z wartością najczęściej występującą 
            w każdej obserwacji.
        """
        import collections

        df = pd.concat(imputations_list, axis=1)
        df.columns = [f"iter_{i}" for i in range(len(imputations_list))]

        return df.apply(
            lambda row: collections.Counter(row.dropna()).most_common(1)[0][0]
            if not row.dropna().empty else np.nan, axis=1
        )


# Przykłady użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd

    df = pd.DataFrame({
        'col0': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'col1': [1, 2, np.nan, 4, 5, np.nan, 7, 8, 9, 10],
        'col2': [np.nan, 3, 3, 4, 5, 6, np.nan, 8, 9, 10],
        'col3': ['A', 'B', np.nan, 'B', 'A', 'A', 'B', np.nan, 'A', 'B']
    })
    custom_mapping = {
        'col1': 'mean',
        'col3': 'mode'
    }
    
    list_num_columns = df.select_dtypes(['float64', 'int64']).columns.tolist()
    list_cat_columns = df.select_dtypes(
        ['object', 'category']
        ).columns.tolist()

    print("Raport imputacji:")
    imputer = Imputer(
        list_num_cols=list_num_columns,
        list_cat_cols=list_cat_columns,
        imp_custom_mapping=custom_mapping,
        n_iter=3,
        seed=42,
        max_rows=500,
        top_n_predictors=3,
        verbose=True,
        save_plots=True
    )
    df_imputed = imputer.fit_transform(df)
    print("Dane po imputacji:")
    print(df_imputed)