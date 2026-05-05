import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# Global styling
plt.style.use("default")
sns.set_palette("husl")


class EnergyDataAnalyzer:
    def __init__(self, data_path="data/energy.csv"):
        self.data_path = data_path
        self.df = None
        self.processed_df = None

    # =========================
    # LOAD DATA
    # =========================
    def load_data(self):
        try:
            self.df = pd.read_csv(self.data_path, encoding="latin1")

            # Clean column names
            self.df.columns = self.df.columns.str.replace("�", "").str.strip()

            print("✅ Data loaded successfully!")
            print("Initial shape:", self.df.shape)
            print("Columns:", list(self.df.columns))

            return True

        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False

    # =========================
    # CLEAN DATA
    # =========================
    def clean_data(self):
        if self.df is None:
            return False

        df = self.df.copy()

        print("\n🔍 Cleaning data...")

        # Replace "-" with NaN
        df.replace("-", np.nan, inplace=True)

        # Rename important columns safely
        for col in df.columns:
            if "State" in col:
                df.rename(columns={col: "State"}, inplace=True)
            if "Nuclear" in col:
                df.rename(columns={col: "Nuclear (in MW)"}, inplace=True)

        print("Columns after rename:", df.columns.tolist())

        energy_cols = [
            "Coal",
            "Lignite",
            "Gas",
            "Diesel",
            "Nuclear (in MW)",
            "Hydel",
            "Other Renewable",
        ]

        # Convert numeric columns
        for col in energy_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Debug missing values
        print("\nMissing values:")
        print(df.isnull().sum())

        # Keep valid states only
        df = df[df["State"].notna()]

        # Fill missing energy values with 0
        df[energy_cols] = df[energy_cols].fillna(0)

        # Total energy calculation
        df["Total_Energy"] = df[energy_cols].sum(axis=1)

        # Remove rows with zero energy
        df = df[df["Total_Energy"] > 0]

        print("\n✅ Cleaning completed!")
        print("Final shape:", df.shape)

        if df.shape[0] == 0:
            print("❌ Dataset is empty after cleaning!")
            return False

        self.processed_df = df
        return True

    # =========================
    # ANALYSIS
    # =========================
    def analyze_data(self):
        df = self.processed_df

        print("\n📊 === ANALYSIS ===")
        print("Total states:", len(df))

        print("\nTop 5 States:")
        print(df.nlargest(5, "Total_Energy")[["State", "Total_Energy"]])

        print("\nBottom 5 States:")
        print(df.nsmallest(5, "Total_Energy")[["State", "Total_Energy"]])

    # =========================
    # VISUALIZATION (PREMIUM)
    # =========================
    def visualize_data(self):
        if self.processed_df is None:
            return

        df = self.processed_df.copy()

        try:
            print("\n📊 Generating premium visualizations...")

            energy_cols = [
                "Coal",
                "Lignite",
                "Gas",
                "Diesel",
                "Nuclear (in MW)",
                "Hydel",
                "Other Renewable",
            ]

            available_cols = [col for col in energy_cols if col in df.columns]

            # Improve font styling
            plt.rcParams.update(
                {"font.size": 10, "axes.titlesize": 14, "axes.labelsize": 11}
            )

            # =========================
            # FIGURE 1: OVERVIEW
            # =========================
            fig, axes = plt.subplots(2, 2, figsize=(18, 12))
            fig.suptitle(
                "⚡ Energy Generation Dashboard Overview",
                fontsize=18,
                fontweight="bold",
            )

            totals = df[available_cols].sum()

            # Bar Chart
            axes[0, 0].bar(totals.index, totals.values)
            axes[0, 0].set_title("Total Energy by Source")
            axes[0, 0].set_xlabel("Energy Source")
            axes[0, 0].set_ylabel("Generation (MW)")
            axes[0, 0].tick_params(axis="x", rotation=45)

            # Pie Chart
            axes[0, 1].pie(
                totals.values, labels=totals.index, autopct="%1.1f%%", startangle=90
            )
            axes[0, 1].set_title("Energy Mix (%)")

            # Top 10 States
            top10 = df.nlargest(10, "Total_Energy")
            axes[1, 0].barh(top10["State"], top10["Total_Energy"])
            axes[1, 0].set_title("Top 10 States by Energy")
            axes[1, 0].set_xlabel("Generation (MW)")
            axes[1, 0].invert_yaxis()

            # Distribution
            axes[1, 1].hist(df["Total_Energy"], bins=15, edgecolor="black")
            axes[1, 1].set_title("Distribution of Total Energy")
            axes[1, 1].set_xlabel("Energy (MW)")
            axes[1, 1].set_ylabel("Number of States")

            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

            # =========================
            # FIGURE 2: STATE ANALYSIS
            # =========================
            fig2, axes2 = plt.subplots(1, 2, figsize=(18, 7))
            fig2.suptitle(
                "📍 State-wise Energy Analysis", fontsize=16, fontweight="bold"
            )

            # Bottom 10
            bottom10 = df.nsmallest(10, "Total_Energy")
            axes2[0].barh(bottom10["State"], bottom10["Total_Energy"])
            axes2[0].set_title("Bottom 10 States")
            axes2[0].set_xlabel("Generation (MW)")

            # Full Ranking
            df_sorted = df.sort_values("Total_Energy")
            axes2[1].barh(df_sorted["State"], df_sorted["Total_Energy"])
            axes2[1].set_title("All States Ranking")
            axes2[1].set_xlabel("Generation (MW)")

            plt.tight_layout(rect=[0, 0, 1, 0.92])
            plt.show()

            # =========================
            # FIGURE 3: CORRELATION
            # =========================
            numeric_df = df.select_dtypes(include=np.number)

            if len(numeric_df.columns) > 1:
                plt.figure(figsize=(12, 8))
                sns.heatmap(
                    numeric_df.corr(),
                    annot=True,
                    cmap="coolwarm",
                    linewidths=0.5,
                    fmt=".2f",
                )
                plt.title("🔗 Correlation Between Energy Sources", fontsize=14)
                plt.tight_layout()
                plt.show()

            print("✅ All premium visualizations generated!")

        except Exception as e:
            print("❌ Visualization error:", e)

    # =========================
    # RUN PIPELINE
    # =========================
    def run(self):
        if self.load_data():
            if self.clean_data():
                self.analyze_data()
                self.visualize_data()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    analyzer = EnergyDataAnalyzer()
    analyzer.run()
