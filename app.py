import io
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIG & STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Size Gap, Stock Cover & Salesman Tracker | FC Rekabganj (7980)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.80rem; color: #475569; font-weight: 600; }
    div[data-testid="stMetricValue"] { font-size: 1.45rem; color: #0f172a; font-weight: 700; }
    .reading-box {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 14px 18px;
        border-radius: 6px;
        font-size: 0.92rem;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# CONSTANTS & HELPERS
# ---------------------------------------------------------
EXCLUDED_CATEGORIES = {
    "consumables",
    "free sample category",
    "marketing collaterals",
}

EXCLUDED_SUBCATEGORIES = {
    "carry bag consumables",
    "giftwrap consumables",
    "hanger consumables",
    "mannequin consumables",
    "pvc gift card consumables",
    "sr consumables",
    "store consumables",
    "free samples",
    "marketing collaterals",
}

AGE_ORDER = [
    "0-3M",
    "3-6M",
    "6-9M",
    "9-12M",
    "12-18M",
    "18-24M",
    "2-3Y",
    "3-4Y",
    "4-5Y",
    "5-6Y",
    "6-8Y",
    "8-10Y",
    "10+Y",
    "Free Size / Other",
]


def format_rs(val: float) -> str:
    if pd.isna(val) or val == 0:
        return "Rs. 0"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}Rs. {abs_val / 1e7:.2f} Cr"
    elif abs_val >= 1e5:
        return f"{sign}Rs. {abs_val / 1e5:.2f} L"
    elif abs_val >= 1e3:
        return f"{sign}Rs. {abs_val / 1e3:.1f} K"
    return f"{sign}Rs. {abs_val:,.0f}"


def standardize_age(raw_size) -> str:
    if pd.isna(raw_size):
        return "Free Size / Other"
    s = str(raw_size).strip().upper()
    s_clean = re.sub(r"\s+", "", s)

    if any(x in s_clean for x in ["101-", "45Y", "FREE", "NAN", "NONE", "OS", "ONESIZE"]):
        return "Free Size / Other"

    m = re.match(r"^(\d+)-(\d+)([MY])$", s_clean)
    if m:
        low, high, unit = int(m.group(1)), int(m.group(2)), m.group(3)
        if unit == "M":
            if high <= 3:
                return "0-3M"
            elif high <= 6:
                return "3-6M"
            elif high <= 9:
                return "6-9M"
            elif high <= 12:
                return "9-12M"
            elif high <= 18:
                return "12-18M"
            elif high <= 24:
                return "18-24M"
            elif high <= 36:
                return "2-3Y"
            else:
                return "3-4Y"
        elif unit == "Y":
            if low == 0 and high <= 1:
                return "9-12M"
            elif low == 0 and high <= 2:
                return "18-24M"
            elif high <= 3:
                return "2-3Y"
            elif high <= 4:
                return "3-4Y"
            elif high <= 5:
                return "4-5Y"
            elif high <= 6:
                return "5-6Y"
            elif high <= 8:
                return "6-8Y"
            elif high <= 10:
                return "8-10Y"
            elif high <= 16:
                return "10+Y"
            else:
                return "Free Size / Other"

    return "Free Size / Other"


def find_col(df: pd.DataFrame, candidates: list[str], default=None):
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower().strip() in cols_lower:
            return cols_lower[cand.lower().strip()]
    return default


def parse_dates_safe(series: pd.Series) -> pd.Series:
    """Parse ISO (YYYY-MM-DD) dates cleanly while supporting DD-MM-YYYY / DD/MM/YYYY formats."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    s_str = series.astype(str).str.strip()
    iso_mask = s_str.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
    res = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso_mask.any():
        res.loc[iso_mask] = pd.to_datetime(s_str.loc[iso_mask], errors="coerce")
    if (~iso_mask).any():
        res.loc[~iso_mask] = pd.to_datetime(s_str.loc[~iso_mask], errors="coerce", dayfirst=True)
    return res


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


@st.cache_data(show_spinner=False)
def generate_sample_data():
    """Fallback sample dataset including Salesman & BillDate so all tabs work immediately."""
    np.random.seed(42)
    stores = ["Ayodhya Rekabganj"]
    categories = [
        ("Clothes & Shoes", "Sweat Shirts & Jackets", "Babyhug"),
        ("Clothes & Shoes", "Sets & Suits", "Babyhug"),
        ("Clothes & Shoes", "Thermal Wear", "Pine Kids"),
        ("Clothes & Shoes", "Footwear", "Cute Walk"),
        ("Clothes & Shoes", "T-shirts", "Babyoye"),
        ("Feeding & Nursing", "Feeding Bottles & Teats", "Philips Avent"),
        ("Feeding & Nursing", "Sippers & Cups", "Babyhug"),
        ("Diapering", "Baby Diapers", "Pampers"),
        ("Diapering", "Baby Wipes", "Babyhug"),
        ("Health & Safety", "Cleansers & Detergents", "Babyhug"),
        ("Toys & Gaming", "Soft Toys", "Funskool"),
        ("Baby Gear", "Baby Strollers & Prams", "R for Rabbit"),
    ]
    sizes = [
        "0 - 3 M",
        "3 - 6 M",
        "6 - 9 M",
        "9 - 12 M",
        "12 - 18 M",
        "18 - 24 M",
        "2 - 3 Y",
        "3 - 4 Y",
        "4 - 5 Y",
        "5 - 6 Y",
    ]
    genders = ["Boys", "Girls", "Unisex"]
    staff_members = ["Amit Shukla", "Akanksha", "Kajal", "Rekha", "Vipin", "Priti"]
    dates = pd.date_range(start="2026-09-15", end="2026-12-14", freq="D")

    stock_rows = []
    sales_rows = []

    for i in range(250):
        cat, subcat, brand = categories[i % len(categories)]
        size = sizes[i % len(sizes)] if cat == "Clothes & Shoes" else "Free Size"
        gender = genders[i % len(genders)] if cat == "Clothes & Shoes" else "Unisex"
        prod = f"{brand} {subcat} Style-{100+i}"
        mrp = int(np.random.choice([299, 499, 699, 899, 1199, 1499, 2499]))
        soh = int(np.random.choice([0, 0, 2, 4, 8, 12, 18, 25]))
        age_days = int(np.random.choice([25, 55, 85, 130, 210, 260]))

        stock_rows.append(
            {
                "City": stores[0],
                "ProductName": prod,
                "CategoryName": cat,
                "SubCategoryName": subcat,
                "BrandName": brand,
                "MRP": mrp,
                "AvailableQuantity": soh,
                "TotalMRP": soh * mrp,
                "AFS Size": size,
                "Gender": gender,
                "ProductAge": age_days,
            }
        )

        # Generate sample bills across 90 days
        for _ in range(np.random.randint(1, 5)):
            dt = pd.Timestamp(np.random.choice(dates))
            qty = int(np.random.choice([1, 1, 2, 3]))
            sales_rows.append(
                {
                    "BillDate": dt.strftime("%Y-%m-%d"),
                    "Month": dt.strftime("%b-%Y"),
                    "City": stores[0],
                    "Salesman": staff_members[i % len(staff_members)],
                    "ProductName": prod,
                    "CategoryName": cat,
                    "SubCategoryName": subcat,
                    "BrandName": brand,
                    "MRP": mrp,
                    "Qty": qty,
                    "AFS Size": size,
                    "Gender": gender,
                }
            )

    return pd.DataFrame(stock_rows), pd.DataFrame(sales_rows)


def normalize_stock_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    c_store = find_col(df, ["City", "Store", "StoreName", "Location"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["MRP", "UnitMRP", "Price"])
    c_soh = find_col(df, ["AvailableQuantity", "SOH", "StockQty", "Qty", "Quantity"])
    c_tot_mrp = find_col(df, ["TotalMRP", "StockValue", "TotalValue"])
    c_size = find_col(df, ["AFS Size", "AFSSize", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])
    c_age_days = find_col(df, ["ProductAge", "Ageing", "StockAge", "Days"])

    out = pd.DataFrame()
    out["Store"] = df[c_store].fillna("Main Store").astype(str).str.strip() if c_store else "Main Store"
    out["Product"] = df[c_prod].fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = df[c_cat].fillna("Uncategorized").astype(str).str.strip() if c_cat else "Uncategorized"
    out["SubCategory"] = df[c_subcat].fillna("General").astype(str).str.strip() if c_subcat else "General"
    out["Brand"] = df[c_brand].fillna("Generic").astype(str).str.strip() if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(df[c_mrp], errors="coerce").fillna(0) if c_mrp else 0
    out["SOH"] = pd.to_numeric(df[c_soh], errors="coerce").fillna(0) if c_soh else 0

    if c_tot_mrp:
        out["StockMRP"] = pd.to_numeric(df[c_tot_mrp], errors="coerce").fillna(out["SOH"] * out["MRP"])
    else:
        out["StockMRP"] = out["SOH"] * out["MRP"]

    out["RawSize"] = df[c_size].fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = df[c_gender].fillna("Unisex").astype(str).str.strip() if c_gender else "Unisex"
    out["AgeDays"] = pd.to_numeric(df[c_age_days], errors="coerce").fillna(0) if c_age_days else 0

    mask_valid = (~out["Category"].str.lower().isin(EXCLUDED_CATEGORIES)) & (
        ~out["SubCategory"].str.lower().isin(EXCLUDED_SUBCATEGORIES)
    )
    return out[mask_valid].copy()


def normalize_sales_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    c_date = find_col(df, ["BillDate", "Bill Date", "Date", "InvoiceDate", "TransactionDate", "SaleDate"])
    c_month = find_col(df, ["Month", "SalesMonth", "Period"])
    c_store = find_col(df, ["City", "Store", "StoreName", "Location"])
    c_staff = find_col(
        df,
        [
            "Salesman",
            "SalesMan",
            "SalesmanName",
            "SalesPerson",
            "Sales Person",
            "Staff",
            "StaffName",
            "Employee",
            "EmployeeName",
            "Attendant",
            "Cashier",
            "BilledBy",
            "User",
        ],
    )
    c_bill_no = find_col(df, ["BillNo", "Bill No", "InvoiceNo", "Invoice No", "ReceiptNo", "VoucherNo"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["MRP", "UnitMRP", "Price"])
    c_qty = find_col(df, ["Qty", "SalesQty", "NetQty", "Quantity", "SoldQty"])
    c_val = find_col(df, ["NetSalesValue", "NetAmount", "TotalMRP", "SalesValue", "Amount", "NetSale"])
    c_size = find_col(df, ["AFS Size", "AFSSize", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])

    out = pd.DataFrame()
    if c_date:
        out["BillDate"] = parse_dates_safe(df[c_date])
    else:
        out["BillDate"] = pd.NaT

    if c_month:
        out["Month"] = df[c_month].fillna("Period").astype(str).str.strip()
    elif c_date:
        out["Month"] = out["BillDate"].dt.strftime("%Y-%m").fillna("Period")
    else:
        out["Month"] = "Period"

    out["Store"] = df[c_store].fillna("Main Store").astype(str).str.strip() if c_store else "Main Store"
    out["Salesman"] = df[c_staff].fillna("Unassigned").astype(str).str.strip() if c_staff else "Unassigned"
    out["BillNo"] = df[c_bill_no].fillna("").astype(str).str.strip() if c_bill_no else ""
    out["Product"] = df[c_prod].fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = df[c_cat].fillna("Uncategorized").astype(str).str.strip() if c_cat else "Uncategorized"
    out["SubCategory"] = df[c_subcat].fillna("General").astype(str).str.strip() if c_subcat else "General"
    out["Brand"] = df[c_brand].fillna("Generic").astype(str).str.strip() if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(df[c_mrp], errors="coerce").fillna(0) if c_mrp else 0
    out["SalesQty"] = pd.to_numeric(df[c_qty], errors="coerce").fillna(0) if c_qty else 0

    if c_val:
        out["SalesMRP"] = pd.to_numeric(df[c_val], errors="coerce").fillna(out["SalesQty"] * out["MRP"])
    else:
        out["SalesMRP"] = out["SalesQty"] * out["MRP"]

    out["RawSize"] = df[c_size].fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = df[c_gender].fillna("Unisex").astype(str).str.strip() if c_gender else "Unisex"

    mask_valid = (~out["Category"].str.lower().isin(EXCLUDED_CATEGORIES)) & (
        ~out["SubCategory"].str.lower().isin(EXCLUDED_SUBCATEGORIES)
    )
    return out[mask_valid].copy()


# ---------------------------------------------------------
# HEADER & DATA UPLOAD SECTION
# ---------------------------------------------------------
st.title("📊 Size Gap, Stock Cover & Salesman Dashboard")
st.caption(
    "Merchandise only (consumables, carry bags, hangers & free samples automatically excluded). Upload CSV/Excel files below to refresh all metrics."
)

with st.expander("📂 Data Files & Cover Rules (Click to Upload Stock & Sales Reports)", expanded=True):
    u1, u2, u3 = st.columns([1.3, 1.3, 1])
    with u1:
        stock_file = st.file_uploader(
            "1. Stock Report (SOH - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Needs City/Store, ProductName, CategoryName, SubCategoryName, BrandName, MRP, AvailableQuantity/SOH, AFS Size, Gender, ProductAge",
        )
    with u2:
        sales_file = st.file_uploader(
            "2. Sales Report (with Salesman & BillDate - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Needs BillDate/Date, Month, City/Store, Salesman/Staff, ProductName, CategoryName, SubCategoryName, BrandName, MRP, Qty, AFS Size, Gender",
        )
    with u3:
        st.markdown("**Target Stock Cover (Months)**")
        apparel_target = st.number_input("Clothes & Shoes Target (Mo)", min_value=0.5, max_value=12.0, value=4.0, step=0.5)
        non_apparel_target = st.number_input("Non-Apparel Target (Mo)", min_value=0.5, max_value=12.0, value=2.5, step=0.5)
        sales_months_divisor = st.number_input("Sales Period (Months)", min_value=1.0, max_value=12.0, value=3.0, step=1.0)

if stock_file is not None and sales_file is not None:
    raw_stock = read_uploaded_file(stock_file)
    raw_sales = read_uploaded_file(sales_file)
    data_source_label = f"Uploaded: `{stock_file.name}` & `{sales_file.name}`"
elif stock_file is not None and sales_file is None:
    raw_stock = read_uploaded_file(stock_file)
    _, raw_sales = generate_sample_data()
    st.warning("Stock file uploaded. Please also upload the Sales Report CSV/Excel for live sales & salesman tracking.")
    data_source_label = f"Stock: `{stock_file.name}` | Sales: Sample"
elif stock_file is None and sales_file is not None:
    raw_stock, _ = generate_sample_data()
    raw_sales = read_uploaded_file(sales_file)
    st.info("Sales file uploaded (Salesman tab is now using your live data). Upload Stock Report for live SOH.")
    data_source_label = f"Stock: Sample | Sales: `{sales_file.name}`"
else:
    raw_stock, raw_sales = generate_sample_data()
    data_source_label = "Pre-loaded Sample Data (Upload your CSV/Excel files above to analyze live store stock & staff sales)"

stock_df = normalize_stock_df(raw_stock)
sales_df = normalize_sales_df(raw_sales)

st.info(f"Active Dataset: {data_source_label}")

# ---------------------------------------------------------
# GLOBAL FILTERS BAR
# ---------------------------------------------------------
all_stores = sorted(set(stock_df["Store"]).union(set(sales_df["Store"])))
all_cats = sorted(set(stock_df["Category"]).union(set(sales_df["Category"])))

f1, f2, f3, f4, f5, f6 = st.columns(6)
with f1:
    sel_stores = st.multiselect("STORE", all_stores, default=all_stores)
with f2:
    sel_cats = st.multiselect("CATEGORY", all_cats, default=[])

sub_pool = set(stock_df[stock_df["Category"].isin(sel_cats) if sel_cats else slice(None)]["SubCategory"]).union(
    set(sales_df[sales_df["Category"].isin(sel_cats) if sel_cats else slice(None)]["SubCategory"])
)
with f3:
    sel_subcats = st.multiselect("SUB-CATEGORY", sorted(sub_pool), default=[])

with f4:
    all_genders = sorted(set(stock_df["Gender"]).union(set(sales_df["Gender"])))
    sel_genders = st.multiselect("GENDER", all_genders, default=[])

with f5:
    all_brands = sorted(set(stock_df["Brand"]).union(set(sales_df["Brand"])))
    sel_brands = st.multiselect("BRAND", all_brands, default=[])

with f6:
    avail_ages = [a for a in AGE_ORDER if a in set(stock_df["AgeGroup"]).union(set(sales_df["AgeGroup"]))]
    sel_ages = st.multiselect("AGE / SIZE", avail_ages, default=[])


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    res = df.copy()
    if sel_stores:
        res = res[res["Store"].isin(sel_stores)]
    if sel_cats:
        res = res[res["Category"].isin(sel_cats)]
    if sel_subcats:
        res = res[res["SubCategory"].isin(sel_subcats)]
    if sel_genders:
        res = res[res["Gender"].isin(sel_genders)]
    if sel_brands:
        res = res[res["Brand"].isin(sel_brands)]
    if sel_ages:
        res = res[res["AgeGroup"].isin(sel_ages)]
    return res


f_stock = apply_filters(stock_df)
f_sales = apply_filters(sales_df)

# Precompute 180+ days ageing columns (vectorized for fast groupby)
f_stock["Old180Units"] = np.where(f_stock["AgeDays"] >= 180, f_stock["SOH"], 0)
f_stock["Old180MRP"] = np.where(f_stock["AgeDays"] >= 180, f_stock["StockMRP"], 0)

# ---------------------------------------------------------
# CORE MERGED LINE-LEVEL ENGINE
# ---------------------------------------------------------
GROUP_KEYS = ["Store", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender"]

stk_grp = (
    f_stock.groupby(GROUP_KEYS, as_index=False)
    .agg(
        SOH=("SOH", "sum"),
        StockMRP=("StockMRP", "sum"),
        AvgMRP=("MRP", "mean"),
        MaxAgeDays=("AgeDays", "max"),
        Old180Units=("Old180Units", "sum"),
        Old180MRP=("Old180MRP", "sum"),
    )
)

sls_grp = (
    f_sales.groupby(GROUP_KEYS, as_index=False)
    .agg(
        SalesQty=("SalesQty", "sum"),
        SalesMRP=("SalesMRP", "sum"),
        SaleUnitMRP=("MRP", "mean"),
    )
)

merged = pd.merge(stk_grp, sls_grp, on=GROUP_KEYS, how="outer").fillna(0)
merged["UnitMRP"] = np.where(merged["AvgMRP"] > 0, merged["AvgMRP"], merged["SaleUnitMRP"])
merged["MonthlyRunRate"] = merged["SalesQty"] / max(sales_months_divisor, 1.0)
merged["TargetMonths"] = np.where(
    merged["Category"].str.lower() == "clothes & shoes", apparel_target, non_apparel_target
)
merged["TargetUnits"] = np.ceil(merged["MonthlyRunRate"] * merged["TargetMonths"])

merged["CoverMonths"] = np.where(
    merged["MonthlyRunRate"] > 0,
    merged["SOH"] / merged["MonthlyRunRate"],
    np.where(merged["SOH"] > 0, 999.0, 0.0),
)

merged["ExcessUnits"] = np.maximum(0, merged["SOH"] - merged["TargetUnits"])
merged["ExcessMRP"] = merged["ExcessUnits"] * merged["UnitMRP"]

merged["ShortageUnits"] = np.maximum(0, merged["TargetUnits"] - merged["SOH"])
merged["ShortageMRP"] = merged["ShortageUnits"] * merged["UnitMRP"]


def classify_status(row):
    if row["MonthlyRunRate"] == 0 and row["SOH"] > 0:
        return "No Sales"
    if row["SOH"] == 0 and row["MonthlyRunRate"] > 0:
        return "Stockout (0 SOH)"
    if row["CoverMonths"] < 1.0:
        return "Low (<1 mo)"
    if row["CoverMonths"] < row["TargetMonths"]:
        return "Below Target"
    if row["CoverMonths"] <= row["TargetMonths"] * 1.5:
        return "Covered"
    return "Overstock"


merged["Status"] = (
    merged.apply(classify_status, axis=1) if not merged.empty else pd.Series(dtype="object")
)

# ---------------------------------------------------------
# TOP KPI CARDS (8 METRICS)
# ---------------------------------------------------------
tot_soh = merged["SOH"].sum()
tot_soh_mrp = merged["StockMRP"].sum()
tot_sales_qty = merged["SalesQty"].sum()
tot_sales_mrp = merged["SalesMRP"].sum()
avg_monthly_units = tot_sales_qty / max(sales_months_divisor, 1.0)
overall_cover = (tot_soh / avg_monthly_units) if avg_monthly_units > 0 else 0.0
weighted_target = (
    (merged["TargetUnits"].sum() / avg_monthly_units) if avg_monthly_units > 0 else non_apparel_target
)

excess_units = merged["ExcessUnits"].sum()
excess_mrp = merged["ExcessMRP"].sum()
excess_pct = (excess_units / tot_soh * 100) if tot_soh > 0 else 0.0

shortage_units = merged["ShortageUnits"].sum()
shortage_mrp = merged["ShortageMRP"].sum()

stockout_lines = int(((merged["SalesQty"] > 0) & (merged["SOH"] == 0)).sum())
no_sales_units = merged.loc[merged["SalesQty"] == 0, "SOH"].sum()
no_sales_mrp = merged.loc[merged["SalesQty"] == 0, "StockMRP"].sum()
old_180_units = merged["Old180Units"].sum()

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("STOCK ON HAND", f"{tot_soh:,.0f} units", f"{format_rs(tot_soh_mrp)} at MRP")
r1c2.metric("NET SALES (PERIOD)", f"{tot_sales_qty:,.0f} units", f"{format_rs(tot_sales_mrp)} at MRP")
r1c3.metric("AVG MONTHLY SALES", f"{avg_monthly_units:,.0f} units", f"Based on {int(sales_months_divisor)}-mo avg")
r1c4.metric(
    "STOCK COVER",
    f"{overall_cover:.1f} months",
    f"Weighted target: {weighted_target:.1f} mo",
)

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("EXCESS OVER TARGET", f"{excess_units:,.0f} units", f"{format_rs(excess_mrp)} · {excess_pct:.0f}% of stock")
r2c2.metric("SHORTAGE VS TARGET", f"{shortage_units:,.0f} units", f"{format_rs(shortage_mrp)} to buy/transfer in")
r2c3.metric("STOCKOUTS", f"{stockout_lines:,} lines", "Sold in period, 0 SOH now")
r2c4.metric("NO-SALES STOCK", f"{no_sales_units:,.0f} units", f"{format_rs(no_sales_mrp)} · {old_180_units:,.0f}u >180d")

st.divider()

# ---------------------------------------------------------
# TABS (INCLUDING NEW SALESMAN TAB)
# ---------------------------------------------------------
tab_ov, tab_staff, tab_size, tab_cat, tab_age, tab_act, tab_exp = st.tabs(
    [
        "Overview",
        "Salesman Performance",
        "Size & Age Gap",
        "Category & Sub-Category",
        "Ageing & ABC",
        "Actions (Reorder / Excess)",
        "Export & Email Report",
    ]
)

# ================= TAB 1: OVERVIEW =================
with tab_ov:
    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        st.subheader("Stock cover by category")
        cat_summary = (
            merged.groupby("Category", as_index=False)
            .agg(
                SOH=("SOH", "sum"),
                MonthlySales=("MonthlyRunRate", "sum"),
                TargetMonths=("TargetMonths", "first"),
            )
        )
        cat_summary = cat_summary[cat_summary["SOH"] > 0].copy()
        cat_summary["Cover"] = np.where(
            cat_summary["MonthlySales"] > 0,
            (cat_summary["SOH"] / cat_summary["MonthlySales"]).clip(upper=15.0),
            15.0,
        )
        cat_summary = cat_summary.sort_values("SOH", ascending=True).tail(12)

        def bar_color(r):
            if r["MonthlySales"] == 0:
                return "#64748b"
            if r["Cover"] < 1.0:
                return "#dc2626"
            if r["Cover"] < r["TargetMonths"]:
                return "#d97706"
            if r["Cover"] <= r["TargetMonths"] * 1.5:
                return "#16a34a"
            return "#3b82f6"

        if not cat_summary.empty:
            cat_summary["Color"] = cat_summary.apply(bar_color, axis=1)

            fig_cat = go.Figure(
                go.Bar(
                    x=cat_summary["Cover"],
                    y=cat_summary["Category"],
                    orientation="h",
                    marker_color=cat_summary["Color"],
                    text=cat_summary["Cover"].apply(lambda x: f"{x:.1f} mo"),
                    textposition="outside",
                )
            )
            fig_cat.add_vline(
                x=non_apparel_target,
                line_dash="dash",
                line_color="#475569",
                annotation_text=f"Non-App ({non_apparel_target}m)",
            )
            fig_cat.add_vline(
                x=apparel_target,
                line_dash="dot",
                line_color="#1d4ed8",
                annotation_text=f"Apparel ({apparel_target}m)",
            )
            fig_cat.update_layout(
                height=420,
                margin=dict(l=10, r=40, t=20, b=20),
                xaxis_title="Months of Cover (capped at 15m)",
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No stock data matches the current filters.")

    with col_right:
        st.subheader("Key readings")
        top_short_sizes = (
            merged.groupby("AgeGroup")["ShortageUnits"].sum().sort_values(ascending=False).head(3)
        )
        short_str = ", ".join([f"**{k}** ({int(v):,} units)" for k, v in top_short_sizes.items() if v > 0]) or "None"

        top_exc_sizes = (
            merged.groupby("AgeGroup")["ExcessUnits"].sum().sort_values(ascending=False).head(3)
        )
        exc_str = ", ".join([f"**{k}** ({int(v):,} units)" for k, v in top_exc_sizes.items() if v > 0]) or "None"

        top_short_cats = (
            merged.groupby("Category")["ShortageMRP"].sum().sort_values(ascending=False).head(3)
        )
        short_cat_str = ", ".join([f"**{k}** ({format_rs(v)})" for k, v in top_short_cats.items() if v > 0]) or "None"

        st.markdown(
            f"""
            <div class="reading-box">
            <ul>
                <li>Overall stock covers <b>{overall_cover:.1f} months</b> of sales against a weighted target of <b>{weighted_target:.1f} months</b>. Excess stands at <b>{excess_units:,.0f} units</b> ({format_rs(excess_mrp)}) vs shortage of <b>{shortage_units:,.0f} units</b> ({format_rs(shortage_mrp)}).</li>
                <li><b>Most short on age/size:</b> {short_str}.</li>
                <li><b>Most excess by age/size:</b> {exc_str}.</li>
                <li><b>Top categories needing replenishment:</b> {short_cat_str}.</li>
                <li><b>Dead / Slow Stock:</b> <b>{no_sales_units:,.0f} units</b> ({format_rs(no_sales_mrp)}) recorded zero sales in the period, including <b>{old_180_units:,.0f} units</b> aged over 180 days.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Where the stock sits")
        status_dist = merged.groupby("Status", as_index=False)["SOH"].sum()
        status_dist = status_dist[status_dist["SOH"] > 0]
        if not status_dist.empty:
            fig_pie = px.pie(
                status_dist,
                values="SOH",
                names="Status",
                hole=0.45,
                color="Status",
                color_discrete_map={
                    "Low (<1 mo)": "#dc2626",
                    "Below Target": "#d97706",
                    "Covered": "#16a34a",
                    "Overstock": "#3b82f6",
                    "No Sales": "#64748b",
                },
            )
            fig_pie.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

# ================= TAB 2: SALESMAN PERFORMANCE =================
with tab_staff:
    st.subheader("🧑‍💼 Salesman Performance & Category Contribution")

    staff_sales_df = f_sales.copy()
    has_valid_dates = staff_sales_df["BillDate"].notna().any()

    sc1, sc2, sc3 = st.columns([1.2, 1.2, 1.4])
    with sc1:
        staff_list = sorted(staff_sales_df["Salesman"].unique())
        selected_staff = st.selectbox(
            "🔍 Search / Select Salesman",
            options=["All Salesmen"] + staff_list,
            index=0,
        )
    with sc2:
        time_freq = st.radio(
            "📅 View Breakdown By",
            options=["Daily", "Weekly", "Monthly", "Quarterly"],
            horizontal=True,
        )
    with sc3:
        if has_valid_dates:
            min_d = staff_sales_df["BillDate"].min().date()
            max_d = staff_sales_df["BillDate"].max().date()
            date_range = st.date_input("Date Range Filter", value=(min_d, max_d), min_value=min_d, max_value=max_d)
            if isinstance(date_range, tuple) and len(date_range) == 2:
                staff_sales_df = staff_sales_df[
                    (staff_sales_df["BillDate"].dt.date >= date_range[0])
                    & (staff_sales_df["BillDate"].dt.date <= date_range[1])
                ]
        else:
            st.caption("Tip: Include a `BillDate` or `Date` column in your Sales file to unlock Daily/Weekly/Quarterly calendar breakdowns.")

    # Store-wide totals for contribution %
    store_period_val = staff_sales_df["SalesMRP"].sum()
    store_period_qty = staff_sales_df["SalesQty"].sum()

    # Overall Salesman Leaderboard Table
    staff_leaderboard = (
        staff_sales_df.groupby("Salesman", as_index=False)
        .agg(
            Sales_Value_Rs=("SalesMRP", "sum"),
            Units_Sold=("SalesQty", "sum"),
            Line_Items=("Product", "count"),
            Unique_Bills=("BillNo", lambda x: x[x != ""].nunique() if (x != "").any() else len(x)),
        )
        .sort_values("Sales_Value_Rs", ascending=False)
    )
    staff_leaderboard["Store_Share_%"] = np.where(
        store_period_val > 0, staff_leaderboard["Sales_Value_Rs"] / store_period_val * 100, 0.0
    )
    staff_leaderboard["Avg_Ticket_Rs"] = np.where(
        staff_leaderboard["Unique_Bills"] > 0,
        staff_leaderboard["Sales_Value_Rs"] / staff_leaderboard["Unique_Bills"],
        0.0,
    )

    if selected_staff != "All Salesmen":
        view_df = staff_sales_df[staff_sales_df["Salesman"] == selected_staff].copy()
        ind_val = view_df["SalesMRP"].sum()
        ind_qty = view_df["SalesQty"].sum()
        ind_share = (ind_val / store_period_val * 100) if store_period_val > 0 else 0.0
        ind_bills = (
            view_df["BillNo"][view_df["BillNo"] != ""].nunique()
            if (view_df["BillNo"] != "").any()
            else len(view_df)
        )
        ind_atv = (ind_val / ind_bills) if ind_bills > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{selected_staff} — TOTAL SALE", format_rs(ind_val), f"{ind_share:.1f}% of Store Sale")
        m2.metric("UNITS SOLD", f"{ind_qty:,.0f} units", f"{(ind_qty/store_period_qty*100) if store_period_qty>0 else 0:.1f}% of Store Units")
        m3.metric("BILLS / TRANSACTIONS", f"{ind_bills:,}", f"Avg Value: {format_rs(ind_atv)}")
        m4.metric(
            "ACTIVE CATEGORIES",
            f"{view_df['Category'].nunique()}",
            f"Top: {view_df.groupby('Category')['SalesMRP'].sum().idxmax() if not view_df.empty else 'N/A'}",
        )
    else:
        view_df = staff_sales_df.copy()

    # Time Period Grouping (Daily / Weekly / Monthly / Quarterly)
    if has_valid_dates and not view_df.empty:
        if time_freq == "Daily":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.strftime("%Y-%m-%d")
        elif time_freq == "Weekly":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.to_period("W").apply(lambda r: str(r.start_time.date()))
        elif time_freq == "Monthly":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.strftime("%Y-%m")
        else:  # Quarterly
            view_df["PeriodLabel"] = view_df["BillDate"].dt.to_period("Q").astype(str)
    else:
        view_df["PeriodLabel"] = view_df["Month"]

    ch_left, ch_right = st.columns([1.25, 1])

    with ch_left:
        st.markdown(f"**{time_freq} Sales Trend ({selected_staff})**")
        if selected_staff == "All Salesmen":
            trend_df = (
                view_df.groupby(["PeriodLabel", "Salesman"], as_index=False)
                .agg(Sales_Rs=("SalesMRP", "sum"), Units=("SalesQty", "sum"))
                .sort_values("PeriodLabel")
            )
            fig_trend = px.bar(
                trend_df,
                x="PeriodLabel",
                y="Sales_Rs",
                color="Salesman",
                barmode="stack",
                labels={"PeriodLabel": time_freq, "Sales_Rs": "Sales (Rs.)"},
            )
        else:
            trend_df = (
                view_df.groupby("PeriodLabel", as_index=False)
                .agg(Sales_Rs=("SalesMRP", "sum"), Units=("SalesQty", "sum"))
                .sort_values("PeriodLabel")
            )
            fig_trend = px.bar(
                trend_df,
                x="PeriodLabel",
                y="Sales_Rs",
                text_auto=".2s",
                labels={"PeriodLabel": time_freq, "Sales_Rs": "Sales (Rs.)"},
                color_discrete_sequence=["#2563eb"],
            )
        fig_trend.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_trend, use_container_width=True)

    with ch_right:
        st.markdown(f"**Category-Wise Contribution ({selected_staff})**")
        cat_contrib = (
            view_df.groupby("Category", as_index=False)
            .agg(Sales_Rs=("SalesMRP", "sum"), Units=("SalesQty", "sum"))
            .sort_values("Sales_Rs", ascending=False)
        )
        tot_cat_val = cat_contrib["Sales_Rs"].sum()
        cat_contrib["Contribution_%"] = np.where(
            tot_cat_val > 0, cat_contrib["Sales_Rs"] / tot_cat_val * 100, 0.0
        )

        if not cat_contrib.empty:
            fig_cat_staff = px.pie(
                cat_contrib,
                values="Sales_Rs",
                names="Category",
                hole=0.45,
            )
            fig_cat_staff.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_cat_staff, use_container_width=True)

    t_col1, t_col2 = st.columns([1.15, 1])
    with t_col1:
        st.markdown("**Salesman Overall Ranking**")
        st.dataframe(
            staff_leaderboard.style.format(
                {
                    "Sales_Value_Rs": "Rs. {:,.0f}",
                    "Units_Sold": "{:,.0f}",
                    "Line_Items": "{:,}",
                    "Unique_Bills": "{:,}",
                    "Store_Share_%": "{:.1f}%",
                    "Avg_Ticket_Rs": "Rs. {:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with t_col2:
        st.markdown(f"**Category Contribution Table ({selected_staff})**")
        st.dataframe(
            cat_contrib.style.format(
                {
                    "Sales_Rs": "Rs. {:,.0f}",
                    "Units": "{:,.0f}",
                    "Contribution_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 3: SIZE & AGE GAP =================
with tab_size:
    st.subheader("Age-Group & Gender Gap Matrix")
    age_tbl = (
        merged.groupby(["AgeGroup", "Gender"], as_index=False)
        .agg(
            SOH=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            PeriodSales=("SalesQty", "sum"),
            MonthlyRate=("MonthlyRunRate", "sum"),
            TargetUnits=("TargetUnits", "sum"),
            ShortageUnits=("ShortageUnits", "sum"),
            ShortageMRP=("ShortageMRP", "sum"),
            ExcessUnits=("ExcessUnits", "sum"),
            ExcessMRP=("ExcessMRP", "sum"),
        )
    )
    age_tbl["AgeRank"] = age_tbl["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
    age_tbl = age_tbl.sort_values(["AgeRank", "Gender"]).drop(columns=["AgeRank"])

    age_only = (
        age_tbl.groupby("AgeGroup", as_index=False)
        .agg(
            SOH=("SOH", "sum"),
            TargetUnits=("TargetUnits", "sum"),
            ShortageUnits=("ShortageUnits", "sum"),
            ExcessUnits=("ExcessUnits", "sum"),
        )
    )
    age_only["AgeRank"] = age_only["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
    age_only = age_only.sort_values("AgeRank")

    fig_age = go.Figure()
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["SOH"], name="Current SOH", marker_color="#2563eb"))
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["TargetUnits"], name="Target Stock", marker_color="#16a34a"))
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["ShortageUnits"], name="Shortage Gap", marker_color="#dc2626"))
    fig_age.update_layout(barmode="group", height=360, xaxis_title="Standardized Age Group", yaxis_title="Units")
    st.plotly_chart(fig_age, use_container_width=True)

    st.dataframe(
        age_tbl.style.format(
            {
                "SOH": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "PeriodSales": "{:,.0f}",
                "MonthlyRate": "{:,.1f}",
                "TargetUnits": "{:,.0f}",
                "ShortageUnits": "{:,.0f}",
                "ShortageMRP": "Rs. {:,.0f}",
                "ExcessUnits": "{:,.0f}",
                "ExcessMRP": "Rs. {:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 4: CATEGORY & SUB-CATEGORY =================
with tab_cat:
    st.subheader("Category & Sub-Category Performance Drill-Down")
    cat_sub = (
        merged.groupby(["Category", "SubCategory"], as_index=False)
        .agg(
            SOH=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            SalesQty=("SalesQty", "sum"),
            SalesMRP=("SalesMRP", "sum"),
            MonthlyRate=("MonthlyRunRate", "sum"),
            TargetUnits=("TargetUnits", "sum"),
            ShortageUnits=("ShortageUnits", "sum"),
            ShortageMRP=("ShortageMRP", "sum"),
            ExcessUnits=("ExcessUnits", "sum"),
            ExcessMRP=("ExcessMRP", "sum"),
        )
    )
    cat_sub["CoverMonths"] = np.where(cat_sub["MonthlyRate"] > 0, cat_sub["SOH"] / cat_sub["MonthlyRate"], 0.0)
    cat_sub = cat_sub.sort_values("ShortageMRP", ascending=False)

    st.dataframe(
        cat_sub.style.format(
            {
                "SOH": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "SalesQty": "{:,.0f}",
                "SalesMRP": "Rs. {:,.0f}",
                "MonthlyRate": "{:,.1f}",
                "CoverMonths": "{:.1f}",
                "TargetUnits": "{:,.0f}",
                "ShortageUnits": "{:,.0f}",
                "ShortageMRP": "Rs. {:,.0f}",
                "ExcessUnits": "{:,.0f}",
                "ExcessMRP": "Rs. {:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 5: AGEING & ABC =================
with tab_age:
    st.subheader("Inventory Ageing Buckets & ABC Revenue Classification")

    def age_bucket(days):
        if days <= 30:
            return "0-30 Days"
        elif days <= 60:
            return "31-60 Days"
        elif days <= 90:
            return "61-90 Days"
        elif days <= 180:
            return "91-180 Days"
        return "180+ Days"

    f_stock_age = f_stock.copy()
    f_stock_age["AgeBucket"] = f_stock_age["AgeDays"].apply(age_bucket)
    bucket_order = ["0-30 Days", "31-60 Days", "61-90 Days", "91-180 Days", "180+ Days"]
    age_b_df = (
        f_stock_age.groupby("AgeBucket", as_index=False)
        .agg(SOH=("SOH", "sum"), StockMRP=("StockMRP", "sum"))
    )
    age_b_df["Rank"] = age_b_df["AgeBucket"].apply(lambda x: bucket_order.index(x))
    age_b_df = age_b_df.sort_values("Rank").drop(columns=["Rank"])

    c_a1, c_a2 = st.columns(2)
    with c_a1:
        fig_b = px.bar(age_b_df, x="AgeBucket", y="SOH", text_auto=True, title="Stock Units by Ageing Bucket", color="AgeBucket")
        st.plotly_chart(fig_b, use_container_width=True)
    with c_a2:
        st.markdown("**Ageing Summary Table**")
        st.dataframe(
            age_b_df.style.format({"SOH": "{:,.0f}", "StockMRP": "Rs. {:,.0f}"}),
            use_container_width=True,
            hide_index=True,
        )

    prod_abc = (
        merged.groupby(["Category", "SubCategory", "Brand", "Product"], as_index=False)
        .agg(SalesMRP=("SalesMRP", "sum"), SalesQty=("SalesQty", "sum"), SOH=("SOH", "sum"), StockMRP=("StockMRP", "sum"))
        .sort_values("SalesMRP", ascending=False)
    )
    total_rev = prod_abc["SalesMRP"].sum()
    if total_rev > 0:
        prod_abc["CumRevPct"] = prod_abc["SalesMRP"].cumsum() / total_rev * 100
        prod_abc["ABC_Class"] = np.where(
            prod_abc["SalesMRP"] == 0,
            "No Sales",
            np.where(
                prod_abc["CumRevPct"] <= 70,
                "A (Top 70% Rev)",
                np.where(prod_abc["CumRevPct"] <= 90, "B (Next 20%)", "C (Bottom 10%)"),
            ),
        )
    else:
        prod_abc["ABC_Class"] = "No Sales"

    abc_summary = prod_abc.groupby("ABC_Class", as_index=False).agg(
        SKUs=("Product", "count"), SalesMRP=("SalesMRP", "sum"), SOH=("SOH", "sum"), StockMRP=("StockMRP", "sum")
    )
    st.markdown("**ABC Classification Breakdown**")
    st.dataframe(
        abc_summary.style.format({"SKUs": "{:,}", "SalesMRP": "Rs. {:,.0f}", "SOH": "{:,.0f}", "StockMRP": "Rs. {:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 6: ACTIONS =================
with tab_act:
    c_act1, c_act2 = st.columns(2)
    with c_act1:
        st.subheader("🚨 Priority Replenishment / Indent List")
        reorder_df = merged[merged["ShortageUnits"] > 0].sort_values(["ShortageMRP", "MonthlyRunRate"], ascending=False)[
            ["Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "MonthlyRunRate", "TargetUnits", "ShortageUnits", "ShortageMRP"]
        ]
        st.dataframe(reorder_df.head(100), use_container_width=True, hide_index=True)

    with c_act2:
        st.subheader("📦 Overstock & 180+ Days Liquidation List")
        excess_df = merged[(merged["ExcessUnits"] > 0) | (merged["Old180Units"] > 0)].sort_values(
            ["Old180MRP", "ExcessMRP"], ascending=False
        )[["Category", "SubCategory", "Brand", "Product", "AgeGroup", "SOH", "Old180Units", "ExcessUnits", "ExcessMRP"]]
        st.dataframe(excess_df.head(100), use_container_width=True, hide_index=True)

# ================= TAB 7: EXPORT & EMAIL =================
with tab_exp:
    st.subheader("📥 Download Multi-Sheet Excel Report")

    staff_cat_export = (
        f_sales.groupby(["Salesman", "Category"], as_index=False)
        .agg(Sales_Value_Rs=("SalesMRP", "sum"), Units_Sold=("SalesQty", "sum"))
        .sort_values(["Salesman", "Sales_Value_Rs"], ascending=[True, False])
    )

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        summary_sheet = pd.DataFrame(
            {
                "Metric": [
                    "Stock on Hand (Units)",
                    "Stock on Hand (MRP in Rs.)",
                    "Period Net Sales (Units)",
                    "Period Net Sales (MRP in Rs.)",
                    "Avg Monthly Sales (Units)",
                    "Current Stock Cover (Months)",
                    "Weighted Target Cover (Months)",
                    "Excess Over Target (Units)",
                    "Excess Over Target (MRP in Rs.)",
                    "Shortage vs Target (Units)",
                    "Shortage vs Target (MRP in Rs.)",
                    "Stockout Store-Size Lines",
                    "No-Sales Stock (Units)",
                    "180+ Days Aged Stock (Units)",
                ],
                "Value": [
                    tot_soh,
                    tot_soh_mrp,
                    tot_sales_qty,
                    tot_sales_mrp,
                    round(avg_monthly_units, 1),
                    round(overall_cover, 2),
                    round(weighted_target, 2),
                    excess_units,
                    excess_mrp,
                    shortage_units,
                    shortage_mrp,
                    stockout_lines,
                    no_sales_units,
                    old_180_units,
                ],
            }
        )
        summary_sheet.to_excel(writer, sheet_name="Executive_Summary", index=False)
        staff_leaderboard.to_excel(writer, sheet_name="Salesman_Summary", index=False)
        staff_cat_export.to_excel(writer, sheet_name="Salesman_Category_Split", index=False)
        cat_sub.to_excel(writer, sheet_name="Category_SubCategory_Gap", index=False)
        age_tbl.to_excel(writer, sheet_name="Age_Gender_Gap", index=False)
        reorder_df.to_excel(writer, sheet_name="Priority_Replenishment", index=False)
        excess_df.to_excel(writer, sheet_name="Excess_and_180d_Ageing", index=False)

    st.download_button(
        label="⬇️ Download Complete Store & Salesman Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name="FC_Rekabganj_7980_Inventory_and_Salesman_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.subheader("✉️ Auto-Drafted Management Summary Email")
    store_label = ", ".join(sel_stores) if len(sel_stores) <= 2 else "FC Rekabganj, Ayodhya (7980)"
    email_text = f"""Subject: Stock Cover & Size Gap Review – {store_label}

Dear Sir,

Please find below the current inventory and stock cover summary for {store_label} based on our latest SOH and {int(sales_months_divisor)}-month sales run rate:

1. Overall Stock Position:
  - Total Stock on Hand: {tot_soh:,.0f} units ({format_rs(tot_soh_mrp)} at MRP)
  - Average Monthly Sales: {avg_monthly_units:,.0f} units/month
  - Current Stock Cover: {overall_cover:.1f} months (against weighted target of {weighted_target:.1f} months)

2. Stock Imbalance (Cut Sizes & Ageing):
  - Shortage vs Target: {shortage_units:,.0f} units ({format_rs(shortage_mrp)}) across {stockout_lines:,} active stocked-out lines.
  - Top Shortage Age Groups: {short_str.replace('**', '')}
  - Excess / Slow Stock: {excess_units:,.0f} units ({format_rs(excess_mrp)}), including {old_180_units:,.0f} units aged over 180 days with slow/no movement.

3. Immediate Support Requested:
  - Prioritizing replenishment/IST for core running sizes and stocked-out subcategories ({short_cat_str.replace('**', '')}).
  - Review/liquidation or IST approval for 180+ days aged stock to free up floor space.

Detailed category-wise, age-wise, salesman-wise, and SKU-level replenishment sheets are attached in the Excel report for your reference.

Regards,
Yash
Store Manager – FC Rekabganj, Ayodhya (7980)"""

    st.text_area("Copy-Paste Email Body", value=email_text, height=340)