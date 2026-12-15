import datetime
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
    page_title="Stock Gap, Stock Cover & Salesman Dashboard",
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
    div[data-testid="stMetricLabel"] { font-size: 0.78rem; color: #475569; font-weight: 600; }
    div[data-testid="stMetricValue"] { font-size: 1.40rem; color: #0f172a; font-weight: 700; }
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
NO_STORE_LABEL = "Default Store (Not in File)"

EXCLUDED_KEYWORDS = (
    "consumable",
    "carry bag",
    "giftwrap",
    "gift wrap",
    "hanger",
    "mannequin",
    "pvc gift card",
    "free sample",
    "store suppl",
    "marketing collateral",
)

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

BUCKET_ORDER = ["0-30 Days", "31-60 Days", "61-90 Days", "91-180 Days", "180+ Days"]


def is_excluded_merchandise(
    cat_series: pd.Series,
    subcat_series: pd.Series,
    prod_type_series: pd.Series | None = None,
) -> pd.Series:
    """Exclude non-merchandise items (carry bags, hangers, free samples, store supplies, consumables)."""
    pattern = "|".join(re.escape(k) for k in EXCLUDED_KEYWORDS)
    mask = (
        cat_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
        | subcat_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
    )
    if prod_type_series is not None:
        mask = mask | prod_type_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
    return mask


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


def pct_change_safe(ty: float, ly: float) -> float:
    if pd.isna(ly) or ly == 0:
        return 0.0 if (pd.isna(ty) or ty == 0) else 100.0
    return (ty - ly) / ly * 100.0


def standardize_age(raw_size) -> str:
    """Handle formats like '12M - 18M', '12 - 18 M', '0 - 0 M', '2 - 3 Y', 'Free Size'."""
    if pd.isna(raw_size):
        return "Free Size / Other"
    s = str(raw_size).strip().upper()
    s_clean = re.sub(r"\s+", "", s)

    if not s_clean or any(x in s_clean for x in ["0-0M", "0M-0M", "0-0Y", "101-", "45Y", "FREE", "NAN", "NONE", "OS", "ONESIZE", "-"]):
        # Only treat '-' alone as Free Size, not ranges like '12-18M'
        if s_clean == "-" or any(x in s_clean for x in ["0-0M", "0M-0M", "0-0Y", "101-", "45Y", "FREE", "NAN", "NONE", "OS", "ONESIZE"]):
            return "Free Size / Other"

    m = re.match(r"^(\d+)([MY])?-(\d+)([MY])$", s_clean)
    if m:
        low = int(m.group(1))
        low_unit = m.group(2)
        high = int(m.group(3))
        unit = m.group(4)

        if low == 0 and high == 0:
            return "Free Size / Other"

        # Convert mixed range like 6M-1Y to months
        if low_unit == "M" and unit == "Y":
            high_m = high * 12
            if high_m <= 12:
                return "9-12M"
            elif high_m <= 18:
                return "12-18M"
            elif high_m <= 24:
                return "18-24M"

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


def age_days_to_bucket(days: float) -> str:
    if pd.isna(days) or days <= 30:
        return "0-30 Days"
    elif days <= 60:
        return "31-60 Days"
    elif days <= 90:
        return "61-90 Days"
    elif days <= 180:
        return "91-180 Days"
    return "180+ Days"


def standardize_age_bucket(raw_val) -> tuple[str, float]:
    """Convert either numeric days (e.g. AgeInDays=369) or text bucket ('180+ Days') into (BucketLabel, ApproxDays)."""
    if pd.isna(raw_val):
        return "0-30 Days", 0.0
    num = pd.to_numeric(raw_val, errors="coerce")
    if pd.notna(num):
        return age_days_to_bucket(float(num)), float(num)
    s = str(raw_val).strip().lower()
    if any(k in s for k in ["180+", ">180", "> 180", "above 180", "181", "365", "old"]):
        return "180+ Days", 210.0
    if any(k in s for k in ["91", "120", "150", "90-180", "91-180"]):
        return "91-180 Days", 135.0
    if any(k in s for k in ["61", "60-90", "61-90"]):
        return "61-90 Days", 75.0
    if any(k in s for k in ["31", "30-60", "31-60"]):
        return "31-60 Days", 45.0
    return "0-30 Days", 15.0


def find_col(df: pd.DataFrame, candidates: list[str], default=None):
    cols_lower = {str(c).lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower().strip() in cols_lower:
            return cols_lower[cand.lower().strip()]
    return default


def get_col_series(df: pd.DataFrame, col_name) -> pd.Series:
    """Safely extract a single Series even if the uploaded CSV has duplicate column names."""
    s = df[col_name]
    if isinstance(s, pd.DataFrame):
        return s.iloc[:, 0]
    return s


def parse_dates_safe(series: pd.Series) -> pd.Series:
    """Parse both ISO (YYYY-MM-DD) and Indian DD-MM-YYYY / DD/MM/YYYY dates accurately."""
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
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding=enc)
            except UnicodeDecodeError:
                continue
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin1", errors="replace")
    return pd.read_excel(uploaded_file)


@st.cache_data(show_spinner=False)
def generate_sample_data():
    """Sample datasets matching exact POS export schemas."""
    np.random.seed(42)
    stores = ["Sample Store"]
    categories = [
        ("Clothes & Shoes", "Sweat Shirts & Jackets", "Babyhug"),
        ("Clothes & Shoes", "Pajamas & Sets", "Babyhug"),
        ("Clothes & Shoes", "Thermal Wear", "Pine Kids"),
        ("Clothes & Shoes", "Footwear", "Cute Walk"),
        ("Clothes & Shoes", "T-shirts", "Babyoye"),
        ("Feeding & Nursing", "Feeding Bottles & Teats", "Philips Avent"),
        ("Feeding & Nursing", "Sippers & Cups", "Babyhug"),
        ("Diapering", "Baby Diapers", "Pampers"),
        ("Diapering", "Baby Wipes", "Babyhug"),
        ("Health & Safety", "Cleansers & Detergents", "Babyhug"),
        ("Toys & Gaming", "Musical Toys", "Babyhug"),
        ("Baby Gear", "Baby Strollers & Prams", "R for Rabbit"),
    ]
    sizes_ty = ["0 - 3 M", "3 - 6 M", "6 - 9 M", "9 - 12 M", "12 - 18 M", "18 - 24 M", "2 - 3 Y", "3 - 4 Y", "4 - 5 Y", "5 - 6 Y"]
    sizes_sls = ["0M - 3M", "3M - 6M", "6M - 9M", "9M - 12M", "12M - 18M", "18M - 24M", "2Y - 3Y", "3Y - 4Y", "4Y - 5Y", "5Y - 6Y"]
    genders = ["Boys", "Girls", "Both"]
    staff_members = ["Amit Kumar", "Akanksha", "Kajal", "Rekha", "Vipin", "Priti"]
    ty_dates = pd.date_range(start="2026-09-15", end="2026-12-14", freq="D")
    ly_dates = pd.date_range(start="2025-09-15", end="2025-12-14", freq="D")

    stock_rows, ageing_rows, sales_rows = [], [], []
    ly_stock_rows, ly_sales_rows = [], []

    for i in range(250):
        cat, subcat, brand = categories[i % len(categories)]
        pid = str(23820000 + i)
        idx_sz = i % len(sizes_ty)
        size_ty = sizes_ty[idx_sz] if cat == "Clothes & Shoes" else "0 - 0 M"
        size_sls = sizes_sls[idx_sz] if cat == "Clothes & Shoes" else "Free Size"
        gender = genders[i % len(genders)] if cat == "Clothes & Shoes" else "Both"
        prod = f"{brand} {subcat} Style-{100+i}"
        mrp = int(np.random.choice([299, 499, 699, 899, 1199, 1499, 2499]))
        ctc = round(mrp * 0.65, 2)
        soh = int(np.random.choice([0, 0, 2, 4, 8, 12, 18, 25]))
        ly_soh = max(0, int(round(soh * np.random.uniform(0.75, 1.20))))
        age_days = int(np.random.choice([25, 55, 85, 130, 210, 369]))

        stock_rows.append(
            {
                "ProductID": pid,
                "ProductName": prod,
                "AvailableQuantity": soh,
                "MRP": mrp,
                "TotalMRP": soh * mrp,
                "CTC": ctc,
                "TotalCTC": soh * ctc,
                "Category": cat,
                "Subcategory": subcat,
                "Brand": brand,
                "Gender": gender,
                "ProductType": "Merchandise",
                "Age": size_ty,
            }
        )

        ageing_rows.append(
            {
                "productID": pid,
                "ProductName": prod,
                "Category": cat,
                "SubCategory": subcat,
                "BrandName": brand,
                "mrp": mrp,
                "CTC": ctc,
                "CurrentStock": soh,
                "Total": soh * ctc,
                "AgeInDays": age_days,
            }
        )

        ly_stock_rows.append(
            {
                "FCFID": "7980",
                "CityName": stores[0],
                "ProductID": pid,
                "ProductName": prod,
                "Stock": ly_soh,
                "MRP": mrp,
                "TotalMRP": ly_soh * mrp,
                "CategoryName": cat,
                "SubCategoryName": subcat,
                "BrandName": brand,
                "Gender": gender,
                "ProductType": "Merchandise",
                "Age": size_ty,
            }
        )

        for b_idx in range(np.random.randint(1, 5)):
            dt = pd.Timestamp(np.random.choice(ty_dates))
            qty = int(np.random.choice([1, 1, 2, 3]))
            sales_rows.append(
                {
                    "BillNumber": f"T{i}{b_idx}",
                    "BillDate": dt.strftime("%d-%m-%Y"),
                    "SalesPerson": staff_members[i % len(staff_members)],
                    "ProductID": pid,
                    "ProductName": prod,
                    "Category": cat,
                    "SubCategory": subcat,
                    "Brand": brand,
                    "MRP": mrp,
                    "TotalMRP": qty * mrp,
                    "Quantity": qty,
                    "TotalPrice": qty * mrp,
                    "AFSSize": size_sls,
                }
            )

        for b_idx in range(np.random.randint(1, 4)):
            dt = pd.Timestamp(np.random.choice(ly_dates))
            qty = int(np.random.choice([1, 1, 2, 2]))
            ly_sales_rows.append(
                {
                    "BillNumber": f"L{i}{b_idx}",
                    "BillDate": dt.strftime("%d-%m-%Y"),
                    "SalesPerson": staff_members[i % len(staff_members)],
                    "ProductID": pid,
                    "ProductName": prod,
                    "Category": cat,
                    "SubCategory": subcat,
                    "Brand": brand,
                    "MRP": mrp,
                    "TotalMRP": qty * mrp,
                    "Quantity": qty,
                    "TotalPrice": qty * mrp,
                    "AFSSize": size_sls,
                }
            )

    return (
        pd.DataFrame(stock_rows),
        pd.DataFrame(sales_rows),
        pd.DataFrame(ageing_rows),
        pd.DataFrame(ly_stock_rows),
        pd.DataFrame(ly_sales_rows),
    )


def normalize_stock_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    c_store = find_col(df, ["CityName", "City", "Store", "StoreName", "Location", "FirmName"])
    c_pid = find_col(df, ["ProductID", "ProductId", "productID", "SKU_ID", "ItemID"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU", "Product"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "Subcategory", "SubCategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["MRP", "UnitMRP", "Price", "mrp"])
    c_soh = find_col(df, ["AvailableQuantity", "Stock", "SOH", "StockQty", "SOHQty", "CurrentStock", "Qty", "Quantity"])
    c_tot_mrp = find_col(df, ["TotalMRP", "StockValue", "TotalValue", "SOHMRP"])
    c_size = find_col(df, ["AFSSize", "AFS Size", "Age", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])
    c_ptype = find_col(df, ["ProductType", "ItemType"])
    c_age_days = find_col(df, ["AgeInDays", "ProductAge", "Ageing", "StockAge", "AgeDays", "Days", "AgeBucket", "AgeingBucket"])

    out = pd.DataFrame(index=df.index)
    out["Store"] = get_col_series(df, c_store).fillna(NO_STORE_LABEL).astype(str).str.strip() if c_store else NO_STORE_LABEL
    out["ProductID"] = get_col_series(df, c_pid).fillna("").astype(str).str.strip() if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = get_col_series(df, c_cat).fillna("Uncategorized").astype(str).str.strip() if c_cat else "Uncategorized"
    out["SubCategory"] = get_col_series(df, c_subcat).fillna("General").astype(str).str.strip() if c_subcat else "General"
    out["Brand"] = get_col_series(df, c_brand).fillna("Generic").astype(str).str.strip() if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SOH"] = pd.to_numeric(get_col_series(df, c_soh), errors="coerce").fillna(0) if c_soh else 0.0

    if c_tot_mrp:
        out["StockMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SOH"] * out["MRP"])
    else:
        out["StockMRP"] = out["SOH"] * out["MRP"]

    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = get_col_series(df, c_gender).fillna("Unisex").astype(str).str.strip() if c_gender else "Unisex"
    out["ProductType"] = get_col_series(df, c_ptype).fillna("Merchandise").astype(str).str.strip() if c_ptype else "Merchandise"

    if c_age_days:
        parsed_age = get_col_series(df, c_age_days).apply(standardize_age_bucket)
        out["AgeBucket"] = parsed_age.apply(lambda t: t[0])
        out["AgeDays"] = parsed_age.apply(lambda t: t[1])
    else:
        out["AgeBucket"] = "0-30 Days"
        out["AgeDays"] = 0.0

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def normalize_ageing_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dedicated Product Ageing Report ('CurrentStock', 'AgeInDays', 'mrp')."""
    df = raw_df.copy()
    c_store = find_col(df, ["CityName", "City", "Store", "StoreName", "Location"])
    c_pid = find_col(df, ["productID", "ProductID", "ProductId", "SKU_ID", "ItemID"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU", "Product"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Subcategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["mrp", "MRP", "UnitMRP", "Price"])
    c_soh = find_col(df, ["CurrentStock", "AvailableQuantity", "Stock", "SOH", "StockQty", "Qty", "Quantity", "AgeingQty"])
    c_tot_mrp = find_col(df, ["TotalMRP", "StockValue", "SOHMRP"])  # Deliberately exclude 'Total' (which is CTC value)
    c_size = find_col(df, ["AFSSize", "AFS Size", "Age", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])
    c_ptype = find_col(df, ["ProductType", "ItemType"])
    c_age = find_col(
        df,
        [
            "AgeInDays",
            "ProductAge",
            "AgeDays",
            "AgeingDays",
            "StockAge",
            "Ageing",
            "Days",
            "AgeBucket",
            "AgeingBucket",
            "Ageing Bucket",
            "Age Bucket",
            "Bucket",
        ],
    )

    out = pd.DataFrame(index=df.index)
    out["Store"] = get_col_series(df, c_store).fillna(NO_STORE_LABEL).astype(str).str.strip() if c_store else NO_STORE_LABEL
    out["ProductID"] = get_col_series(df, c_pid).fillna("").astype(str).str.strip() if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = get_col_series(df, c_cat).fillna("Uncategorized").astype(str).str.strip() if c_cat else "Uncategorized"
    out["SubCategory"] = get_col_series(df, c_subcat).fillna("General").astype(str).str.strip() if c_subcat else "General"
    out["Brand"] = get_col_series(df, c_brand).fillna("Generic").astype(str).str.strip() if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SOH"] = pd.to_numeric(get_col_series(df, c_soh), errors="coerce").fillna(0) if c_soh else 0.0

    if c_tot_mrp:
        out["StockMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SOH"] * out["MRP"])
    else:
        out["StockMRP"] = out["SOH"] * out["MRP"]

    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = get_col_series(df, c_gender).fillna("Unisex").astype(str).str.strip() if c_gender else "Unisex"
    out["ProductType"] = get_col_series(df, c_ptype).fillna("Merchandise").astype(str).str.strip() if c_ptype else "Merchandise"

    if c_age:
        parsed_age = get_col_series(df, c_age).apply(standardize_age_bucket)
        out["AgeBucket"] = parsed_age.apply(lambda t: t[0])
        out["AgeDays"] = parsed_age.apply(lambda t: t[1])
    else:
        out["AgeBucket"] = "0-30 Days"
        out["AgeDays"] = 0.0

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def normalize_sales_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Product Wise Sale & alternate POS sales formats."""
    df = raw_df.copy()
    c_date = find_col(df, ["BillDate", "Bill Date", "Date", "InvoiceDate", "TransactionDate", "SaleDate"])
    c_month = find_col(df, ["Month", "SalesMonth", "Period"])
    c_store = find_col(df, ["CityName", "City", "Store", "StoreName", "Location"])
    c_staff = find_col(
        df,
        [
            "SalesPerson",
            "Sales Person",
            "Salesman",
            "SalesMan",
            "SalesmanName",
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
    c_bill_no = find_col(df, ["BillNumber", "BillNo", "Bill No", "InvoiceNo", "InvoiceNo.", "Invoice No", "ReceiptNo", "VoucherNo"])
    c_pid = find_col(df, ["ProductID", "ProductId", "productID", "SKU_ID", "ItemID"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU", "Product"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Subcategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["MRP", "UnitMRP", "Price", "mrp"])
    c_qty = find_col(df, ["Quantity", "Qty", "SalesQty", "NetQty", "SoldQty"])
    c_val = find_col(df, ["TotalMRP", "TotalPrice", "NetSalesValue", "NetAmount", "SalesValue", "Amount", "NetSale"])
    c_size = find_col(df, ["AFSSize", "AFS Size", "Age", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])
    c_ptype = find_col(df, ["ProductType", "ItemType"])

    out = pd.DataFrame(index=df.index)
    if c_date:
        out["BillDate"] = parse_dates_safe(get_col_series(df, c_date))
    else:
        out["BillDate"] = pd.NaT

    if c_month:
        out["Month"] = get_col_series(df, c_month).fillna("Period").astype(str).str.strip()
    elif c_date:
        out["Month"] = out["BillDate"].dt.strftime("%Y-%m").fillna("Period")
    else:
        out["Month"] = "Period"

    out["Store"] = get_col_series(df, c_store).fillna(NO_STORE_LABEL).astype(str).str.strip() if c_store else NO_STORE_LABEL
    out["Salesman"] = get_col_series(df, c_staff).fillna("Unassigned").astype(str).str.strip() if c_staff else "Unassigned"
    out["BillNo"] = get_col_series(df, c_bill_no).fillna("").astype(str).str.strip() if c_bill_no else ""
    out["ProductID"] = get_col_series(df, c_pid).fillna("").astype(str).str.strip() if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = get_col_series(df, c_cat).fillna("Uncategorized").astype(str).str.strip() if c_cat else "Uncategorized"
    out["SubCategory"] = get_col_series(df, c_subcat).fillna("General").astype(str).str.strip() if c_subcat else "General"
    out["Brand"] = get_col_series(df, c_brand).fillna("Generic").astype(str).str.strip() if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SalesQty"] = pd.to_numeric(get_col_series(df, c_qty), errors="coerce").fillna(0) if c_qty else 0.0

    if c_val:
        out["SalesMRP"] = pd.to_numeric(get_col_series(df, c_val), errors="coerce").fillna(out["SalesQty"] * out["MRP"])
    else:
        out["SalesMRP"] = out["SalesQty"] * out["MRP"]

    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = get_col_series(df, c_gender).fillna("Unisex").astype(str).str.strip() if c_gender else "Unisex"
    out["ProductType"] = get_col_series(df, c_ptype).fillna("Merchandise").astype(str).str.strip() if c_ptype else "Merchandise"

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def enrich_via_product_id(
    target_df: pd.DataFrame,
    ref_dfs: list[pd.DataFrame],
    fill_gender: bool = True,
    fill_age: bool = False,
) -> pd.DataFrame:
    """Enrich Gender and AgeGroup on Sales/Ageing dataframes using ProductID from SOH files."""
    if target_df.empty or "ProductID" not in target_df.columns:
        return target_df
    valid_refs = [r for r in ref_dfs if not r.empty and "ProductID" in r.columns]
    if not valid_refs:
        return target_df
    ref_all = pd.concat(valid_refs, ignore_index=True)
    ref_all = ref_all[ref_all["ProductID"] != ""].drop_duplicates(subset=["ProductID"])
    if ref_all.empty:
        return target_df

    out = target_df.copy()
    if fill_gender:
        gender_map = ref_all.set_index("ProductID")["Gender"].to_dict()
        mapped_g = out["ProductID"].map(gender_map)
        out["Gender"] = np.where(
            (out["Gender"].isin(["Unisex", ""])) & mapped_g.notna() & (mapped_g != ""),
            mapped_g,
            out["Gender"],
        )
    if fill_age:
        age_map = ref_all.set_index("ProductID")["AgeGroup"].to_dict()
        mapped_a = out["ProductID"].map(age_map)
        out["AgeGroup"] = np.where(
            (out["AgeGroup"] == "Free Size / Other") & mapped_a.notna() & (mapped_a != ""),
            mapped_a,
            out["AgeGroup"],
        )
    return out


# ---------------------------------------------------------
# HEADER & DATA UPLOAD SECTION
# ---------------------------------------------------------
st.title("📊 Stock Gap, Stock Cover & Salesman Dashboard")
st.caption(
    "Merchandise only — Carry Bags, Hangers, Free Samples, Store Supplies & Consumables are automatically excluded."
)

with st.expander("📂 Data Files, Store Name, Analysis Date & Cover Rules (Click to Upload Reports)", expanded=True):
    st.markdown("##### Current Period (TY) & Ageing Reports")
    u1, u2, u3 = st.columns(3)
    with u1:
        stock_file = st.file_uploader(
            "1. TY Stock Report (SOH - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports Stock Report TY format (ProductID, ProductName, AvailableQuantity, MRP, TotalMRP, Category, Subcategory, Brand, Gender, ProductType, Age).",
        )
    with u2:
        sales_file = st.file_uploader(
            "2. TY Sales Report (Product Wise Sale - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports Product Wise Sale format (BillNumber, BillDate, SalesPerson, ProductID, ProductName, Category, SubCategory, Brand, MRP, TotalMRP, Quantity, TotalPrice, AFSSize).",
        )
    with u3:
        ageing_file = st.file_uploader(
            "3. Product Ageing Report (CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports Product Ageing format (productID, ProductName, Category, SubCategory, BrandName, mrp, CurrentStock, AgeInDays).",
        )

    st.markdown("##### Last Year (LY) Comparison & Analysis Settings")
    u4, u5, u6, u7 = st.columns([1.15, 1.15, 1.05, 1.05])
    with u4:
        ly_stock_file = st.file_uploader(
            "4. LY SOH Report (Optional - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports Stock Report LY format (CityName, ProductID, Stock, MRP, TotalMRP, CategoryName, SubCategoryName, BrandName, Gender, ProductType, Age).",
        )
    with u5:
        ly_sales_file = st.file_uploader(
            "5. LY Sales Report (Optional - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports Product Wise Sale or alternate POS sales formats.",
        )
    with u6:
        analysis_date = st.date_input(
            "📅 Analysis Date",
            value=datetime.date.today(),
            help="Select the date of this analysis (shown on dashboard, Excel report & email).",
        )
        sales_months_divisor = st.number_input("Sales Period (Months)", min_value=1.0, max_value=12.0, value=3.0, step=1.0)
    with u7:
        apparel_target = st.number_input("Clothes & Shoes Target (Mo)", min_value=0.5, max_value=12.0, value=4.0, step=0.5)
        non_apparel_target = st.number_input("Non-Apparel Target (Mo)", min_value=0.5, max_value=12.0, value=2.5, step=0.5)

# Load Sample Fallback
samp_stock, samp_sales, samp_ageing, samp_ly_stock, samp_ly_sales = generate_sample_data()
using_any_upload = any([stock_file, sales_file, ageing_file, ly_stock_file, ly_sales_file])

raw_stock = read_uploaded_file(stock_file) if stock_file else samp_stock
raw_sales = read_uploaded_file(sales_file) if sales_file else samp_sales

if ageing_file is not None:
    raw_ageing = read_uploaded_file(ageing_file)
    ageing_source = f"Ageing: `{ageing_file.name}`"
    has_separate_ageing = True
elif stock_file is None:
    raw_ageing = samp_ageing
    ageing_source = "Ageing: Sample"
    has_separate_ageing = True
else:
    raw_ageing = None
    ageing_source = "Ageing: Not uploaded"
    has_separate_ageing = False

if ly_stock_file is not None:
    raw_ly_stock = read_uploaded_file(ly_stock_file)
    has_ly_stock = True
elif not using_any_upload:
    raw_ly_stock = samp_ly_stock
    has_ly_stock = True
else:
    raw_ly_stock = pd.DataFrame()
    has_ly_stock = False

if ly_sales_file is not None:
    raw_ly_sales = read_uploaded_file(ly_sales_file)
    has_ly_sales = True
elif not using_any_upload:
    raw_ly_sales = samp_ly_sales
    has_ly_sales = True
else:
    raw_ly_sales = pd.DataFrame()
    has_ly_sales = False

stock_df = normalize_stock_df(raw_stock)
sales_df = normalize_sales_df(raw_sales)
ageing_df = normalize_ageing_df(raw_ageing) if raw_ageing is not None else stock_df.copy()
ly_stock_df = normalize_stock_df(raw_ly_stock) if (has_ly_stock and not raw_ly_stock.empty) else pd.DataFrame(columns=stock_df.columns)
ly_sales_df = normalize_sales_df(raw_ly_sales) if (has_ly_sales and not raw_ly_sales.empty) else pd.DataFrame(columns=sales_df.columns)

# Enrich Gender & AFS Size via ProductID across files
sales_df = enrich_via_product_id(sales_df, [stock_df, ly_stock_df], fill_gender=True, fill_age=False)
ly_sales_df = enrich_via_product_id(ly_sales_df, [ly_stock_df, stock_df], fill_gender=True, fill_age=False)
ageing_df = enrich_via_product_id(ageing_df, [stock_df, ly_stock_df], fill_gender=True, fill_age=True)

analysis_date_str = analysis_date.strftime("%d-%b-%Y")
status_parts = [
    f"Analysis Date: **{analysis_date_str}**",
    f"SOH: `{stock_file.name}`" if stock_file else "SOH: Sample",
    f"Sales: `{sales_file.name}`" if sales_file else "Sales: Sample",
    ageing_source,
    f"LY SOH: `{ly_stock_file.name}`" if ly_stock_file else ("LY SOH: Sample" if not using_any_upload else "LY SOH: Not uploaded"),
    f"LY Sales: `{ly_sales_file.name}`" if ly_sales_file else ("LY Sales: Sample" if not using_any_upload else "LY Sales: Not uploaded"),
]
st.info(" | ".join(status_parts))

# ---------------------------------------------------------
# GLOBAL FILTERS BAR (ANY STORE SAFE)
# ---------------------------------------------------------
real_stores = sorted(
    {
        str(x)
        for x in set(stock_df["Store"])
        .union(set(sales_df["Store"]))
        .union(set(ageing_df["Store"]))
        .union(set(ly_stock_df["Store"]) if not ly_stock_df.empty else set())
        .union(set(ly_sales_df["Store"]) if not ly_sales_df.empty else set())
        if pd.notna(x) and str(x) != NO_STORE_LABEL
    }
)
all_cats = sorted(
    {
        str(x)
        for x in set(stock_df["Category"]).union(set(sales_df["Category"])).union(set(ageing_df["Category"]))
        if pd.notna(x)
    }
)

f0, f1, f2, f3, f4, f5, f6 = st.columns([1.1, 1.0, 1.0, 1.0, 1.0, 0.9, 1.0])
with f0:
    default_store_name = real_stores[0] if len(real_stores) == 1 else "My Store"
    store_display_name = st.text_input("STORE NAME (For Report)", value=default_store_name)
with f1:
    if real_stores:
        sel_stores = st.multiselect("FILTER STORE", real_stores, default=real_stores)
    else:
        sel_stores = []
        st.text_input("FILTER STORE", value="All / Single Store", disabled=True)
with f2:
    sel_cats = st.multiselect("CATEGORY", all_cats, default=[])

sub_pool = set(stock_df[stock_df["Category"].isin(sel_cats) if sel_cats else slice(None)]["SubCategory"]).union(
    set(sales_df[sales_df["Category"].isin(sel_cats) if sel_cats else slice(None)]["SubCategory"])
)
with f3:
    sel_subcats = st.multiselect("SUB-CATEGORY", sorted({str(x) for x in sub_pool if pd.notna(x)}), default=[])

with f4:
    all_brands = sorted({str(x) for x in set(stock_df["Brand"]).union(set(sales_df["Brand"])) if pd.notna(x)})
    sel_brands = st.multiselect("BRAND", all_brands, default=[])

with f5:
    all_genders = sorted({str(x) for x in set(stock_df["Gender"]).union(set(sales_df["Gender"])) if pd.notna(x)})
    sel_genders = st.multiselect("GENDER", all_genders, default=[])

with f6:
    age_union = {str(x) for x in set(stock_df["AgeGroup"]).union(set(sales_df["AgeGroup"])) if pd.notna(x)}
    avail_ages = [a for a in AGE_ORDER if a in age_union]
    sel_ages = st.multiselect("AFS SIZE / AGE", avail_ages, default=[])


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    res = df.copy()
    # Only filter by Store on rows that actually have a real Store column value
    if sel_stores:
        res = res[(res["Store"].isin(sel_stores)) | (res["Store"] == NO_STORE_LABEL)]
    if sel_cats:
        res = res[res["Category"].isin(sel_cats)]
    if sel_subcats:
        res = res[res["SubCategory"].isin(sel_subcats)]
    if sel_brands:
        res = res[res["Brand"].isin(sel_brands)]
    if sel_genders:
        res = res[res["Gender"].isin(sel_genders)]
    if sel_ages:
        res = res[res["AgeGroup"].isin(sel_ages)]
    return res


f_stock = apply_filters(stock_df)
f_sales = apply_filters(sales_df)
f_ageing = apply_filters(ageing_df)
f_ly_stock = apply_filters(ly_stock_df)
f_ly_sales = apply_filters(ly_sales_df)

# Vectorized 180+ days columns on ageing dataframe
f_ageing["Old180Qty"] = np.where((f_ageing["AgeDays"] >= 180) | (f_ageing["AgeBucket"] == "180+ Days"), f_ageing["SOH"], 0)
f_ageing["Old180MRP"] = np.where((f_ageing["AgeDays"] >= 180) | (f_ageing["AgeBucket"] == "180+ Days"), f_ageing["StockMRP"], 0)

# ---------------------------------------------------------
# CORE MERGED LINE-LEVEL ENGINE
# ---------------------------------------------------------
GROUP_KEYS = ["Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender"]

stk_grp = (
    f_stock.groupby(GROUP_KEYS, as_index=False)
    .agg(
        SOH=("SOH", "sum"),
        StockMRP=("StockMRP", "sum"),
        AvgMRP=("MRP", "mean"),
    )
)

age_grp = (
    f_ageing.groupby(GROUP_KEYS, as_index=False)
    .agg(
        MaxAgeDays=("AgeDays", "max"),
        Old180Qty=("Old180Qty", "sum"),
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

merged = pd.merge(stk_grp, sls_grp, on=GROUP_KEYS, how="outer")
merged = pd.merge(merged, age_grp, on=GROUP_KEYS, how="left").fillna(0)

merged["UnitMRP"] = np.where(merged["AvgMRP"] > 0, merged["AvgMRP"], merged["SaleUnitMRP"])
merged["MonthlyRunRate"] = merged["SalesQty"] / max(sales_months_divisor, 1.0)
merged["TargetMonths"] = np.where(
    merged["Category"].str.lower() == "clothes & shoes", apparel_target, non_apparel_target
)
merged["TargetQty"] = np.ceil(merged["MonthlyRunRate"] * merged["TargetMonths"])

merged["CoverMonths"] = np.where(
    merged["MonthlyRunRate"] > 0,
    merged["SOH"] / merged["MonthlyRunRate"],
    np.where(merged["SOH"] > 0, 999.0, 0.0),
)

merged["ExcessQty"] = np.maximum(0, merged["SOH"] - merged["TargetQty"])
merged["ExcessMRP"] = merged["ExcessQty"] * merged["UnitMRP"]

merged["ShortageQty"] = np.maximum(0, merged["TargetQty"] - merged["SOH"])
merged["ShortageMRP"] = merged["ShortageQty"] * merged["UnitMRP"]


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
# TOP KPI CARDS (8 METRICS — ALL IN QTY)
# ---------------------------------------------------------
tot_soh = merged["SOH"].sum()
tot_soh_mrp = merged["StockMRP"].sum()
tot_sales_qty = merged["SalesQty"].sum()
tot_sales_mrp = merged["SalesMRP"].sum()
avg_monthly_qty = tot_sales_qty / max(sales_months_divisor, 1.0)
overall_cover = (tot_soh / avg_monthly_qty) if avg_monthly_qty > 0 else 0.0
weighted_target = (
    (merged["TargetQty"].sum() / avg_monthly_qty) if avg_monthly_qty > 0 else non_apparel_target
)

excess_qty = merged["ExcessQty"].sum()
excess_mrp = merged["ExcessMRP"].sum()
excess_pct = (excess_qty / tot_soh * 100) if tot_soh > 0 else 0.0

shortage_qty = merged["ShortageQty"].sum()
shortage_mrp = merged["ShortageMRP"].sum()

stockout_lines = int(((merged["SalesQty"] > 0) & (merged["SOH"] == 0)).sum())
no_sales_qty = merged.loc[merged["SalesQty"] == 0, "SOH"].sum()
no_sales_mrp = merged.loc[merged["SalesQty"] == 0, "StockMRP"].sum()

old_180_qty = f_ageing["Old180Qty"].sum()
old_180_mrp = f_ageing["Old180MRP"].sum()

# LY Totals
ly_soh_qty = f_ly_stock["SOH"].sum() if not f_ly_stock.empty else 0.0
ly_soh_mrp = f_ly_stock["StockMRP"].sum() if not f_ly_stock.empty else 0.0
ly_sales_qty = f_ly_sales["SalesQty"].sum() if not f_ly_sales.empty else 0.0
ly_sales_mrp = f_ly_sales["SalesMRP"].sum() if not f_ly_sales.empty else 0.0

soh_delta_str = (
    f"{format_rs(tot_soh_mrp)} | {pct_change_safe(tot_soh, ly_soh_qty):+.1f}% vs LY"
    if has_ly_stock and ly_soh_qty > 0
    else f"{format_rs(tot_soh_mrp)} at MRP"
)
sales_delta_str = (
    f"{format_rs(tot_sales_mrp)} | {pct_change_safe(tot_sales_mrp, ly_sales_mrp):+.1f}% vs LY"
    if has_ly_sales and ly_sales_mrp > 0
    else f"{format_rs(tot_sales_mrp)} at MRP"
)

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("STOCK ON HAND (QTY)", f"{tot_soh:,.0f} Qty", soh_delta_str)
r1c2.metric("NET SALES (QTY)", f"{tot_sales_qty:,.0f} Qty", sales_delta_str)
r1c3.metric("AVG MONTHLY SALES QTY", f"{avg_monthly_qty:,.0f} Qty", f"Based on {int(sales_months_divisor)}-mo avg")
r1c4.metric("STOCK COVER", f"{overall_cover:.1f} months", f"Weighted target: {weighted_target:.1f} mo")

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("EXCESS OVER TARGET (QTY)", f"{excess_qty:,.0f} Qty", f"{format_rs(excess_mrp)} · {excess_pct:.0f}% of stock")
r2c2.metric("SHORTAGE VS TARGET (QTY)", f"{shortage_qty:,.0f} Qty", f"{format_rs(shortage_mrp)} to indent/IST")
r2c3.metric("STOCKOUTS", f"{stockout_lines:,} lines", "Sold in period, 0 SOH Qty now")
r2c4.metric("NO-SALES & 180+D STOCK", f"{no_sales_qty:,.0f} Qty", f"{format_rs(no_sales_mrp)} · {old_180_qty:,.0f} Qty >180d")

st.divider()

# ---------------------------------------------------------
# TABS (8 CLEAN TABS)
# ---------------------------------------------------------
tab_ov, tab_yoy, tab_bga, tab_cat, tab_age, tab_staff, tab_act, tab_exp = st.tabs(
    [
        "Overview",
        "TY vs LY Comparison",
        "Brand, Gender & AFS Size",
        "Category & Sub-Category",
        "Ageing & ABC",
        "Salesman Performance",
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
        st.subheader(f"Key readings ({store_display_name} · {analysis_date_str})")
        top_short_sizes = (
            merged.groupby("AgeGroup")["ShortageQty"].sum().sort_values(ascending=False).head(3)
        )
        short_str = ", ".join([f"**{k}** ({int(v):,} Qty)" for k, v in top_short_sizes.items() if v > 0]) or "None"

        top_exc_sizes = (
            merged.groupby("AgeGroup")["ExcessQty"].sum().sort_values(ascending=False).head(3)
        )
        exc_str = ", ".join([f"**{k}** ({int(v):,} Qty)" for k, v in top_exc_sizes.items() if v > 0]) or "None"

        top_short_cats = (
            merged.groupby("Category")["ShortageMRP"].sum().sort_values(ascending=False).head(3)
        )
        short_cat_str = ", ".join([f"**{k}** ({format_rs(v)})" for k, v in top_short_cats.items() if v > 0]) or "None"

        st.markdown(
            f"""
            <div class="reading-box">
            <ul>
                <li>Overall stock covers <b>{overall_cover:.1f} months</b> of sales against a weighted target of <b>{weighted_target:.1f} months</b>. Excess stands at <b>{excess_qty:,.0f} Qty</b> ({format_rs(excess_mrp)}) vs shortage of <b>{shortage_qty:,.0f} Qty</b> ({format_rs(shortage_mrp)}).</li>
                <li><b>Most short on AFS size/age:</b> {short_str}.</li>
                <li><b>Most excess by AFS size/age:</b> {exc_str}.</li>
                <li><b>Top categories needing replenishment:</b> {short_cat_str}.</li>
                <li><b>Dead / Slow Stock:</b> <b>{no_sales_qty:,.0f} Qty</b> ({format_rs(no_sales_mrp)}) recorded zero sales in the period, and <b>{old_180_qty:,.0f} Qty</b> ({format_rs(old_180_mrp)}) is aged over 180 days.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Where the stock sits (by Qty)")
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

# ================= TAB 2: TY vs LY COMPARISON =================
with tab_yoy:
    st.subheader(f"📈 TY vs LY Comparison — {store_display_name} ({analysis_date_str})")

    if not has_ly_sales and not has_ly_stock:
        st.warning(
            "Upload **4. LY SOH Report** and/or **5. LY Sales Report** in the upload section above to activate Last Year (LY) comparison."
        )
        yoy_dim_df = pd.DataFrame()
    else:
        ly_avg_monthly = ly_sales_qty / max(sales_months_divisor, 1.0)
        ly_cover = (ly_soh_qty / ly_avg_monthly) if ly_avg_monthly > 0 else 0.0
        ty_asp = (tot_sales_mrp / tot_sales_qty) if tot_sales_qty > 0 else 0.0
        ly_asp = (ly_sales_mrp / ly_sales_qty) if ly_sales_qty > 0 else 0.0

        yc1, yc2, yc3, yc4 = st.columns(4)
        yc1.metric(
            "SALES VALUE (TY vs LY)",
            format_rs(tot_sales_mrp),
            f"LY: {format_rs(ly_sales_mrp)} ({pct_change_safe(tot_sales_mrp, ly_sales_mrp):+.1f}%)",
        )
        yc2.metric(
            "SALES QTY (TY vs LY)",
            f"{tot_sales_qty:,.0f} Qty",
            f"LY: {ly_sales_qty:,.0f} Qty ({pct_change_safe(tot_sales_qty, ly_sales_qty):+.1f}%)",
        )
        yc3.metric(
            "SOH VALUE (TY vs LY)",
            format_rs(tot_soh_mrp),
            f"LY: {format_rs(ly_soh_mrp)} ({pct_change_safe(tot_soh_mrp, ly_soh_mrp):+.1f}%)",
        )
        yc4.metric(
            "SOH QTY & COVER (TY vs LY)",
            f"{tot_soh:,.0f} Qty ({overall_cover:.1f}m)",
            f"LY: {ly_soh_qty:,.0f} Qty ({ly_cover:.1f}m) | ASP: Rs.{ty_asp:,.0f} vs Rs.{ly_asp:,.0f}",
        )

        st.markdown("---")
        yoy_slice = st.radio(
            "🔍 Compare TY vs LY By:",
            options=["Category", "SubCategory", "Brand", "Gender", "AgeGroup"],
            format_func=lambda x: {
                "Category": "Category",
                "SubCategory": "Sub-Category",
                "Brand": "Brand",
                "Gender": "Gender",
                "AgeGroup": "AFS Size / Age Group",
            }[x],
            horizontal=True,
        )

        ty_s_grp = f_sales.groupby(yoy_slice, as_index=False).agg(TY_Sales_Qty=("SalesQty", "sum"), TY_Sales_MRP=("SalesMRP", "sum"))
        ly_s_grp = (
            f_ly_sales.groupby(yoy_slice, as_index=False).agg(LY_Sales_Qty=("SalesQty", "sum"), LY_Sales_MRP=("SalesMRP", "sum"))
            if not f_ly_sales.empty
            else pd.DataFrame(columns=[yoy_slice, "LY_Sales_Qty", "LY_Sales_MRP"])
        )
        ty_k_grp = f_stock.groupby(yoy_slice, as_index=False).agg(TY_SOH_Qty=("SOH", "sum"), TY_SOH_MRP=("StockMRP", "sum"))
        ly_k_grp = (
            f_ly_stock.groupby(yoy_slice, as_index=False).agg(LY_SOH_Qty=("SOH", "sum"), LY_SOH_MRP=("StockMRP", "sum"))
            if not f_ly_stock.empty
            else pd.DataFrame(columns=[yoy_slice, "LY_SOH_Qty", "LY_SOH_MRP"])
        )

        yoy_dim_df = ty_s_grp.merge(ly_s_grp, on=yoy_slice, how="outer")
        yoy_dim_df = yoy_dim_df.merge(ty_k_grp, on=yoy_slice, how="outer")
        yoy_dim_df = yoy_dim_df.merge(ly_k_grp, on=yoy_slice, how="outer").fillna(0)

        yoy_dim_df["Sales_Qty_Growth_%"] = [
            pct_change_safe(t, l) for t, l in zip(yoy_dim_df["TY_Sales_Qty"], yoy_dim_df["LY_Sales_Qty"])
        ]
        yoy_dim_df["Sales_Val_Growth_%"] = [
            pct_change_safe(t, l) for t, l in zip(yoy_dim_df["TY_Sales_MRP"], yoy_dim_df["LY_Sales_MRP"])
        ]
        yoy_dim_df["SOH_Qty_Var_%"] = [
            pct_change_safe(t, l) for t, l in zip(yoy_dim_df["TY_SOH_Qty"], yoy_dim_df["LY_SOH_Qty"])
        ]
        yoy_dim_df["SOH_Val_Var_%"] = [
            pct_change_safe(t, l) for t, l in zip(yoy_dim_df["TY_SOH_MRP"], yoy_dim_df["LY_SOH_MRP"])
        ]

        if yoy_slice == "AgeGroup":
            yoy_dim_df["Rank"] = yoy_dim_df["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
            yoy_dim_df = yoy_dim_df.sort_values("Rank").drop(columns=["Rank"])
        else:
            yoy_dim_df = yoy_dim_df.sort_values("TY_Sales_MRP", ascending=False)

        yc_left, yc_right = st.columns(2)
        top_chart_df = yoy_dim_df.head(12)
        with yc_left:
            fig_yoy_sls = go.Figure()
            fig_yoy_sls.add_trace(go.Bar(x=top_chart_df[yoy_slice], y=top_chart_df["TY_Sales_MRP"], name="TY Sales (Rs.)", marker_color="#2563eb"))
            fig_yoy_sls.add_trace(go.Bar(x=top_chart_df[yoy_slice], y=top_chart_df["LY_Sales_MRP"], name="LY Sales (Rs.)", marker_color="#94a3b8"))
            fig_yoy_sls.update_layout(barmode="group", height=350, title=f"TY vs LY Sales Value by {yoy_slice}", yaxis_title="Sales (Rs.)")
            st.plotly_chart(fig_yoy_sls, use_container_width=True)

        with yc_right:
            fig_yoy_soh = go.Figure()
            fig_yoy_soh.add_trace(go.Bar(x=top_chart_df[yoy_slice], y=top_chart_df["TY_SOH_Qty"], name="TY SOH Qty", marker_color="#16a34a"))
            fig_yoy_soh.add_trace(go.Bar(x=top_chart_df[yoy_slice], y=top_chart_df["LY_SOH_Qty"], name="LY SOH Qty", marker_color="#cbd5e1"))
            fig_yoy_soh.update_layout(barmode="group", height=350, title=f"TY vs LY SOH Qty by {yoy_slice}", yaxis_title="SOH Qty")
            st.plotly_chart(fig_yoy_soh, use_container_width=True)

        st.markdown(f"**Detailed TY vs LY Comparison Table — by {yoy_slice}**")
        st.dataframe(
            yoy_dim_df.style.format(
                {
                    "TY_Sales_Qty": "{:,.0f}",
                    "LY_Sales_Qty": "{:,.0f}",
                    "Sales_Qty_Growth_%": "{:+.1f}%",
                    "TY_Sales_MRP": "Rs. {:,.0f}",
                    "LY_Sales_MRP": "Rs. {:,.0f}",
                    "Sales_Val_Growth_%": "{:+.1f}%",
                    "TY_SOH_Qty": "{:,.0f}",
                    "LY_SOH_Qty": "{:,.0f}",
                    "SOH_Qty_Var_%": "{:+.1f}%",
                    "TY_SOH_MRP": "Rs. {:,.0f}",
                    "LY_SOH_MRP": "Rs. {:,.0f}",
                    "SOH_Val_Var_%": "{:+.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 3: BRAND, GENDER & AFS SIZE =================
with tab_bga:
    st.subheader("🏷️ Brand, Gender & AFS Size / Age-Group Analysis")

    st.markdown("### 1. Brand-Wise Stock Gap & Sales Performance")
    brand_tbl = (
        merged.groupby("Brand", as_index=False)
        .agg(
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Sales_MRP=("SalesMRP", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    brand_tbl["Cover_Mo"] = np.where(brand_tbl["Monthly_Avg_Qty"] > 0, brand_tbl["SOH_Qty"] / brand_tbl["Monthly_Avg_Qty"], 0.0)
    brand_tbl["Sales_Share_%"] = np.where(tot_sales_mrp > 0, brand_tbl["Sales_MRP"] / tot_sales_mrp * 100, 0.0)
    brand_tbl["SOH_Share_%"] = np.where(tot_soh_mrp > 0, brand_tbl["SOH_MRP"] / tot_soh_mrp * 100, 0.0)
    brand_tbl = brand_tbl.sort_values("Sales_MRP", ascending=False)

    b_col1, b_col2 = st.columns([1.15, 1.35])
    with b_col1:
        top_brands = brand_tbl.head(10)
        if not top_brands.empty:
            fig_brand = go.Figure()
            fig_brand.add_trace(go.Bar(x=top_brands["Brand"], y=top_brands["SOH_Qty"], name="SOH Qty", marker_color="#2563eb"))
            fig_brand.add_trace(go.Bar(x=top_brands["Brand"], y=top_brands["Sales_Qty"], name="Period Sales Qty", marker_color="#16a34a"))
            fig_brand.add_trace(go.Bar(x=top_brands["Brand"], y=top_brands["Shortage_Qty"], name="Shortage Qty", marker_color="#dc2626"))
            fig_brand.update_layout(barmode="group", height=340, title="Top 10 Brands — SOH vs Sales vs Shortage (Qty)", yaxis_title="Qty")
            st.plotly_chart(fig_brand, use_container_width=True)
    with b_col2:
        st.dataframe(
            brand_tbl.style.format(
                {
                    "SOH_Qty": "{:,.0f}",
                    "SOH_MRP": "Rs. {:,.0f}",
                    "Sales_Qty": "{:,.0f}",
                    "Sales_MRP": "Rs. {:,.0f}",
                    "Monthly_Avg_Qty": "{:,.1f}",
                    "Cover_Mo": "{:.1f}",
                    "Target_Qty": "{:,.0f}",
                    "Shortage_Qty": "{:,.0f}",
                    "Shortage_MRP": "Rs. {:,.0f}",
                    "Excess_Qty": "{:,.0f}",
                    "Excess_MRP": "Rs. {:,.0f}",
                    "Sales_Share_%": "{:.1f}%",
                    "SOH_Share_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.markdown("### 2. Gender-Wise Stock vs Sales Mix")
    gender_tbl = (
        merged.groupby("Gender", as_index=False)
        .agg(
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Sales_MRP=("SalesMRP", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    gender_tbl["Cover_Mo"] = np.where(gender_tbl["Monthly_Avg_Qty"] > 0, gender_tbl["SOH_Qty"] / gender_tbl["Monthly_Avg_Qty"], 0.0)
    gender_tbl["SOH_Share_%"] = np.where(tot_soh > 0, gender_tbl["SOH_Qty"] / tot_soh * 100, 0.0)
    gender_tbl["Sales_Share_%"] = np.where(tot_sales_qty > 0, gender_tbl["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    gender_tbl = gender_tbl.sort_values("Sales_MRP", ascending=False)

    g_col1, g_col2 = st.columns([1, 1.5])
    with g_col1:
        if not gender_tbl.empty:
            fig_gen = go.Figure()
            fig_gen.add_trace(
                go.Bar(
                    x=gender_tbl["Gender"],
                    y=gender_tbl["SOH_Share_%"],
                    name="SOH Share %",
                    marker_color="#2563eb",
                    text=gender_tbl["SOH_Share_%"].apply(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                )
            )
            fig_gen.add_trace(
                go.Bar(
                    x=gender_tbl["Gender"],
                    y=gender_tbl["Sales_Share_%"],
                    name="Sales Share %",
                    marker_color="#16a34a",
                    text=gender_tbl["Sales_Share_%"].apply(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                )
            )
            fig_gen.update_layout(barmode="group", height=320, title="Gender Mix: SOH Share % vs Sales Share %", yaxis_title="Share (%)")
            st.plotly_chart(fig_gen, use_container_width=True)
    with g_col2:
        st.dataframe(
            gender_tbl.style.format(
                {
                    "SOH_Qty": "{:,.0f}",
                    "SOH_MRP": "Rs. {:,.0f}",
                    "Sales_Qty": "{:,.0f}",
                    "Sales_MRP": "Rs. {:,.0f}",
                    "Monthly_Avg_Qty": "{:,.1f}",
                    "Cover_Mo": "{:.1f}",
                    "Target_Qty": "{:,.0f}",
                    "Shortage_Qty": "{:,.0f}",
                    "Shortage_MRP": "Rs. {:,.0f}",
                    "Excess_Qty": "{:,.0f}",
                    "Excess_MRP": "Rs. {:,.0f}",
                    "SOH_Share_%": "{:.1f}%",
                    "Sales_Share_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.markdown("### 3. AFS Size / Age-Group & Gender Gap Matrix")
    age_tbl = (
        merged.groupby(["AgeGroup", "Gender"], as_index=False)
        .agg(
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Period_Sales_Qty=("SalesQty", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    age_tbl["Cover_Mo"] = np.where(age_tbl["Monthly_Avg_Qty"] > 0, age_tbl["SOH_Qty"] / age_tbl["Monthly_Avg_Qty"], 0.0)
    age_tbl["AgeRank"] = age_tbl["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
    age_tbl = age_tbl.sort_values(["AgeRank", "Gender"]).drop(columns=["AgeRank"])

    age_only = (
        age_tbl.groupby("AgeGroup", as_index=False)
        .agg(
            SOH_Qty=("SOH_Qty", "sum"),
            Target_Qty=("Target_Qty", "sum"),
            Shortage_Qty=("Shortage_Qty", "sum"),
            Excess_Qty=("Excess_Qty", "sum"),
        )
    )
    age_only["AgeRank"] = age_only["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
    age_only = age_only.sort_values("AgeRank")

    fig_age = go.Figure()
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["SOH_Qty"], name="Current SOH Qty", marker_color="#2563eb"))
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["Target_Qty"], name="Target Qty", marker_color="#16a34a"))
    fig_age.add_trace(go.Bar(x=age_only["AgeGroup"], y=age_only["Shortage_Qty"], name="Shortage Qty", marker_color="#dc2626"))
    fig_age.update_layout(barmode="group", height=360, xaxis_title="Standardized AFS Size / Age Group", yaxis_title="Qty")
    st.plotly_chart(fig_age, use_container_width=True)

    st.dataframe(
        age_tbl.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Period_Sales_Qty": "{:,.0f}",
                "Monthly_Avg_Qty": "{:,.1f}",
                "Cover_Mo": "{:.1f}",
                "Target_Qty": "{:,.0f}",
                "Shortage_Qty": "{:,.0f}",
                "Shortage_MRP": "Rs. {:,.0f}",
                "Excess_Qty": "{:,.0f}",
                "Excess_MRP": "Rs. {:,.0f}",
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
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Sales_MRP=("SalesMRP", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    cat_sub["Cover_Months"] = np.where(cat_sub["Monthly_Avg_Qty"] > 0, cat_sub["SOH_Qty"] / cat_sub["Monthly_Avg_Qty"], 0.0)
    cat_sub = cat_sub.sort_values("Shortage_MRP", ascending=False)

    st.dataframe(
        cat_sub.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Sales_MRP": "Rs. {:,.0f}",
                "Monthly_Avg_Qty": "{:,.1f}",
                "Cover_Months": "{:.1f}",
                "Target_Qty": "{:,.0f}",
                "Shortage_Qty": "{:,.0f}",
                "Shortage_MRP": "Rs. {:,.0f}",
                "Excess_Qty": "{:,.0f}",
                "Excess_MRP": "Rs. {:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 5: AGEING & ABC =================
with tab_age:
    st.subheader("⏳ Inventory Ageing Buckets & ABC Revenue Classification")
    if not has_separate_ageing:
        st.warning("Upload **3. Product Ageing Report** above for accurate ageing buckets (SOH file does not include ageing days).")

    age_b_df = (
        f_ageing.groupby("AgeBucket", as_index=False)
        .agg(SOH_Qty=("SOH", "sum"), Stock_MRP=("StockMRP", "sum"))
    )
    age_b_df["Rank"] = age_b_df["AgeBucket"].apply(lambda x: BUCKET_ORDER.index(x) if x in BUCKET_ORDER else 99)
    age_b_df = age_b_df.sort_values("Rank").drop(columns=["Rank"])
    tot_age_qty = age_b_df["SOH_Qty"].sum()
    age_b_df["Qty_Share_%"] = np.where(tot_age_qty > 0, age_b_df["SOH_Qty"] / tot_age_qty * 100, 0.0)

    c_a1, c_a2 = st.columns(2)
    with c_a1:
        fig_b = px.bar(
            age_b_df,
            x="AgeBucket",
            y="SOH_Qty",
            text_auto=True,
            title="Stock Qty by Ageing Bucket",
            color="AgeBucket",
            labels={"SOH_Qty": "Stock Qty", "AgeBucket": "Ageing Bucket"},
        )
        st.plotly_chart(fig_b, use_container_width=True)
    with c_a2:
        st.markdown("**Ageing Bucket Summary Table**")
        st.dataframe(
            age_b_df.style.format({"SOH_Qty": "{:,.0f}", "Stock_MRP": "Rs. {:,.0f}", "Qty_Share_%": "{:.1f}%"}),
            use_container_width=True,
            hide_index=True,
        )

    cat_180_df = (
        f_ageing.groupby(["Category", "Brand"], as_index=False)
        .agg(Total_Ageing_Qty=("SOH", "sum"), Old_180d_Qty=("Old180Qty", "sum"), Old_180d_MRP=("Old180MRP", "sum"))
    )
    cat_180_df = cat_180_df[cat_180_df["Old_180d_Qty"] > 0].sort_values("Old_180d_MRP", ascending=False)
    if not cat_180_df.empty:
        st.markdown("**180+ Days Aged Stock by Category & Brand**")
        st.dataframe(
            cat_180_df.style.format(
                {"Total_Ageing_Qty": "{:,.0f}", "Old_180d_Qty": "{:,.0f}", "Old_180d_MRP": "Rs. {:,.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    prod_abc = (
        merged.groupby(["Category", "SubCategory", "Brand", "Product"], as_index=False)
        .agg(Sales_MRP=("SalesMRP", "sum"), Sales_Qty=("SalesQty", "sum"), SOH_Qty=("SOH", "sum"), Stock_MRP=("StockMRP", "sum"))
        .sort_values("Sales_MRP", ascending=False)
    )
    total_rev = prod_abc["Sales_MRP"].sum()
    if total_rev > 0:
        prod_abc["CumRevPct"] = prod_abc["Sales_MRP"].cumsum() / total_rev * 100
        prod_abc["ABC_Class"] = np.where(
            prod_abc["Sales_MRP"] == 0,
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
        SKUs=("Product", "count"), Sales_MRP=("Sales_MRP", "sum"), SOH_Qty=("SOH_Qty", "sum"), Stock_MRP=("Stock_MRP", "sum")
    )
    st.markdown("**ABC Classification Breakdown**")
    st.dataframe(
        abc_summary.style.format({"SKUs": "{:,}", "Sales_MRP": "Rs. {:,.0f}", "SOH_Qty": "{:,.0f}", "Stock_MRP": "Rs. {:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("**Sold Items Not Found in Ageing File (Sold-Through / Missing ProductIDs)**")
    age_pids = {p for p in f_ageing["ProductID"].unique() if p != ""}
    age_prods = set(f_ageing["Product"].unique())
    if age_pids:
        not_in_age_mask = ~f_sales["ProductID"].isin(age_pids)
    else:
        not_in_age_mask = ~f_sales["Product"].isin(age_prods)

    sold_not_in_age_df = (
        f_sales[not_in_age_mask]
        .groupby(["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender"], as_index=False)
        .agg(Sales_Qty=("SalesQty", "sum"), Sales_MRP=("SalesMRP", "sum"))
        .sort_values("Sales_MRP", ascending=False)
    )
    if not f_stock.empty and not sold_not_in_age_df.empty:
        stk_pid_map = f_stock.groupby("ProductID")["SOH"].sum().to_dict()
        sold_not_in_age_df["Current_SOH_Qty"] = sold_not_in_age_df["ProductID"].map(stk_pid_map).fillna(0)
    else:
        sold_not_in_age_df["Current_SOH_Qty"] = 0

    if not sold_not_in_age_df.empty:
        st.caption(
            f"{len(sold_not_in_age_df):,} sold items ({sold_not_in_age_df['Sales_Qty'].sum():,.0f} Qty | {format_rs(sold_not_in_age_df['Sales_MRP'].sum())}) are not in the Ageing file — these are still included in all Sales, Size Gap, and Replenishment calculations."
        )
        st.dataframe(
            sold_not_in_age_df.head(200).style.format(
                {"Sales_Qty": "{:,.0f}", "Sales_MRP": "Rs. {:,.0f}", "Current_SOH_Qty": "{:,.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("All sold items are present in the uploaded Ageing file.")

# ================= TAB 6: SALESMAN PERFORMANCE =================
with tab_staff:
    st.subheader("🧑‍💼 Salesman Performance & Category Contribution")

    staff_sales_df = f_sales.copy()
    has_valid_dates = staff_sales_df["BillDate"].notna().any()

    sc1, sc2, sc3 = st.columns([1.2, 1.2, 1.4])
    with sc1:
        staff_list = sorted({str(x) for x in staff_sales_df["Salesman"].unique() if pd.notna(x)})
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
            st.caption("Tip: Include a `BillDate` column in your Sales file to unlock Daily/Weekly/Quarterly calendar breakdowns.")

    store_period_val = staff_sales_df["SalesMRP"].sum()
    store_period_qty = staff_sales_df["SalesQty"].sum()

    staff_leaderboard = (
        staff_sales_df.groupby("Salesman", as_index=False)
        .agg(
            Sales_Value_Rs=("SalesMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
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
        m2.metric("SALES QTY", f"{ind_qty:,.0f} Qty", f"{(ind_qty / store_period_qty * 100) if store_period_qty > 0 else 0:.1f}% of Store Qty")
        m3.metric("BILLS / TRANSACTIONS", f"{ind_bills:,}", f"Avg Value: {format_rs(ind_atv)}")
        m4.metric(
            "ACTIVE CATEGORIES",
            f"{view_df['Category'].nunique()}",
            f"Top: {view_df.groupby('Category')['SalesMRP'].sum().idxmax() if not view_df.empty else 'N/A'}",
        )
    else:
        view_df = staff_sales_df.copy()

    if has_valid_dates and not view_df.empty:
        if time_freq == "Daily":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.strftime("%Y-%m-%d")
        elif time_freq == "Weekly":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.to_period("W").apply(lambda r: str(r.start_time.date()))
        elif time_freq == "Monthly":
            view_df["PeriodLabel"] = view_df["BillDate"].dt.strftime("%Y-%m")
        else:
            view_df["PeriodLabel"] = view_df["BillDate"].dt.to_period("Q").astype(str)
    else:
        view_df["PeriodLabel"] = view_df["Month"]

    ch_left, ch_right = st.columns([1.25, 1])

    with ch_left:
        st.markdown(f"**{time_freq} Sales Trend ({selected_staff})**")
        if selected_staff == "All Salesmen":
            trend_df = (
                view_df.groupby(["PeriodLabel", "Salesman"], as_index=False)
                .agg(Sales_Rs=("SalesMRP", "sum"), Qty=("SalesQty", "sum"))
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
                .agg(Sales_Rs=("SalesMRP", "sum"), Qty=("SalesQty", "sum"))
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
            .agg(Sales_Rs=("SalesMRP", "sum"), Sales_Qty=("SalesQty", "sum"))
            .sort_values("Sales_Rs", ascending=False)
        )
        tot_cat_val = cat_contrib["Sales_Rs"].sum()
        cat_contrib["Contribution_%"] = np.where(
            tot_cat_val > 0, cat_contrib["Sales_Rs"] / tot_cat_val * 100, 0.0
        )

        if not cat_contrib.empty:
            fig_cat_staff = px.pie(cat_contrib, values="Sales_Rs", names="Category", hole=0.45)
            fig_cat_staff.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_cat_staff, use_container_width=True)

    t_col1, t_col2 = st.columns([1.15, 1])
    with t_col1:
        st.markdown("**Salesman Overall Ranking**")
        st.dataframe(
            staff_leaderboard.style.format(
                {
                    "Sales_Value_Rs": "Rs. {:,.0f}",
                    "Sales_Qty": "{:,.0f}",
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
                    "Sales_Qty": "{:,.0f}",
                    "Contribution_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 7: ACTIONS =================
with tab_act:
    c_act1, c_act2 = st.columns(2)
    with c_act1:
        st.subheader("🚨 Priority Replenishment / Indent List")
        reorder_df = (
            merged[merged["ShortageQty"] > 0]
            .sort_values(["ShortageMRP", "MonthlyRunRate"], ascending=False)[
                ["Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "MonthlyRunRate", "TargetQty", "ShortageQty", "ShortageMRP"]
            ]
            .rename(columns={"SOH": "SOH_Qty", "MonthlyRunRate": "Monthly_Avg_Qty"})
        )
        st.dataframe(reorder_df.head(100), use_container_width=True, hide_index=True)

    with c_act2:
        st.subheader("📦 Overstock & 180+ Days Liquidation List")
        excess_df = (
            merged[(merged["ExcessQty"] > 0) | (merged["Old180Qty"] > 0)]
            .sort_values(["Old180MRP", "ExcessMRP"], ascending=False)[
                ["Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "Old180Qty", "ExcessQty", "ExcessMRP"]
            ]
            .rename(columns={"SOH": "SOH_Qty"})
        )
        st.dataframe(excess_df.head(100), use_container_width=True, hide_index=True)

# ================= TAB 8: EXPORT & EMAIL =================
with tab_exp:
    st.subheader(f"📥 Download Multi-Sheet Excel Report ({store_display_name} · {analysis_date_str})")

    staff_cat_export = (
        f_sales.groupby(["Salesman", "Category"], as_index=False)
        .agg(Sales_Value_Rs=("SalesMRP", "sum"), Sales_Qty=("SalesQty", "sum"))
        .sort_values(["Salesman", "Sales_Value_Rs"], ascending=[True, False])
    )

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        summary_sheet = pd.DataFrame(
            {
                "Metric": [
                    "Store Name",
                    "Analysis Date",
                    "Stock on Hand (Qty)",
                    "Stock on Hand (MRP in Rs.)",
                    "Period Net Sales (Qty)",
                    "Period Net Sales (MRP in Rs.)",
                    "Avg Monthly Sales (Qty)",
                    "Current Stock Cover (Months)",
                    "Weighted Target Cover (Months)",
                    "Excess Over Target (Qty)",
                    "Excess Over Target (MRP in Rs.)",
                    "Shortage vs Target (Qty)",
                    "Shortage vs Target (MRP in Rs.)",
                    "Stockout Store-Size Lines",
                    "No-Sales Stock (Qty)",
                    "180+ Days Aged Stock (Qty)",
                    "180+ Days Aged Stock (MRP in Rs.)",
                    "LY Sales (Qty)",
                    "LY Sales (MRP in Rs.)",
                    "LY SOH (Qty)",
                    "LY SOH (MRP in Rs.)",
                ],
                "Value": [
                    store_display_name,
                    analysis_date_str,
                    tot_soh,
                    tot_soh_mrp,
                    tot_sales_qty,
                    tot_sales_mrp,
                    round(avg_monthly_qty, 1),
                    round(overall_cover, 2),
                    round(weighted_target, 2),
                    excess_qty,
                    excess_mrp,
                    shortage_qty,
                    shortage_mrp,
                    stockout_lines,
                    no_sales_qty,
                    old_180_qty,
                    old_180_mrp,
                    ly_sales_qty,
                    ly_sales_mrp,
                    ly_soh_qty,
                    ly_soh_mrp,
                ],
            }
        )
        summary_sheet.to_excel(writer, sheet_name="Executive_Summary", index=False)
        if not yoy_dim_df.empty:
            yoy_dim_df.to_excel(writer, sheet_name="TY_vs_LY_Comparison", index=False)
        brand_tbl.to_excel(writer, sheet_name="Brand_Analysis", index=False)
        gender_tbl.to_excel(writer, sheet_name="Gender_Analysis", index=False)
        age_tbl.to_excel(writer, sheet_name="AFS_Size_Age_Gap", index=False)
        cat_sub.to_excel(writer, sheet_name="Category_SubCategory_Gap", index=False)
        age_b_df.to_excel(writer, sheet_name="Ageing_Summary", index=False)
        if not sold_not_in_age_df.empty:
            sold_not_in_age_df.to_excel(writer, sheet_name="Sold_Not_In_Ageing", index=False)
        staff_leaderboard.to_excel(writer, sheet_name="Salesman_Summary", index=False)
        staff_cat_export.to_excel(writer, sheet_name="Salesman_Category_Split", index=False)
        reorder_df.to_excel(writer, sheet_name="Priority_Replenishment", index=False)
        excess_df.to_excel(writer, sheet_name="Excess_and_180d_Ageing", index=False)

    safe_store_slug = re.sub(r"[^A-Za-z0-9]+", "_", store_display_name).strip("_") or "Store"
    st.download_button(
        label=f"⬇️ Download Complete Store & Salesman Report ({analysis_date_str}) (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"{safe_store_slug}_Inventory_Salesman_Report_{analysis_date.strftime('%Y-%m-%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.subheader("✉️ Auto-Drafted Management Summary Email")
    yoy_email_line = ""
    if has_ly_sales and ly_sales_mrp > 0:
        yoy_email_line += f"\n  - YoY Sales vs LY: {format_rs(tot_sales_mrp)} vs {format_rs(ly_sales_mrp)} ({pct_change_safe(tot_sales_mrp, ly_sales_mrp):+.1f}%)"
    if has_ly_stock and ly_soh_qty > 0:
        yoy_email_line += f"\n  - YoY SOH Qty vs LY: {tot_soh:,.0f} Qty vs {ly_soh_qty:,.0f} Qty ({pct_change_safe(tot_soh, ly_soh_qty):+.1f}%)"

    email_text = f"""Subject: Stock Gap & Stock Cover Review ({analysis_date_str}) – {store_display_name}

Dear Sir,

Please find below the merchandise-only inventory and stock cover summary for {store_display_name} as on {analysis_date_str} (carry bags, hangers, free samples, store supplies & consumables excluded), based on our latest SOH, Ageing, and {int(sales_months_divisor)}-month sales run rate:

1. Overall Stock Position:
  - Total Stock on Hand: {tot_soh:,.0f} Qty ({format_rs(tot_soh_mrp)} at MRP)
  - Average Monthly Sales: {avg_monthly_qty:,.0f} Qty/month
  - Current Stock Cover: {overall_cover:.1f} months (against weighted target of {weighted_target:.1f} months){yoy_email_line}

2. Stock Imbalance (AFS Size Gaps & Ageing):
  - Shortage vs Target: {shortage_qty:,.0f} Qty ({format_rs(shortage_mrp)}) across {stockout_lines:,} active stocked-out lines.
  - Top Shortage AFS Size/Age Groups: {short_str.replace('**', '')}
  - Excess / Slow Stock: {excess_qty:,.0f} Qty ({format_rs(excess_mrp)}), including {old_180_qty:,.0f} Qty ({format_rs(old_180_mrp)}) aged over 180 days.

3. Immediate Support Requested:
  - Prioritizing replenishment/IST for core running AFS sizes and stocked-out subcategories ({short_cat_str.replace('**', '')}).
  - Review/liquidation or IST approval for 180+ days aged stock to free up floor space.

Detailed TY vs LY, Brand, Gender, AFS Size, Ageing, Salesman, and SKU-level replenishment sheets are attached in the Excel report for your reference.

Regards,
Yash
Store Manager – {store_display_name}"""

    st.text_area("Copy-Paste Email Body", value=email_text, height=360)