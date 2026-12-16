import calendar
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
    div[data-testid="stMetricValue"] { font-size: 1.35rem; color: #0f172a; font-weight: 700; }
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

BUCKET_ORDER = [
    "0-30 Days",
    "31-90 Days",
    "91-180 Days",
    "181-270 Days",
    "271-365 Days",
    "365+ Days",
]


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

    if not s_clean or s_clean == "-" or any(
        x in s_clean for x in ["0-0M", "0M-0M", "0-0Y", "101-", "45Y", "FREE", "NAN", "NONE", "OS", "ONESIZE"]
    ):
        return "Free Size / Other"

    m = re.match(r"^(\d+)([MY])?-(\d+)([MY])$", s_clean)
    if m:
        low = int(m.group(1))
        low_unit = m.group(2)
        high = int(m.group(3))
        unit = m.group(4)

        if low == 0 and high == 0:
            return "Free Size / Other"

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
    elif days <= 90:
        return "31-90 Days"
    elif days <= 180:
        return "91-180 Days"
    elif days <= 270:
        return "181-270 Days"
    elif days <= 365:
        return "271-365 Days"
    return "365+ Days"


def standardize_age_bucket(raw_val) -> tuple[str, float]:
    """Convert numeric AgeInDays or text bucket into (BucketLabel, Days)."""
    if pd.isna(raw_val):
        return "0-30 Days", 0.0
    num = pd.to_numeric(raw_val, errors="coerce")
    if pd.notna(num):
        return age_days_to_bucket(float(num)), float(num)
    s = str(raw_val).strip().lower()
    if any(k in s for k in ["365+", ">365", "above 365"]):
        return "365+ Days", 400.0
    if any(k in s for k in ["270+", ">270", "271"]):
        return "271-365 Days", 300.0
    if any(k in s for k in ["180+", ">180", "181"]):
        return "181-270 Days", 210.0
    if any(k in s for k in ["90+", ">90", "91"]):
        return "91-180 Days", 120.0
    if any(k in s for k in ["30+", ">30", "31"]):
        return "31-90 Days", 60.0
    return "0-30 Days", 15.0


def find_col(df: pd.DataFrame, candidates: list[str], default=None):
    cols_lower = {str(c).lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower().strip() in cols_lower:
            return cols_lower[cand.lower().strip()]
    return default


def get_col_series(df: pd.DataFrame, col_name) -> pd.Series:
    s = df[col_name]
    if isinstance(s, pd.DataFrame):
        return s.iloc[:, 0]
    return s


def parse_dates_safe(series: pd.Series) -> pd.Series:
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
        age_days = int(np.random.choice([15, 55, 120, 210, 310, 410]))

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
            disc_pct = float(np.random.choice([0, 0, 0.05, 0.10, 0.15]))
            tot_mrp = qty * mrp
            disc_amt = round(tot_mrp * disc_pct, 2)
            net_price = round(tot_mrp - disc_amt, 2)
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
                    "TotalMRP": tot_mrp,
                    "Quantity": qty,
                    "TotalDiscount": disc_amt,
                    "TotalPrice": net_price,
                    "AFSSize": size_sls,
                }
            )

        for b_idx in range(np.random.randint(1, 4)):
            dt = pd.Timestamp(np.random.choice(ly_dates))
            qty = int(np.random.choice([1, 1, 2, 2]))
            disc_pct = float(np.random.choice([0, 0.05, 0.10]))
            tot_mrp = qty * mrp
            disc_amt = round(tot_mrp * disc_pct, 2)
            net_price = round(tot_mrp - disc_amt, 2)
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
                    "TotalMRP": tot_mrp,
                    "Quantity": qty,
                    "TotalDiscount": disc_amt,
                    "TotalPrice": net_price,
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
    df = raw_df.copy()
    c_store = find_col(df, ["CityName", "City", "Store", "StoreName", "Location"])
    c_pid = find_col(df, ["productID", "ProductID", "ProductId", "SKU_ID", "ItemID"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU", "Product"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Subcategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["mrp", "MRP", "UnitMRP", "Price"])
    c_soh = find_col(df, ["CurrentStock", "AvailableQuantity", "Stock", "SOH", "StockQty", "Qty", "Quantity", "AgeingQty"])
    c_tot_mrp = find_col(df, ["TotalMRP", "StockValue", "SOHMRP"])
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
    """Extract GrossMRP (TotalMRP), NetSales (TotalPrice), and Discount accurately."""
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
    c_tot_mrp = find_col(df, ["TotalMRP", "GrossMRP", "GrossSales", "MRPValue"])
    c_net_val = find_col(df, ["TotalPrice", "NetSalesValue", "NetAmount", "NetSale", "SalesValue", "Amount"])
    c_disc = find_col(df, ["TotalDiscount", "Discount", "DiscountAmount", "TotalDisc"])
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

    # Gross MRP
    if c_tot_mrp:
        out["SalesMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SalesQty"] * out["MRP"])
    else:
        out["SalesMRP"] = out["SalesQty"] * out["MRP"]

    # Net Sales (TotalPrice)
    if c_net_val:
        out["NetSales"] = pd.to_numeric(get_col_series(df, c_net_val), errors="coerce").fillna(out["SalesMRP"])
    else:
        out["NetSales"] = out["SalesMRP"]

    # Discount
    if c_disc:
        disc_raw = pd.to_numeric(get_col_series(df, c_disc), errors="coerce").fillna(0.0)
        out["DiscountAmt"] = np.where(disc_raw > 0, disc_raw, np.maximum(0.0, out["SalesMRP"] - out["NetSales"]))
    else:
        out["DiscountAmt"] = np.maximum(0.0, out["SalesMRP"] - out["NetSales"])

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


def build_sales_yoy_table(ty_df: pd.DataFrame, ly_df: pd.DataFrame, dim: str) -> pd.DataFrame:
    """Build complete TY vs LY Sales breakdown with Qty, Gross MRP, Net Sale, Discount Rs & %."""
    ty_g = ty_df.groupby(dim, as_index=False).agg(
        TY_Qty=("SalesQty", "sum"),
        TY_Gross_MRP=("SalesMRP", "sum"),
        TY_Net_Sale=("NetSales", "sum"),
        TY_Discount_Rs=("DiscountAmt", "sum"),
    )
    if not ly_df.empty:
        ly_g = ly_df.groupby(dim, as_index=False).agg(
            LY_Qty=("SalesQty", "sum"),
            LY_Gross_MRP=("SalesMRP", "sum"),
            LY_Net_Sale=("NetSales", "sum"),
            LY_Discount_Rs=("DiscountAmt", "sum"),
        )
        df = ty_g.merge(ly_g, on=dim, how="outer").fillna(0)
    else:
        df = ty_g.copy()
        for col in ["LY_Qty", "LY_Gross_MRP", "LY_Net_Sale", "LY_Discount_Rs"]:
            df[col] = 0.0

    df["TY_Disc_%"] = np.where(df["TY_Gross_MRP"] > 0, df["TY_Discount_Rs"] / df["TY_Gross_MRP"] * 100, 0.0)
    df["LY_Disc_%"] = np.where(df["LY_Gross_MRP"] > 0, df["LY_Discount_Rs"] / df["LY_Gross_MRP"] * 100, 0.0)
    df["Qty_Growth_%"] = [pct_change_safe(t, l) for t, l in zip(df["TY_Qty"], df["LY_Qty"])]
    df["Net_Sale_Growth_%"] = [pct_change_safe(t, l) for t, l in zip(df["TY_Net_Sale"], df["LY_Net_Sale"])]

    if dim == "AgeGroup":
        df["Rank"] = df["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
        df = df.sort_values("Rank").drop(columns=["Rank"])
    else:
        df = df.sort_values("TY_Net_Sale", ascending=False)
    return df


def format_sales_yoy_styler(df: pd.DataFrame):
    return df.style.format(
        {
            "TY_Qty": "{:,.0f}",
            "TY_Gross_MRP": "Rs. {:,.0f}",
            "TY_Net_Sale": "Rs. {:,.0f}",
            "TY_Discount_Rs": "Rs. {:,.0f}",
            "TY_Disc_%": "{:.1f}%",
            "LY_Qty": "{:,.0f}",
            "LY_Gross_MRP": "Rs. {:,.0f}",
            "LY_Net_Sale": "Rs. {:,.0f}",
            "LY_Discount_Rs": "Rs. {:,.0f}",
            "LY_Disc_%": "{:.1f}%",
            "Qty_Growth_%": "{:+.1f}%",
            "Net_Sale_Growth_%": "{:+.1f}%",
        }
    )




def build_degrowth_analysis(
    level_col: str,
    store_name: str,
    ty_sls_df: pd.DataFrame,
    ly_sls_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    ty_stk_df: pd.DataFrame,
    ly_stk_df: pd.DataFrame,
    age_df: pd.DataFrame,
    ty_yr_label: str,
    ly_yr_label: str,
) -> pd.DataFrame:
    """Build Category / SubCategory Degrowth Analysis matching management review format with genuine data-driven remarks."""
    ty_g = ty_sls_df.groupby(level_col, as_index=False).agg(
        TY_NET=("NetSales", "sum"),
        TY_Qty=("SalesQty", "sum"),
        TY_MRP=("SalesMRP", "sum"),
        TY_Disc=("DiscountAmt", "sum"),
    )
    if not ly_sls_df.empty:
        ly_g = ly_sls_df.groupby(level_col, as_index=False).agg(
            LY_NET=("NetSales", "sum"),
            LY_Qty=("SalesQty", "sum"),
            LY_MRP=("SalesMRP", "sum"),
            LY_Disc=("DiscountAmt", "sum"),
        )
        base = ty_g.merge(ly_g, on=level_col, how="outer").fillna(0)
    else:
        base = ty_g.copy()
        for c in ("LY_NET", "LY_Qty", "LY_MRP", "LY_Disc"):
            base[c] = 0.0

    # Include parent Category when level_col is SubCategory
    if level_col == "SubCategory":
        cat_map = (
            pd.concat([ty_sls_df[["SubCategory", "Category"]], merged_df[["SubCategory", "Category"]]], ignore_index=True)
            .drop_duplicates(subset=["SubCategory"])
            .set_index("SubCategory")["Category"]
            .to_dict()
        )
        base["ParentCategory"] = base["SubCategory"].map(cat_map).fillna("Other")

    # Pre-aggregate supporting signals
    stk_sig = merged_df.groupby(level_col, as_index=False).agg(
        SOH_Qty=("SOH", "sum"),
        Shortage_Qty=("ShortageQty", "sum"),
        Excess_Qty=("ExcessQty", "sum"),
        Old180_Qty=("Old180Qty", "sum"),
        Stockout_SKUs=("SOH", lambda s: int(((s == 0) & (merged_df.loc[s.index, "SalesQty"] > 0)).sum())),
    ).set_index(level_col)

    ly_stk_sig = (
        ly_stk_df.groupby(level_col)["SOH"].sum().to_dict() if not ly_stk_df.empty else {}
    )

    rows = []
    for _, r in base.iterrows():
        name = r[level_col]
        ty_net = float(r["TY_NET"])
        ty_qty = float(r["TY_Qty"])
        ly_net = float(r["LY_NET"])
        ly_qty = float(r["LY_Qty"])

        net_pct = round(pct_change_safe(ty_net, ly_net))
        qty_pct = round(pct_change_safe(ty_qty, ly_qty))
        gap_rs = round(ty_net - ly_net)
        qty_gap = round(ty_qty - ly_qty)

        sig = stk_sig.loc[name] if name in stk_sig.index else None
        soh_q = float(sig["SOH_Qty"]) if sig is not None else 0.0
        short_q = float(sig["Shortage_Qty"]) if sig is not None else 0.0
        exc_q = float(sig["Excess_Qty"]) if sig is not None else 0.0
        old180_q = float(sig["Old180_Qty"]) if sig is not None else 0.0
        stkout_n = int(sig["Stockout_SKUs"]) if sig is not None else 0
        ly_soh_q = float(ly_stk_sig.get(name, 0.0))
        soh_var_pct = pct_change_safe(soh_q, ly_soh_q) if ly_soh_q > 0 else 0.0

        ty_asp = (ty_net / ty_qty) if ty_qty > 0 else 0.0
        ly_asp = (ly_net / ly_qty) if ly_qty > 0 else 0.0
        ty_disc_p = (r["TY_Disc"] / r["TY_MRP"] * 100) if r["TY_MRP"] > 0 else 0.0
        ly_disc_p = (r["LY_Disc"] / r["LY_MRP"] * 100) if r["LY_MRP"] > 0 else 0.0

        # Find specific top short size/subcat/brand for genuine non-repetitive reason
        m_sub = merged_df[merged_df[level_col] == name]
        top_short_sz = ""
        if not m_sub.empty and m_sub["ShortageQty"].sum() > 0:
            sz_s = m_sub.groupby("AgeGroup")["ShortageQty"].sum().sort_values(ascending=False)
            top_sz = [f"{k} ({int(v)} Qty)" for k, v in sz_s.head(2).items() if v > 0 and k != "Free Size / Other"]
            if top_sz:
                top_short_sz = ", ".join(top_sz)

        top_drag_sub = ""
        if level_col == "Category" and not ly_sls_df.empty:
            c_ty = ty_sls_df[ty_sls_df["Category"] == name].groupby("SubCategory")["NetSales"].sum()
            c_ly = ly_sls_df[ly_sls_df["Category"] == name].groupby("SubCategory")["NetSales"].sum()
            c_diff = (c_ty.subtract(c_ly, fill_value=0)).sort_values()
            if not c_diff.empty and c_diff.iloc[0] < 0:
                top_drag_sub = f"{c_diff.index[0]} ({format_rs(c_diff.iloc[0])})"

        top_short_brand = ""
        if not m_sub.empty and m_sub["ShortageQty"].sum() > 0:
            br_s = m_sub.groupby("Brand")["ShortageQty"].sum().sort_values(ascending=False)
            if not br_s.empty and br_s.iloc[0] > 0:
                top_short_brand = f"{br_s.index[0]} ({int(br_s.iloc[0])} Qty short)"

        # Build genuine, non-repetitive reason & action based on actual root cause
        if gap_rs >= 0 and qty_gap >= 0:
            reason = (
                f"{name} delivered +{net_pct}% value growth ({format_rs(gap_rs)}) with +{qty_pct}% Qty gain"
                + (f"; strong traction at ASP Rs.{ty_asp:,.0f}." if ty_asp > 0 else ".")
            )
            action = (
                f"Maintain {int(short_q)} Qty replenishment in fast-moving SKUs"
                + (f" ({top_short_sz})" if top_short_sz else "")
                + " to sustain growth momentum."
            )
        elif qty_gap >= 0 and gap_rs < 0:
            # Qty grew or flat, Value dropped -> ASP / Discount / Mix shift
            reason_parts = [f"{name} Qty grew {qty_pct:+}% ({qty_gap:+,} Qty) but Net Value dropped {net_pct}% ({format_rs(gap_rs)})"]
            if ty_asp > 0 and ly_asp > 0 and ty_asp < ly_asp:
                reason_parts.append(f"due to lower ASP (Rs.{ty_asp:,.0f} vs LY Rs.{ly_asp:,.0f})")
            if ty_disc_p > ly_disc_p + 1.0:
                reason_parts.append(f"and higher discounting ({ty_disc_p:.1f}% vs LY {ly_disc_p:.1f}%)")
            if top_drag_sub:
                reason_parts.append(f"with value drag mainly in {top_drag_sub}")
            reason = " ".join(reason_parts) + "."
            action = (
                f"Shift team pitching toward higher-ASP / combo packs in {name} and tighten discretionary discounting"
                + (f"; replenish {top_short_brand}" if top_short_brand else "")
                + " to recover value gap."
            )
        elif stkout_n > 0 or short_q > 0 or (ly_soh_q > 0 and soh_var_pct < -10):
            # Stock unavailability / ARS / Cut-size gap
            reason_parts = [f"{name} degrowth ({net_pct}% val / {qty_pct}% Qty) driven by stock availability gaps:"]
            if stkout_n > 0:
                reason_parts.append(f"{stkout_n} active SKUs are at 0 SOH")
            if short_q > 0:
                reason_parts.append(f"total {int(short_q):,} Qty shortage vs target")
            if ly_soh_q > 0 and soh_var_pct < -10:
                reason_parts.append(f"SOH is {soh_var_pct:+.0f}% lower vs LY ({int(soh_q):,} vs {int(ly_soh_q):,} Qty)")
            if top_short_sz:
                reason_parts.append(f"especially in cut sizes {top_short_sz}")
            if top_drag_sub:
                reason_parts.append(f"(major impact in {top_drag_sub})")
            reason = ", ".join(reason_parts) + "."

            action = (
                f"Raise priority indent / IST for {int(short_q):,} Qty"
                + (f" focusing on {top_short_brand}" if top_short_brand else "")
                + (f" and sizes {top_short_sz}" if top_short_sz else "")
                + "; push cross-sell on available stock until replenishment arrives."
            )
        elif old180_q > 0 or exc_q > 0:
            # Aged / stagnant inventory holding back fresh assortment
            reason = (
                f"{name} declined {net_pct}% ({format_rs(gap_rs)}) due to slow fresh-stock rotation — "
                f"{int(exc_q):,} Qty excess inventory (incl. {int(old180_q):,} Qty aged >180 days) locking floor/capital"
                + (f", led by {top_drag_sub}" if top_drag_sub else "")
                + "."
            )
            action = (
                f"Clear {int(old180_q):,} Qty 180+d aged stock via floor display focus, staff incentive, or IST out, "
                f"and induct fresh fast-moving designs in {name}."
            )
        else:
            reason = (
                f"{name} saw {net_pct}% value degrowth ({format_rs(gap_rs)}) with {qty_gap:+,} Qty variance"
                + (f" driven by {top_drag_sub}" if top_drag_sub else "")
                + " amid lower walk-in conversion in this segment."
            )
            action = (
                f"Drive active floor pitching & add-on bundling in {name} during billing to recover {format_rs(abs(gap_rs))} gap."
            )

        row_dict = {"City": store_name}
        if level_col == "SubCategory":
            row_dict["Category Name"] = r["ParentCategory"]
            row_dict["SubCategory Name"] = name
        else:
            row_dict["Category Name"] = name

        row_dict.update(
            {
                f"{ty_yr_label} NET": round(ty_net),
                f"{ty_yr_label} Qty": round(ty_qty),
                f"{ly_yr_label} NET": round(ly_net),
                f"{ly_yr_label} Qty": round(ly_qty),
                "NET %": net_pct,
                "QTY %": qty_pct,
                "GAP": gap_rs,
                "Qty Gap": qty_gap,
                "DE GROWTH REASON": reason,
                "Plan of Action": action,
            }
        )
        rows.append(row_dict)

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values("GAP", ascending=True).reset_index(drop=True)
    return out_df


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
        )
    with u2:
        sales_file = st.file_uploader(
            "2. TY Sales Report (Product Wise Sale - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
        )
    with u3:
        ageing_file = st.file_uploader(
            "3. Product Ageing Report (CSV/Excel)",
            type=["csv", "xlsx", "xls"],
        )

    st.markdown("##### Last Year (LY) Comparison & Analysis Settings")
    u4, u5, u6, u7 = st.columns([1.15, 1.15, 1.05, 1.05])
    with u4:
        ly_stock_file = st.file_uploader(
            "4. LY SOH Report (Optional - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
        )
    with u5:
        ly_sales_file = st.file_uploader(
            "5. LY Sales Report (Optional - CSV/Excel)",
            type=["csv", "xlsx", "xls"],
        )
    with u6:
        analysis_date = st.date_input(
            "📅 Analysis Date",
            value=datetime.date.today(),
        )
        sales_months_divisor = st.number_input("Sales Period (Months)", min_value=1.0, max_value=12.0, value=3.0, step=1.0)
    with u7:
        apparel_target = st.number_input("Clothes & Shoes Target (Mo)", min_value=0.5, max_value=12.0, value=4.0, step=0.5)
        non_apparel_target = st.number_input("Non-Apparel Target (Mo)", min_value=0.5, max_value=12.0, value=2.5, step=0.5)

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

f0, f2, f3, f4, f5, f6 = st.columns([1.15, 1.0, 1.0, 1.0, 0.95, 1.0])
with f0:
    default_store_name = real_stores[0] if len(real_stores) == 1 else "My Store"
    store_display_name = st.text_input("STORE NAME (For Report)", value=default_store_name)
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

f_ageing["Old180Qty"] = np.where(f_ageing["AgeDays"] > 180, f_ageing["SOH"], 0)
f_ageing["Old180MRP"] = np.where(f_ageing["AgeDays"] > 180, f_ageing["StockMRP"], 0)

# ---------------------------------------------------------
# CORE MERGED LINE-LEVEL ENGINE (INCLUDING PRODUCT ID)
# ---------------------------------------------------------
GROUP_KEYS = ["Category", "SubCategory", "Brand", "ProductID", "Product", "AgeGroup", "Gender"]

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
        NetSales=("NetSales", "sum"),
        DiscountAmt=("DiscountAmt", "sum"),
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
# TOP KPI CARDS (8 METRICS)
# ---------------------------------------------------------
tot_soh = merged["SOH"].sum()
tot_soh_mrp = merged["StockMRP"].sum()
tot_sales_qty = merged["SalesQty"].sum()
tot_sales_mrp = merged["SalesMRP"].sum()
tot_net_sales = merged["NetSales"].sum()
tot_disc_amt = merged["DiscountAmt"].sum()
tot_disc_pct = (tot_disc_amt / tot_sales_mrp * 100) if tot_sales_mrp > 0 else 0.0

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

ly_soh_qty = f_ly_stock["SOH"].sum() if not f_ly_stock.empty else 0.0
ly_soh_mrp = f_ly_stock["StockMRP"].sum() if not f_ly_stock.empty else 0.0
ly_sales_qty = f_ly_sales["SalesQty"].sum() if not f_ly_sales.empty else 0.0
ly_sales_mrp = f_ly_sales["SalesMRP"].sum() if not f_ly_sales.empty else 0.0
ly_net_sales = f_ly_sales["NetSales"].sum() if not f_ly_sales.empty else 0.0
ly_disc_amt = f_ly_sales["DiscountAmt"].sum() if not f_ly_sales.empty else 0.0

soh_delta_str = (
    f"{format_rs(tot_soh_mrp)} | {pct_change_safe(tot_soh, ly_soh_qty):+.1f}% vs LY"
    if has_ly_stock and ly_soh_qty > 0
    else f"{format_rs(tot_soh_mrp)} at MRP"
)
sales_delta_str = (
    f"Net: {format_rs(tot_net_sales)} | Disc: {tot_disc_pct:.1f}%"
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
# TABS (9 DEDICATED TABS)
# ---------------------------------------------------------
tab_ov, tab_yoy_stk, tab_yoy_sls, tab_deg, tab_bga, tab_cat, tab_age, tab_staff, tab_act, tab_exp = st.tabs(
    [
        "Overview",
        "TY vs LY Stock",
        "TY vs LY Sales",
        "Degrowth Analysis & Remarks",
        "Brand, Gender & AFS Size",
        "Category & ProductID",
        "Ageing (30/90/180/270/365+)",
        "Salesman Performance",
        "Actions (Guide & Lists)",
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
            fig_cat.add_vline(x=non_apparel_target, line_dash="dash", line_color="#475569", annotation_text=f"Non-App ({non_apparel_target}m)")
            fig_cat.add_vline(x=apparel_target, line_dash="dot", line_color="#1d4ed8", annotation_text=f"Apparel ({apparel_target}m)")
            fig_cat.update_layout(height=420, margin=dict(l=10, r=40, t=20, b=20), xaxis_title="Months of Cover (capped at 15m)")
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No stock data matches the current filters.")

    with col_right:
        st.subheader(f"Key readings ({store_display_name} · {analysis_date_str})")
        top_short_sizes = merged.groupby("AgeGroup")["ShortageQty"].sum().sort_values(ascending=False).head(3)
        short_str = ", ".join([f"**{k}** ({int(v):,} Qty)" for k, v in top_short_sizes.items() if v > 0]) or "None"

        top_exc_sizes = merged.groupby("AgeGroup")["ExcessQty"].sum().sort_values(ascending=False).head(3)
        exc_str = ", ".join([f"**{k}** ({int(v):,} Qty)" for k, v in top_exc_sizes.items() if v > 0]) or "None"

        top_short_cats = merged.groupby("Category")["ShortageMRP"].sum().sort_values(ascending=False).head(3)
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

# ================= TAB 2: TY vs LY STOCK COMPARISON =================
with tab_yoy_stk:
    st.subheader(f"📦 TY vs LY Stock Comparison — {store_display_name} ({analysis_date_str})")

    if not has_ly_stock:
        st.warning("Upload **4. LY SOH Report** above to compare This Year (TY) Stock vs Last Year (LY) Stock.")
        yoy_stk_df = pd.DataFrame()
    else:
        ly_avg_monthly = ly_sales_qty / max(sales_months_divisor, 1.0)
        ly_cover = (ly_soh_qty / ly_avg_monthly) if ly_avg_monthly > 0 else 0.0

        sk1, sk2, sk3, sk4 = st.columns(4)
        sk1.metric("TY vs LY SOH QTY", f"{tot_soh:,.0f} Qty", f"LY: {ly_soh_qty:,.0f} Qty ({pct_change_safe(tot_soh, ly_soh_qty):+.1f}%)")
        sk2.metric("TY vs LY SOH MRP VALUE", format_rs(tot_soh_mrp), f"LY: {format_rs(ly_soh_mrp)} ({pct_change_safe(tot_soh_mrp, ly_soh_mrp):+.1f}%)")
        sk3.metric("TY EXCESS & SHORTAGE QTY", f"+{excess_qty:,.0f} / -{shortage_qty:,.0f}", f"Excess: {format_rs(excess_mrp)} | Short: {format_rs(shortage_mrp)}")
        sk4.metric("STOCK COVER (TY vs LY)", f"{overall_cover:.1f} mo", f"Target: {weighted_target:.1f} mo | LY Cover: {ly_cover:.1f} mo")

        stk_slice = st.radio(
            "🔍 View TY vs LY Stock By:",
            options=["Category", "SubCategory", "Brand", "Gender", "AgeGroup"],
            format_func=lambda x: {"Category": "Category", "SubCategory": "Sub-Category", "Brand": "Brand", "Gender": "Gender", "AgeGroup": "AFS Size / Age"}[x],
            horizontal=True,
            key="stk_yoy_radio",
        )

        ty_k = merged.groupby(stk_slice, as_index=False).agg(
            TY_SOH_Qty=("SOH", "sum"),
            TY_SOH_MRP=("StockMRP", "sum"),
            TY_Monthly_Avg=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
        )
        ly_k = f_ly_stock.groupby(stk_slice, as_index=False).agg(
            LY_SOH_Qty=("SOH", "sum"),
            LY_SOH_MRP=("StockMRP", "sum"),
        )
        yoy_stk_df = ty_k.merge(ly_k, on=stk_slice, how="outer").fillna(0)
        yoy_stk_df["SOH_Qty_Var"] = yoy_stk_df["TY_SOH_Qty"] - yoy_stk_df["LY_SOH_Qty"]
        yoy_stk_df["SOH_Qty_Var_%"] = [pct_change_safe(t, l) for t, l in zip(yoy_stk_df["TY_SOH_Qty"], yoy_stk_df["LY_SOH_Qty"])]
        yoy_stk_df["SOH_MRP_Var_%"] = [pct_change_safe(t, l) for t, l in zip(yoy_stk_df["TY_SOH_MRP"], yoy_stk_df["LY_SOH_MRP"])]
        yoy_stk_df["TY_Cover_Mo"] = np.where(yoy_stk_df["TY_Monthly_Avg"] > 0, yoy_stk_df["TY_SOH_Qty"] / yoy_stk_df["TY_Monthly_Avg"], 0.0)

        if stk_slice == "AgeGroup":
            yoy_stk_df["Rank"] = yoy_stk_df["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
            yoy_stk_df = yoy_stk_df.sort_values("Rank").drop(columns=["Rank"])
        else:
            yoy_stk_df = yoy_stk_df.sort_values("TY_SOH_MRP", ascending=False)

        sc_l, sc_r = st.columns(2)
        top_stk = yoy_stk_df.head(12)
        with sc_l:
            fig_sk1 = go.Figure()
            fig_sk1.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["TY_SOH_Qty"], name="TY SOH Qty", marker_color="#2563eb"))
            fig_sk1.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["LY_SOH_Qty"], name="LY SOH Qty", marker_color="#94a3b8"))
            fig_sk1.update_layout(barmode="group", height=340, title=f"TY vs LY SOH Qty by {stk_slice}", yaxis_title="Qty")
            st.plotly_chart(fig_sk1, use_container_width=True)
        with sc_r:
            fig_sk2 = go.Figure()
            fig_sk2.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["Excess_Qty"], name="Excess Qty", marker_color="#3b82f6"))
            fig_sk2.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["Shortage_Qty"], name="Shortage Qty", marker_color="#dc2626"))
            fig_sk2.update_layout(barmode="group", height=340, title=f"TY Excess vs Shortage Qty by {stk_slice}", yaxis_title="Qty")
            st.plotly_chart(fig_sk2, use_container_width=True)

        st.dataframe(
            yoy_stk_df.style.format(
                {
                    "TY_SOH_Qty": "{:,.0f}",
                    "LY_SOH_Qty": "{:,.0f}",
                    "SOH_Qty_Var": "{:+,.0f}",
                    "SOH_Qty_Var_%": "{:+.1f}%",
                    "TY_SOH_MRP": "Rs. {:,.0f}",
                    "LY_SOH_MRP": "Rs. {:,.0f}",
                    "SOH_MRP_Var_%": "{:+.1f}%",
                    "TY_Monthly_Avg": "{:,.1f}",
                    "TY_Cover_Mo": "{:.1f}",
                    "Target_Qty": "{:,.0f}",
                    "Excess_Qty": "{:,.0f}",
                    "Shortage_Qty": "{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 3: TY vs LY SALES COMPARISON =================
with tab_yoy_sls:
    st.subheader(f"💰 TY vs LY Sales Comparison — MRP, Net Sale & Discount ({analysis_date_str})")

    ly_disc_pct = (ly_disc_amt / ly_sales_mrp * 100) if ly_sales_mrp > 0 else 0.0
    sl1, sl2, sl3, sl4, sl5 = st.columns(5)
    sl1.metric("TY GROSS MRP", format_rs(tot_sales_mrp), f"LY: {format_rs(ly_sales_mrp)} ({pct_change_safe(tot_sales_mrp, ly_sales_mrp):+.1f}%)")
    sl2.metric("TY NET SALE (TOTAL PRICE)", format_rs(tot_net_sales), f"LY: {format_rs(ly_net_sales)} ({pct_change_safe(tot_net_sales, ly_net_sales):+.1f}%)")
    sl3.metric("TY SALES QTY", f"{tot_sales_qty:,.0f} Qty", f"LY: {ly_sales_qty:,.0f} Qty ({pct_change_safe(tot_sales_qty, ly_sales_qty):+.1f}%)")
    sl4.metric("TY DISCOUNT (RS.)", format_rs(tot_disc_amt), f"LY: {format_rs(ly_disc_amt)}")
    sl5.metric("TY DISCOUNT %", f"{tot_disc_pct:.2f}%", f"LY: {ly_disc_pct:.2f}%")

    sls_cat_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Category")
    sls_sub_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "SubCategory")
    sls_brand_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Brand")
    sls_gender_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Gender")
    sls_age_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "AgeGroup")

    # Separate Sub-Tabs inside TY vs LY Sales so Category, Sub-Category, Brand, Gender, and AFS Size/Age × Category are all cleanly accessible
    st_cat, st_sub, st_brd, st_gen, st_age = st.tabs(
        ["1. Category", "2. Sub-Category", "3. Brand", "4. Gender", "5. AFS Size / Age × Category"]
    )

    with st_cat:
        st.markdown("**Category-Wise Sales (TY vs LY — Gross MRP, Net Sale & Discount)**")
        st.dataframe(format_sales_yoy_styler(sls_cat_yoy), use_container_width=True, hide_index=True)

    with st_sub:
        st.markdown("**Sub-Category-Wise Sales (TY vs LY — Gross MRP, Net Sale & Discount)**")
        st.dataframe(format_sales_yoy_styler(sls_sub_yoy), use_container_width=True, hide_index=True)

    with st_brd:
        st.markdown("**Brand-Wise Sales (TY vs LY — Gross MRP, Net Sale & Discount)**")
        st.dataframe(format_sales_yoy_styler(sls_brand_yoy), use_container_width=True, hide_index=True)

    with st_gen:
        st.markdown("**Gender-Wise Sales (TY vs LY — Gross MRP, Net Sale & Discount)**")
        st.dataframe(format_sales_yoy_styler(sls_gender_yoy), use_container_width=True, hide_index=True)

    with st_age:
        st.markdown("**AFS Size / Age-Wise Sales (TY vs LY — Gross MRP, Net Sale & Discount)**")
        st.dataframe(format_sales_yoy_styler(sls_age_yoy), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("**Category × AFS Size / Age Matrix (Har Category Mein Kis Age/Size Ki Kitni Qty Biki)**")
        if not f_sales.empty:
            age_cat_piv = pd.pivot_table(
                f_sales,
                values="SalesQty",
                index="AgeGroup",
                columns="Category",
                aggfunc="sum",
                fill_value=0,
            )
            ordered_idx = [a for a in AGE_ORDER if a in age_cat_piv.index] + [a for a in age_cat_piv.index if a not in AGE_ORDER]
            age_cat_piv = age_cat_piv.reindex(ordered_idx)
            age_cat_piv["Total_Qty"] = age_cat_piv.sum(axis=1)
            st.dataframe(age_cat_piv.style.format("{:,.0f}"), use_container_width=True)

# ================= DEGROWTH ANALYSIS & REMARKS =================
ty_yr_lbl = str(analysis_date.year)
ly_yr_lbl = str(analysis_date.year - 1)
deg_cat_df = build_degrowth_analysis(
    "Category", store_display_name, f_sales, f_ly_sales, merged, f_stock, f_ly_stock, f_ageing, ty_yr_lbl, ly_yr_lbl
)
deg_sub_df = build_degrowth_analysis(
    "SubCategory", store_display_name, f_sales, f_ly_sales, merged, f_stock, f_ly_stock, f_ageing, ty_yr_lbl, ly_yr_lbl
)

with tab_deg:
    st.subheader(f"📉 Category & Sub-Category Degrowth Analysis ({store_display_name})")
    if not has_ly_sales:
        st.warning("Upload **5. LY Sales Report** above to populate LY values, GAPs, and genuine data-backed degrowth reasons.")

    deg_filter = st.radio(
        "Show Rows:",
        options=["Degrowth Only (Negative GAP)", "All Categories / Sub-Categories"],
        horizontal=True,
    )
    disp_deg_cat = deg_cat_df[deg_cat_df["GAP"] < 0] if (deg_filter.startswith("Degrowth") and not deg_cat_df.empty) else deg_cat_df
    disp_deg_sub = deg_sub_df[deg_sub_df["GAP"] < 0] if (deg_filter.startswith("Degrowth") and not deg_sub_df.empty) else deg_sub_df

    st.markdown("**1. Category-Level Degrowth Analysis & Plan of Action**")
    st.dataframe(
        disp_deg_cat.style.format(
            {
                f"{ty_yr_lbl} NET": "{:,.0f}",
                f"{ty_yr_lbl} Qty": "{:,.0f}",
                f"{ly_yr_lbl} NET": "{:,.0f}",
                f"{ly_yr_lbl} Qty": "{:,.0f}",
                "NET %": "{:+.0f}%",
                "QTY %": "{:+.0f}%",
                "GAP": "{:+,.0f}",
                "Qty Gap": "{:+,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**2. Sub-Category-Level Degrowth Analysis & Plan of Action**")
    st.dataframe(
        disp_deg_sub.style.format(
            {
                f"{ty_yr_lbl} NET": "{:,.0f}",
                f"{ty_yr_lbl} Qty": "{:,.0f}",
                f"{ly_yr_lbl} NET": "{:,.0f}",
                f"{ly_yr_lbl} Qty": "{:,.0f}",
                "NET %": "{:+.0f}%",
                "QTY %": "{:+.0f}%",
                "GAP": "{:+,.0f}",
                "Qty Gap": "{:+,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 4: BRAND, GENDER & AFS SIZE =================
with tab_bga:
    st.subheader("🏷️ Brand, Gender & AFS Size / Age-Group Stock Gap")

    st.markdown("### 1. Brand-Wise Stock Gap & Sales")
    brand_tbl = (
        merged.groupby("Brand", as_index=False)
        .agg(
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Net_Sales=("NetSales", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    brand_tbl["Cover_Mo"] = np.where(brand_tbl["Monthly_Avg_Qty"] > 0, brand_tbl["SOH_Qty"] / brand_tbl["Monthly_Avg_Qty"], 0.0)
    brand_tbl["Sales_Share_%"] = np.where(tot_net_sales > 0, brand_tbl["Net_Sales"] / tot_net_sales * 100, 0.0)
    brand_tbl["SOH_Share_%"] = np.where(tot_soh_mrp > 0, brand_tbl["SOH_MRP"] / tot_soh_mrp * 100, 0.0)
    brand_tbl = brand_tbl.sort_values("Net_Sales", ascending=False)

    st.dataframe(
        brand_tbl.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Net_Sales": "Rs. {:,.0f}",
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
            Net_Sales=("NetSales", "sum"),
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
    gender_tbl = gender_tbl.sort_values("Net_Sales", ascending=False)
    st.dataframe(
        gender_tbl.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Net_Sales": "Rs. {:,.0f}",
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

# ================= TAB 5: CATEGORY, SUB-CATEGORY & PRODUCT ID =================
with tab_cat:
    st.subheader("Category, Sub-Category & ProductID Complete Analysis")
    div_m = max(sales_months_divisor, 1.0)
    cat_sub = (
        merged.groupby(["Category", "SubCategory"], as_index=False)
        .agg(
            SOH_Qty=("SOH", "sum"),
            SOH_MRP=("StockMRP", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Gross_MRP=("SalesMRP", "sum"),
            Net_Sales=("NetSales", "sum"),
            Discount_Rs=("DiscountAmt", "sum"),
            Monthly_Avg_Qty=("MonthlyRunRate", "sum"),
            Target_Qty=("TargetQty", "sum"),
            Shortage_Qty=("ShortageQty", "sum"),
            Shortage_MRP=("ShortageMRP", "sum"),
            Excess_Qty=("ExcessQty", "sum"),
            Excess_MRP=("ExcessMRP", "sum"),
        )
    )
    cat_sub["Monthly_Avg_MRP"] = cat_sub["Gross_MRP"] / div_m
    cat_sub["Monthly_Avg_Net_Sale"] = cat_sub["Net_Sales"] / div_m
    cat_sub["Discount_%"] = np.where(cat_sub["Gross_MRP"] > 0, cat_sub["Discount_Rs"] / cat_sub["Gross_MRP"] * 100, 0.0)
    cat_sub["Cover_Months"] = np.where(cat_sub["Monthly_Avg_Qty"] > 0, cat_sub["SOH_Qty"] / cat_sub["Monthly_Avg_Qty"], 0.0)
    cat_sub = cat_sub[
        [
            "Category", "SubCategory", "SOH_Qty", "SOH_MRP",
            "Sales_Qty", "Gross_MRP", "Net_Sales", "Discount_Rs", "Discount_%",
            "Monthly_Avg_Qty", "Monthly_Avg_MRP", "Monthly_Avg_Net_Sale",
            "Cover_Months", "Target_Qty", "Shortage_Qty", "Shortage_MRP", "Excess_Qty", "Excess_MRP",
        ]
    ].sort_values("Net_Sales", ascending=False)

    st.caption("Note: Monthly_Avg_Qty, Monthly_Avg_MRP & Monthly_Avg_Net_Sale pehle nikale gaye hain; Target_Qty usi Monthly_Avg_Qty ke hisaab se calculate hota hai. Shortage & Excess SKU/Size level ka sum hai.")
    st.dataframe(
        cat_sub.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Gross_MRP": "Rs. {:,.0f}",
                "Net_Sales": "Rs. {:,.0f}",
                "Discount_Rs": "Rs. {:,.0f}",
                "Discount_%": "{:.1f}%",
                "Monthly_Avg_Qty": "{:,.1f}",
                "Monthly_Avg_MRP": "Rs. {:,.0f}",
                "Monthly_Avg_Net_Sale": "Rs. {:,.0f}",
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

    st.divider()
    st.markdown("### 🔎 ProductID-Level Complete Stock & Sales Analysis")
    pc1, pc2, pc3 = st.columns([1.2, 1.2, 1.5])
    with pc1:
        pid_cat = st.selectbox("Select Category (ProductID View)", ["All Categories"] + sorted(merged["Category"].unique()))
    sub_opts = sorted(merged[merged["Category"] == pid_cat]["SubCategory"].unique()) if pid_cat != "All Categories" else sorted(merged["SubCategory"].unique())
    with pc2:
        pid_sub = st.selectbox("Select Sub-Category (ProductID View)", ["All Sub-Categories"] + sub_opts)
    with pc3:
        pid_search = st.text_input("Search ProductID or Product Name", value="")

    pid_view = merged.copy()
    if pid_cat != "All Categories":
        pid_view = pid_view[pid_view["Category"] == pid_cat]
    if pid_sub != "All Sub-Categories":
        pid_view = pid_view[pid_view["SubCategory"] == pid_sub]
    if pid_search.strip():
        q = pid_search.strip().lower()
        pid_view = pid_view[
            pid_view["ProductID"].astype(str).str.lower().str.contains(q, na=False)
            | pid_view["Product"].astype(str).str.lower().str.contains(q, na=False)
        ]

    pid_analysis_df = (
        pid_view[
            [
                "ProductID",
                "Product",
                "Category",
                "SubCategory",
                "Brand",
                "Gender",
                "AgeGroup",
                "UnitMRP",
                "SOH",
                "StockMRP",
                "SalesQty",
                "SalesMRP",
                "NetSales",
                "DiscountAmt",
                "MonthlyRunRate",
                "CoverMonths",
                "TargetQty",
                "ShortageQty",
                "ExcessQty",
                "Status",
            ]
        ]
        .rename(
            columns={
                "AgeGroup": "AFS_Size",
                "SOH": "SOH_Qty",
                "StockMRP": "SOH_MRP",
                "SalesQty": "Sales_Qty",
                "SalesMRP": "Gross_MRP",
                "NetSales": "Net_Sales",
                "DiscountAmt": "Discount_Rs",
                "MonthlyRunRate": "Monthly_Avg_Qty",
                "CoverMonths": "Cover_Mo",
            }
        )
        .sort_values(["Net_Sales", "SOH_MRP"], ascending=False)
    )
    pid_analysis_df["Discount_%"] = np.where(
        pid_analysis_df["Gross_MRP"] > 0, pid_analysis_df["Discount_Rs"] / pid_analysis_df["Gross_MRP"] * 100, 0.0
    )

    st.caption(f"Showing top 300 of {len(pid_analysis_df):,} ProductIDs (Full list is included in Excel Export).")
    st.dataframe(
        pid_analysis_df.head(300).style.format(
            {
                "UnitMRP": "Rs. {:,.0f}",
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Gross_MRP": "Rs. {:,.0f}",
                "Net_Sales": "Rs. {:,.0f}",
                "Discount_Rs": "Rs. {:,.0f}",
                "Discount_%": "{:.1f}%",
                "Monthly_Avg_Qty": "{:,.1f}",
                "Cover_Mo": "{:.1f}",
                "Target_Qty": "{:,.0f}",
                "Shortage_Qty": "{:,.0f}",
                "Excess_Qty": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ================= TAB 6: AGEING (30/90/180/270/365+) & SALE CONTRIBUTION =================
with tab_age:
    st.subheader("⏳ Ageing Analysis (30+, 90+, 180+, 270+, 365+ Days) & Sale Contribution")
    if not has_separate_ageing:
        st.warning("Upload **3. Product Ageing Report** above for accurate ageing buckets.")

    # Map Sales by ProductID onto Ageing rows so we see Sale Contribution of each Ageing Bucket
    sls_by_pid = f_sales.groupby("ProductID", as_index=False).agg(Sales_Qty=("SalesQty", "sum"), Net_Sales=("NetSales", "sum"))
    age_pids = {p for p in f_ageing["ProductID"].unique() if p != ""}

    # Assign each ProductID in ageing to its max AgeDays bucket to avoid double-counting sales
    pid_age_max = f_ageing[f_ageing["ProductID"] != ""].groupby("ProductID", as_index=False)["AgeDays"].max()
    pid_age_max["AgeBucket"] = pid_age_max["AgeDays"].apply(age_days_to_bucket)
    pid_sales_bucket = pid_age_max.merge(sls_by_pid, on="ProductID", how="left").fillna(0)

    age_b_stk = f_ageing.groupby("AgeBucket", as_index=False).agg(SOH_Qty=("SOH", "sum"), Stock_MRP=("StockMRP", "sum"))
    age_b_sls = pid_sales_bucket.groupby("AgeBucket", as_index=False).agg(Sales_Qty=("Sales_Qty", "sum"), Net_Sales=("Net_Sales", "sum"))

    age_b_df = age_b_stk.merge(age_b_sls, on="AgeBucket", how="outer").fillna(0)
    age_b_df["Rank"] = age_b_df["AgeBucket"].apply(lambda x: BUCKET_ORDER.index(x) if x in BUCKET_ORDER else 99)
    age_b_df = age_b_df.sort_values("Rank").drop(columns=["Rank"])

    tot_age_qty = age_b_df["SOH_Qty"].sum()
    tot_age_mrp = age_b_df["Stock_MRP"].sum()
    age_b_df["SOH_Share_%"] = np.where(tot_age_qty > 0, age_b_df["SOH_Qty"] / tot_age_qty * 100, 0.0)
    age_b_df["Sale_Qty_Contrib_%"] = np.where(tot_sales_qty > 0, age_b_df["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    age_b_df["Sale_Val_Contrib_%"] = np.where(tot_net_sales > 0, age_b_df["Net_Sales"] / tot_net_sales * 100, 0.0)
    age_b_df["Ageing_Sell_Through_%"] = np.where((age_b_df["SOH_Qty"] + age_b_df["Sales_Qty"]) > 0, age_b_df["Sales_Qty"] / (age_b_df["SOH_Qty"] + age_b_df["Sales_Qty"]) * 100, 0.0)

    # Cumulative Threshold Table: 30 Days+, 90 Days+, 180 Days+, 270 Days+, 365 Days+
    cum_rows = []
    for thresh in [30, 90, 180, 270, 365]:
        sub_stk = f_ageing[f_ageing["AgeDays"] > thresh]
        t_pids = {p for p in sub_stk["ProductID"].unique() if p != ""}
        sub_sls = f_sales[f_sales["ProductID"].isin(t_pids)] if t_pids else f_sales.iloc[0:0]
        s_qty = sub_stk["SOH"].sum()
        s_mrp = sub_stk["StockMRP"].sum()
        sl_qty = sub_sls["SalesQty"].sum()
        sl_net = sub_sls["NetSales"].sum()
        cum_rows.append(
            {
                "Ageing_Threshold": f"{thresh} Days+ (> {thresh}d)",
                "SOH_Qty": s_qty,
                "SOH_MRP": s_mrp,
                "SOH_Share_%": (s_qty / tot_age_qty * 100) if tot_age_qty > 0 else 0.0,
                "Sales_Qty": sl_qty,
                "Sale_Qty_Contrib_%": (sl_qty / tot_sales_qty * 100) if tot_sales_qty > 0 else 0.0,
                "Net_Sales": sl_net,
                "Sale_Val_Contrib_%": (sl_net / tot_net_sales * 100) if tot_net_sales > 0 else 0.0,
                "Ageing_Sell_Through_%": (sl_qty / (s_qty + sl_qty) * 100) if (s_qty + sl_qty) > 0 else 0.0,
            }
        )
    cum_age_df = pd.DataFrame(cum_rows)

    st.markdown("**Cumulative Ageing Thresholds (30+, 90+, 180+, 270+, 365+ Days) & Sale Contribution**")
    st.dataframe(
        cum_age_df.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "SOH_MRP": "Rs. {:,.0f}",
                "SOH_Share_%": "{:.1f}%",
                "Sales_Qty": "{:,.0f}",
                "Sale_Qty_Contrib_%": "{:.1f}%",
                "Net_Sales": "Rs. {:,.0f}",
                "Sale_Val_Contrib_%": "{:.1f}%",
                "Ageing_Sell_Through_%": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    c_a1, c_a2 = st.columns(2)
    with c_a1:
        fig_b = px.bar(age_b_df, x="AgeBucket", y="SOH_Qty", text_auto=True, title="Stock Qty by Ageing Bucket", color="AgeBucket")
        st.plotly_chart(fig_b, use_container_width=True)
    with c_a2:
        st.markdown("**Bucket-Wise Stock & Sale Contribution**")
        st.dataframe(
            age_b_df.style.format(
                {
                    "SOH_Qty": "{:,.0f}",
                    "Stock_MRP": "Rs. {:,.0f}",
                    "SOH_Share_%": "{:.1f}%",
                    "Sales_Qty": "{:,.0f}",
                    "Sale_Qty_Contrib_%": "{:.1f}%",
                    "Net_Sales": "Rs. {:,.0f}",
                    "Sale_Val_Contrib_%": "{:.1f}%",
                    "Ageing_Sell_Through_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("**Sold Items Not Found in Ageing File (Sold-Through / Missing ProductIDs)**")
    age_prods = set(f_ageing["Product"].unique())
    not_in_age_mask = ~f_sales["ProductID"].isin(age_pids) if age_pids else ~f_sales["Product"].isin(age_prods)

    sold_not_in_age_df = (
        f_sales[not_in_age_mask]
        .groupby(["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender"], as_index=False)
        .agg(Sales_Qty=("SalesQty", "sum"), Gross_MRP=("SalesMRP", "sum"), Net_Sales=("NetSales", "sum"))
        .sort_values("Net_Sales", ascending=False)
    )
    if not f_stock.empty and not sold_not_in_age_df.empty:
        stk_pid_map = f_stock.groupby("ProductID")["SOH"].sum().to_dict()
        sold_not_in_age_df["Current_SOH_Qty"] = sold_not_in_age_df["ProductID"].map(stk_pid_map).fillna(0)
    else:
        sold_not_in_age_df["Current_SOH_Qty"] = 0
    sold_not_in_age_df["Sale_Contrib_%"] = np.where(tot_net_sales > 0, sold_not_in_age_df["Net_Sales"] / tot_net_sales * 100, 0.0)

    if not sold_not_in_age_df.empty:
        st.caption(
            f"{len(sold_not_in_age_df):,} sold ProductIDs ({sold_not_in_age_df['Sales_Qty'].sum():,.0f} Qty | {format_rs(sold_not_in_age_df['Net_Sales'].sum())} | {sold_not_in_age_df['Sale_Contrib_%'].sum():.1f}% of Total Net Sales) are not in the Ageing file."
        )
        st.dataframe(
            sold_not_in_age_df.head(200).style.format(
                {
                    "Sales_Qty": "{:,.0f}",
                    "Gross_MRP": "Rs. {:,.0f}",
                    "Net_Sales": "Rs. {:,.0f}",
                    "Current_SOH_Qty": "{:,.0f}",
                    "Sale_Contrib_%": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("All sold items are present in the uploaded Ageing file.")

# ================= TAB 7: SALESMAN PERFORMANCE =================
with tab_staff:
    st.subheader("🧑‍💼 Salesman Performance — KPIs, Ranking & Unified Category Contribution")

    staff_sales_df = f_sales.copy()
    has_valid_dates = staff_sales_df["BillDate"].notna().any()

    sc1, sc2, sc3, sc4 = st.columns([1.1, 1.1, 1.1, 1.3])
    with sc1:
        staff_list = sorted({str(x) for x in staff_sales_df["Salesman"].unique() if pd.notna(x)})
        selected_staff = st.selectbox("🔍 Salesman", options=["All Salesmen"] + staff_list, index=0)
    with sc2:
        staff_cat_opts = sorted({str(x) for x in staff_sales_df["Category"].unique() if pd.notna(x)})
        selected_staff_cat = st.selectbox("🏷️ Category Filter", options=["All Categories"] + staff_cat_opts, index=0)
    with sc3:
        time_freq = st.radio("📅 Trend View", options=["Daily", "Weekly", "Monthly", "Quarterly"], horizontal=True)
    with sc4:
        selected_days = int(sales_months_divisor * 30)
        pro_rata_months = float(sales_months_divisor)
        if has_valid_dates:
            min_d = staff_sales_df["BillDate"].min().date()
            max_d = staff_sales_df["BillDate"].max().date()
            date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
            if isinstance(date_range, tuple) and len(date_range) == 2:
                d_start, d_end = date_range[0], date_range[1]
                staff_sales_df = staff_sales_df[
                    (staff_sales_df["BillDate"].dt.date >= d_start)
                    & (staff_sales_df["BillDate"].dt.date <= d_end)
                ]
            else:
                d_start, d_end = min_d, max_d

            selected_days = max(1, (d_end - d_start).days + 1)
            # Exact calendar pro-rata months (handles < 1 month day-wise AND multi-month ranges accurately)
            cur = datetime.date(d_start.year, d_start.month, 1)
            end_m = datetime.date(d_end.year, d_end.month, 1)
            pro_rata_months = 0.0
            while cur <= end_m:
                dim = calendar.monthrange(cur.year, cur.month)[1]
                m_start = max(d_start, cur)
                m_end = min(d_end, datetime.date(cur.year, cur.month, dim))
                pro_rata_months += max(0, (m_end - m_start).days + 1) / dim
                cur = datetime.date(cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1)

    if selected_staff_cat != "All Categories":
        staff_sales_df = staff_sales_df[staff_sales_df["Category"] == selected_staff_cat]

    # Target Input & Auto Staff-Count + Day-Wise Pro-Rata Bifurcation
    active_staff_in_period = [s for s in staff_sales_df["Salesman"].unique() if str(s).strip().lower() not in ("unassigned", "nan", "")]
    auto_staff_cnt = max(1, len(active_staff_in_period) if active_staff_in_period else staff_sales_df["Salesman"].nunique())

    tg1, tg2, tg3 = st.columns([1.2, 1.0, 1.0])
    with tg1:
        target_input_mode = st.radio(
            "🎯 Target Input Type",
            options=["Monthly Store Target (Auto Day-Wise)", "Total Period Store Target"],
            horizontal=True,
        )
    with tg2:
        store_target_input = st.number_input(
            "Enter Store Target (Rs.)",
            min_value=0.0,
            value=1500000.0,
            step=50000.0,
            help="Enter monthly target (automatically prorated by selected days) or total period target.",
        )
    with tg3:
        staff_count_for_target = st.number_input(
            "Total Staff Count (Equal Split)",
            min_value=1,
            max_value=100,
            value=int(auto_staff_cnt),
            step=1,
        )

    if target_input_mode == "Monthly Store Target (Auto Day-Wise)":
        store_period_target = store_target_input * pro_rata_months
    else:
        store_period_target = store_target_input

    per_staff_target = store_period_target / max(int(staff_count_for_target), 1)
    store_period_net = staff_sales_df["NetSales"].sum()
    store_period_qty = staff_sales_df["SalesQty"].sum()
    store_ach_pct = (store_period_net / store_period_target * 100) if store_period_target > 0 else 0.0

    st.info(
        f"📅 Period: **{selected_days} days** ({pro_rata_months:.2f} mo) | "
        f"🏬 Store Target: **{format_rs(store_period_target)}** (Ach: **{store_ach_pct:.1f}%**) | "
        f"👥 Staff Count: **{int(staff_count_for_target)}** | "
        f"👤 Per-Staff Target: **{format_rs(per_staff_target)}**"
    )

    staff_leaderboard = (
        staff_sales_df.groupby("Salesman", as_index=False)
        .agg(
            Gross_MRP_Rs=("SalesMRP", "sum"),
            Net_Sales_Rs=("NetSales", "sum"),
            Discount_Rs=("DiscountAmt", "sum"),
            Sales_Qty=("SalesQty", "sum"),
            Unique_Bills=("BillNo", lambda x: x[x != ""].nunique() if (x != "").any() else len(x)),
        )
        .sort_values("Net_Sales_Rs", ascending=False)
        .reset_index(drop=True)
    )
    staff_leaderboard.insert(0, "Rank", range(1, len(staff_leaderboard) + 1))
    staff_leaderboard["Target_Rs"] = per_staff_target
    staff_leaderboard["Ach_%"] = np.where(
        per_staff_target > 0, staff_leaderboard["Net_Sales_Rs"] / per_staff_target * 100, 0.0
    )
    staff_leaderboard["Store_Share_%"] = np.where(
        store_period_net > 0, staff_leaderboard["Net_Sales_Rs"] / store_period_net * 100, 0.0
    )
    staff_leaderboard["UPT"] = np.where(
        staff_leaderboard["Unique_Bills"] > 0, staff_leaderboard["Sales_Qty"] / staff_leaderboard["Unique_Bills"], 0.0
    )
    staff_leaderboard["AVPT_Rs"] = np.where(
        staff_leaderboard["Unique_Bills"] > 0, staff_leaderboard["Net_Sales_Rs"] / staff_leaderboard["Unique_Bills"], 0.0
    )
    staff_leaderboard["ASP_Rs"] = np.where(
        staff_leaderboard["Sales_Qty"] > 0, staff_leaderboard["Net_Sales_Rs"] / staff_leaderboard["Sales_Qty"], 0.0
    )

    if selected_staff != "All Salesmen":
        view_df = staff_sales_df[staff_sales_df["Salesman"] == selected_staff].copy()
        ind_net = view_df["NetSales"].sum()
        ind_mrp = view_df["SalesMRP"].sum()
        ind_qty = view_df["SalesQty"].sum()
        ind_ach = (ind_net / per_staff_target * 100) if per_staff_target > 0 else 0.0
        ind_share = (ind_net / store_period_net * 100) if store_period_net > 0 else 0.0
        ind_bills = view_df["BillNo"][view_df["BillNo"] != ""].nunique() if (view_df["BillNo"] != "").any() else len(view_df)
        ind_upt = (ind_qty / ind_bills) if ind_bills > 0 else 0.0
        ind_avpt = (ind_net / ind_bills) if ind_bills > 0 else 0.0
        ind_asp = (ind_net / ind_qty) if ind_qty > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{selected_staff} — NET SALE", format_rs(ind_net), f"Target: {format_rs(per_staff_target)} | Ach: {ind_ach:.1f}%")
        m2.metric("QTY & UNIQUE BILLS", f"{ind_qty:,.0f} Qty", f"Bills: {ind_bills:,} | Share: {ind_share:.1f}%")
        m3.metric("UPT & AVPT", f"UPT: {ind_upt:.2f}", f"AVPT: {format_rs(ind_avpt)}")
        m4.metric("ASP & GROSS MRP", format_rs(ind_asp), f"Gross MRP: {format_rs(ind_mrp)}")
    else:
        view_df = staff_sales_df.copy()

    # Unified Single-Sheet Staff × Category Matrix (Net Sale Rs. + Contribution %)
    st.markdown("**1. Salesman Overall Ranking, Target Ach % & Retail KPIs (UPT, AVPT, ASP)**")
    st.dataframe(
        staff_leaderboard.style.format(
            {
                "Gross_MRP_Rs": "Rs. {:,.0f}",
                "Net_Sales_Rs": "Rs. {:,.0f}",
                "Discount_Rs": "Rs. {:,.0f}",
                "Target_Rs": "Rs. {:,.0f}",
                "Ach_%": "{:.1f}%",
                "Sales_Qty": "{:,.0f}",
                "Unique_Bills": "{:,}",
                "Store_Share_%": "{:.1f}%",
                "UPT": "{:.2f}",
                "AVPT_Rs": "Rs. {:,.0f}",
                "ASP_Rs": "Rs. {:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Single Unified Table combining Staff Totals + Target/Ach% + Individual Category Net Sale & Contribution %
    staff_cat_raw = staff_sales_df.groupby(["Salesman", "Category"], as_index=False).agg(
        Net_Sales=("NetSales", "sum"),
        Sales_Qty=("SalesQty", "sum"),
    )
    piv_net = staff_cat_raw.pivot(index="Salesman", columns="Category", values="Net_Sales").fillna(0)
    staff_totals = piv_net.sum(axis=1)
    piv_pct = piv_net.div(staff_totals.replace(0, np.nan), axis=0).fillna(0) * 100

    unified_staff_df = staff_leaderboard[["Rank", "Salesman", "Target_Rs", "Net_Sales_Rs", "Ach_%", "Store_Share_%", "Sales_Qty", "Unique_Bills", "UPT", "AVPT_Rs", "ASP_Rs"]].copy()
    for cat_col in piv_net.columns:
        unified_staff_df[f"{cat_col}_Net_Rs"] = unified_staff_df["Salesman"].map(piv_net[cat_col]).fillna(0)
        unified_staff_df[f"{cat_col}_Contrib_%"] = unified_staff_df["Salesman"].map(piv_pct[cat_col]).fillna(0)

    if selected_staff != "All Salesmen":
        unified_display = unified_staff_df[unified_staff_df["Salesman"] == selected_staff]
    else:
        unified_display = unified_staff_df

    st.markdown("**2. Unified Salesman × Category Contribution (All Staff & Categories in One Sheet)**")
    fmt_unified = {
        "Target_Rs": "Rs. {:,.0f}",
        "Net_Sales_Rs": "Rs. {:,.0f}",
        "Ach_%": "{:.1f}%",
        "Store_Share_%": "{:.1f}%",
        "Sales_Qty": "{:,.0f}",
        "Unique_Bills": "{:,}",
        "UPT": "{:.2f}",
        "AVPT_Rs": "Rs. {:,.0f}",
        "ASP_Rs": "Rs. {:,.0f}",
    }
    for cat_col in piv_net.columns:
        fmt_unified[f"{cat_col}_Net_Rs"] = "Rs. {:,.0f}"
        fmt_unified[f"{cat_col}_Contrib_%"] = "{:.1f}%"
    st.dataframe(unified_display.style.format(fmt_unified), use_container_width=True, hide_index=True)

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

    ch_l, ch_r = st.columns([1.25, 1])
    with ch_l:
        st.markdown(f"**{time_freq} Net Sales Trend ({selected_staff})**")
        trend_df = (
            view_df.groupby(["PeriodLabel", "Salesman"] if selected_staff == "All Salesmen" else ["PeriodLabel"], as_index=False)
            .agg(Net_Sales=("NetSales", "sum"))
            .sort_values("PeriodLabel")
        )
        fig_trend = px.bar(
            trend_df,
            x="PeriodLabel",
            y="Net_Sales",
            color="Salesman" if selected_staff == "All Salesmen" else None,
            barmode="stack",
            labels={"PeriodLabel": time_freq, "Net_Sales": "Net Sales (Rs.)"},
        )
        fig_trend.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_trend, use_container_width=True)
    with ch_r:
        cat_c_df = view_df.groupby("Category", as_index=False).agg(Net_Sales=("NetSales", "sum")).sort_values("Net_Sales", ascending=False)
        if not cat_c_df.empty:
            fig_cp = px.pie(cat_c_df, values="Net_Sales", names="Category", hole=0.45, title=f"Category Share ({selected_staff})")
            fig_cp.update_layout(height=330, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_cp, use_container_width=True)

# ================= TAB 8: ACTIONS (WITH DETAILED GUIDE) =================
with tab_act:
    st.subheader("🎯 Action Guide: Excess, Shortage & Liquidation Explained")
    st.markdown(
        f"""
        <div class="reading-box">
        <ul>
            <li><b>Stock Cover (Months):</b> Current SOH Qty ÷ Avg Monthly Sales Qty. Target Cover is <b>{apparel_target} months</b> for Clothes &amp; Shoes and <b>{non_apparel_target} months</b> for Non-Apparel.</li>
            <li><b>Shortage (Replenishment / Indent):</b> Jab aapka Current SOH aapke Target Stock se kam hota hai (<i>Target Qty − SOH Qty</i>). Ismein <b>Stockout (0 SOH)</b> aur <b>Low (&lt;1 mo)</b> items sabse pehle indent ya IST (Inter-Store Transfer) se mangwane chahiye.</li>
            <li><b>Excess (Overstock):</b> Jab Current SOH aapke Target Stock se zyada hota hai (<i>SOH Qty − Target Qty</i>). Is par nayi purchasing/indent rokni chahiye aur agar <b>180+ days aged</b> hai toh discount/scheme ya IST out karna chahiye.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    c_act1, c_act2 = st.columns(2)
    with c_act1:
        st.subheader("🚨 Priority Replenishment / Indent List (Shortage)")
        reorder_df = (
            merged[merged["ShortageQty"] > 0]
            .sort_values(["ShortageMRP", "MonthlyRunRate"], ascending=False)[
                ["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "MonthlyRunRate", "TargetQty", "ShortageQty", "ShortageMRP", "Status"]
            ]
            .rename(columns={"SOH": "SOH_Qty", "MonthlyRunRate": "Monthly_Avg_Qty"})
        )
        reorder_df["Recommended_Action"] = np.where(
            reorder_df["SOH_Qty"] == 0,
            "Urgent Indent / IST In (0 SOH Stockout)",
            "Replenish to Target Cover",
        )
        st.dataframe(reorder_df.head(150), use_container_width=True, hide_index=True)

    with c_act2:
        st.subheader("📦 Overstock & 180+ Days Liquidation List (Excess)")
        excess_df = (
            merged[(merged["ExcessQty"] > 0) | (merged["Old180Qty"] > 0)]
            .sort_values(["Old180MRP", "ExcessMRP"], ascending=False)[
                ["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "Old180Qty", "ExcessQty", "ExcessMRP", "Status"]
            ]
            .rename(columns={"SOH": "SOH_Qty"})
        )
        excess_df["Recommended_Action"] = np.where(
            excess_df["Old180Qty"] > 0,
            "180+ Days Aged — Discount / IST Out",
            "Overstock — Hold Fresh Indent",
        )
        st.dataframe(excess_df.head(150), use_container_width=True, hide_index=True)

# ================= TAB 9: EXPORT & EMAIL =================
with tab_exp:
    st.subheader(f"📥 Download Multi-Sheet Excel Report ({store_display_name} · {analysis_date_str})")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        summary_sheet = pd.DataFrame(
            {
                "Metric": [
                    "Store Name",
                    "Analysis Date",
                    "Stock on Hand (Qty)",
                    "Stock on Hand (MRP in Rs.)",
                    "Period Sales (Qty)",
                    "Period Gross MRP (Rs.)",
                    "Period Net Sales (TotalPrice Rs.)",
                    "Period Discount (Rs.)",
                    "Period Discount (%)",
                    "Avg Monthly Sales (Qty)",
                    "Current Stock Cover (Months)",
                    "Weighted Target Cover (Months)",
                    "Excess Over Target (Qty)",
                    "Excess Over Target (MRP in Rs.)",
                    "Shortage vs Target (Qty)",
                    "Shortage vs Target (MRP in Rs.)",
                    "Stockout Lines (0 SOH)",
                    "No-Sales Stock (Qty)",
                    "180+ Days Aged Stock (Qty)",
                    "180+ Days Aged Stock (MRP in Rs.)",
                    "LY Sales (Qty)",
                    "LY Net Sales (Rs.)",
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
                    tot_net_sales,
                    tot_disc_amt,
                    round(tot_disc_pct, 2),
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
                    ly_net_sales,
                    ly_soh_qty,
                    ly_soh_mrp,
                ],
            }
        )
        summary_sheet.to_excel(writer, sheet_name="Executive_Summary", index=False)
        if not yoy_stk_df.empty:
            yoy_stk_df.to_excel(writer, sheet_name="TY_vs_LY_Stock", index=False)
        sls_cat_yoy.to_excel(writer, sheet_name="Sales_TY_LY_Category", index=False)
        sls_sub_yoy.to_excel(writer, sheet_name="Sales_TY_LY_SubCategory", index=False)
        sls_brand_yoy.to_excel(writer, sheet_name="Sales_TY_LY_Brand", index=False)
        sls_gender_yoy.to_excel(writer, sheet_name="Sales_TY_LY_Gender", index=False)
        sls_age_yoy.to_excel(writer, sheet_name="Sales_TY_LY_AFS_Size", index=False)
        deg_cat_only = deg_cat_df[deg_cat_df["GAP"] < 0] if not deg_cat_df.empty else deg_cat_df
        deg_sub_only = deg_sub_df[deg_sub_df["GAP"] < 0] if not deg_sub_df.empty else deg_sub_df
        deg_cat_only.to_excel(writer, sheet_name="Degrowth_Category", index=False)
        deg_sub_only.to_excel(writer, sheet_name="Degrowth_SubCategory", index=False)

        # Apply matching color headers & wrap text on Degrowth sheets
        wb = writer.book
        fmt_blue = wb.add_format({"bold": True, "bg_color": "#D9E8F5", "border": 1, "text_wrap": True, "valign": "vcenter"})
        fmt_pink = wb.add_format({"bold": True, "bg_color": "#F4CCCC", "border": 1, "text_wrap": True, "valign": "vcenter"})
        fmt_peach = wb.add_format({"bold": True, "bg_color": "#FCE5CD", "border": 1, "text_wrap": True, "valign": "vcenter"})
        fmt_wrap = wb.add_format({"text_wrap": True, "valign": "top", "border": 1})
        fmt_red = wb.add_format({"font_color": "#CC0000", "bold": True, "border": 1, "valign": "top"})
        for s_name, s_df in [("Degrowth_Category", deg_cat_only), ("Degrowth_SubCategory", deg_sub_only)]:
            ws = writer.sheets[s_name]
            for c_idx, col_name in enumerate(s_df.columns):
                if col_name in ("NET %", "QTY %", "GAP", "Qty Gap"):
                    ws.write(0, c_idx, col_name, fmt_pink)
                elif col_name in ("DE GROWTH REASON", "Plan of Action"):
                    ws.write(0, c_idx, col_name, fmt_peach)
                    ws.set_column(c_idx, c_idx, 38, fmt_wrap)
                else:
                    ws.write(0, c_idx, col_name, fmt_blue)
                    ws.set_column(c_idx, c_idx, 15)
            if "GAP" in s_df.columns:
                gap_c = list(s_df.columns).index("GAP")
                for r_idx, g_val in enumerate(s_df["GAP"], start=1):
                    ws.write(r_idx, gap_c, g_val, fmt_red)
        pid_analysis_df.to_excel(writer, sheet_name="ProductID_Complete_Analysis", index=False)
        cum_age_df.to_excel(writer, sheet_name="Ageing_Thresholds_30_365", index=False)
        age_b_df.to_excel(writer, sheet_name="Ageing_Buckets_and_Sales", index=False)
        if not sold_not_in_age_df.empty:
            sold_not_in_age_df.to_excel(writer, sheet_name="Sold_Not_In_Ageing", index=False)
        unified_staff_df.to_excel(writer, sheet_name="Salesman_Unified_Report", index=False)
        reorder_df.to_excel(writer, sheet_name="Priority_Replenishment", index=False)
        excess_df.to_excel(writer, sheet_name="Excess_and_180d_Ageing", index=False)

    safe_store_slug = re.sub(r"[^A-Za-z0-9]+", "_", store_display_name).strip("_") or "Store"
    st.download_button(
        label=f"⬇️ Download Complete Store & Salesman Report ({analysis_date_str}) (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"{safe_store_slug}_Complete_Report_{analysis_date.strftime('%Y-%m-%d')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.subheader("✉️ Auto-Drafted Management Summary Email")
    email_text = f"""Subject: Stock Gap, Stock Cover & Sales Review ({analysis_date_str}) – {store_display_name}

Dear Sir,

Please find below the merchandise-only inventory and sales summary for {store_display_name} as on {analysis_date_str} (carry bags, hangers, free samples, store supplies & consumables excluded):

1. Overall Stock & Cover Position:
  - Total Stock on Hand: {tot_soh:,.0f} Qty ({format_rs(tot_soh_mrp)} at MRP)
  - Net Sales (Period): {tot_sales_qty:,.0f} Qty | Gross MRP: {format_rs(tot_sales_mrp)} | Net Sale: {format_rs(tot_net_sales)} (Discount: {tot_disc_pct:.1f}%)
  - Average Monthly Sales: {avg_monthly_qty:,.0f} Qty/month | Current Stock Cover: {overall_cover:.1f} months (Target: {weighted_target:.1f} mo)

2. Stock Imbalance (Excess & Shortage):
  - Shortage vs Target: {shortage_qty:,.0f} Qty ({format_rs(shortage_mrp)}) across {stockout_lines:,} active stocked-out lines.
  - Top Shortage AFS Sizes: {short_str.replace('**', '')}
  - Excess / Slow Stock: {excess_qty:,.0f} Qty ({format_rs(excess_mrp)}), including {old_180_qty:,.0f} Qty ({format_rs(old_180_mrp)}) aged over 180 days.

3. Immediate Support Requested:
  - Prioritizing replenishment/IST for core running AFS sizes and stocked-out subcategories ({short_cat_str.replace('**', '')}).
  - Review/liquidation or IST approval for 180+ days aged stock to free up floor space.

Detailed TY vs LY Stock & Sales, ProductID-level, Ageing (30/90/180/270/365+), Unified Salesman, and Action sheets are attached in the Excel report.

Regards,
Yash
Store Manager – {store_display_name}"""

    st.text_area("Copy-Paste Email Body", value=email_text, height=340)