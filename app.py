import calendar
import datetime
import html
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
    "scrap material",
    "scrap",
)

AGE_ORDER = [
    "0-3M",
    "3-6M",
    "6-9M",
    "9-12M",
    "12-18M",
    "18-24M",
    "1-2Y (12-24M)",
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
    "Fresh Stock (Not in Ageing)",
    "0-30 Days",
    "31-90 Days",
    "91-180 Days",
    "181-270 Days",
    "271-365 Days",
    "365+ Days",
]

CATEGORY_CONTRIB_TARGETS = {
    "Baby Gear": 12.0,
    "Bath & Skin Care": 3.0,
    "Books & CD's": 0.0,
    "Clothes & Shoes": 60.0,
    "Diapering": 4.0,
    "Fashion Accessories": 1.0,
    "Feeding & Nursing": 3.0,
    "GiftCertificate": 0.0,
    "Gifts": 1.0,
    "Health & Safety": 1.0,
    "Moms & Maternity": 0.0,
    "Nursery": 10.0,
    "School supplies": 1.0,
    "Scrap Material": 0.0,
    "Toys & Gaming": 4.0,
    "Birthday": 0.0,
    "Womens Personal Care": 0.0,
}


def clean_pid(series: pd.Series) -> pd.Series:
    """Normalize ProductID so '23827851.0', '0023827851', and '23827851' always match identically."""
    s = (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
        .str.replace(r"^0+(?=\d)", "", regex=True)
    )
    return s.where(~s.str.lower().isin(["nan", "none", "null", "na", "-"]), "")


def normalize_gender(series: pd.Series, default: str = "Both / Unisex") -> pd.Series:
    """Merge Both and Unisex (and blank/case variants) into one unified 'Both / Unisex' label."""
    s = normalize_label(series, default=default)
    low = s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    is_both_unisex = low.isin(["both", "unisex", "both / unisex", "both/unisex", "both & unisex", "uni sex", "uni-sex", "u", "all", ""])
    return s.where(~is_both_unisex, "Both / Unisex")


def normalize_label(series: pd.Series, default: str = "") -> pd.Series:
    """Merge case/spacing variants (e.g. 'female'/'Female' -> 'Female', 'male'/'Male' -> 'Male', 'both'/'Both' -> 'Both')."""
    s = (
        series.fillna(default)
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    s = s.where(~s.str.lower().isin(["", "nan", "none", "null", "na", "-"]), default)
    return s.str.title()


def _canonical_text_key(val: str) -> str:
    """Build a punctuation-, ampersand-, hyphen-, space-, and plural-insensitive matching key."""
    s = str(val).lower().strip()
    s = re.sub(r"[,&/_|\-]+", " ", s)
    s = re.sub(r"\band\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    tokens = []
    for tok in s.split():
        if len(tok) > 3 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return "".join(tokens)


def unify_label_variants(
    dfs: list[pd.DataFrame],
    cols: tuple[str, ...] = ("Category", "SubCategory", "Brand", "ProductType"),
) -> None:
    """Merge punctuation/comma/'&'/plural variants across ALL reports in-place (e.g. 'Short Skirt Jeans' == 'Shorts, Skirts & Jeans', 'Caps Mittens Booties' == 'Caps, Mittens & Booties')."""
    for col in cols:
        counts: dict[str, dict[str, int]] = {}
        for df in dfs:
            if df is None or df.empty or col not in df.columns:
                continue
            vc = df[col].dropna().astype(str).value_counts()
            for val, cnt in vc.items():
                key = _canonical_text_key(val)
                if not key:
                    continue
                bucket = counts.setdefault(key, {})
                bucket[val] = bucket.get(val, 0) + int(cnt)

        mapping: dict[str, str] = {}
        for key, variants in counts.items():
            if len(variants) <= 1:
                continue
            # Prefer clean formatted display label (with '&' / ',' if present), then highest frequency
            best_label = max(
                variants.items(),
                key=lambda kv: (
                    1 if ("&" in kv[0]) else 0,
                    1 if ("," in kv[0]) else 0,
                    kv[1],
                    len(kv[0]),
                ),
            )[0]
            for v in variants:
                if v != best_label:
                    mapping[v] = best_label

        if mapping:
            for df in dfs:
                if df is not None and not df.empty and col in df.columns:
                    df[col] = df[col].replace(mapping)


def is_excluded_merchandise(
    cat_series: pd.Series,
    subcat_series: pd.Series,
    prod_type_series: pd.Series | None = None,
) -> pd.Series:
    """Exclude Free Sample, Marketing Collaterals, Scrap Material, Consumables, Carry Bags, Hangers, Store Supplies."""
    pattern = "|".join(re.escape(k) for k in EXCLUDED_KEYWORDS)
    mask = (
        cat_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
        | subcat_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
    )
    if prod_type_series is not None:
        mask = mask | prod_type_series.astype(str).str.lower().str.strip().str.contains(pattern, na=False)
    return mask


def safe_merge(left: pd.DataFrame, right: pd.DataFrame, on: list[str] | str, how: str = "outer") -> pd.DataFrame:
    """Merge DataFrames safely across Pandas 2.x/3.x and PyArrow string dtypes (prevents pa.chunked_array crash)."""
    keys = [on] if isinstance(on, str) else list(on)
    l_df = left.copy()
    r_df = right.copy()
    for k in keys:
        if k in l_df.columns:
            l_df[k] = pd.Series(
                ["" if pd.isna(v) else str(v) for v in l_df[k].tolist()],
                index=l_df.index,
                dtype=object,
            )
        if k in r_df.columns:
            r_df[k] = pd.Series(
                ["" if pd.isna(v) else str(v) for v in r_df[k].tolist()],
                index=r_df.index,
                dtype=object,
            )
    return pd.merge(l_df, r_df, on=keys, how=how)


def render_wrapped_table(
    df: pd.DataFrame,
    fmt_map: dict[str, str] | None = None,
    row_bg_fn=None,
    cell_style_fn=None,
    header_bg_fn=None,
    remark_cols: set[str] | None = None,
    max_height_px: int = 560,
) -> None:
    """Render a clean scrollable HTML table where every Remark / comment wraps 100% visibly without truncation."""
    if df is None or df.empty:
        st.info("No data available.")
        return
    fmt_map = fmt_map or {}
    remark_cols = remark_cols or set()

    ths = []
    for col in df.columns:
        hbg = header_bg_fn(col) if header_bg_fn else "#f1f5f9"
        mw = "min-width:290px;" if col in remark_cols else "white-space:nowrap;"
        ths.append(
            f"<th style='background:{hbg};color:#0f172a;font-weight:700;padding:8px 10px;"
            f"border:1px solid #e2e8f0;text-align:left;position:sticky;top:0;z-index:2;{mw}'>"
            f"{html.escape(str(col))}</th>"
        )

    trs = []
    for idx, row in df.iterrows():
        rbg = row_bg_fn(row) if row_bg_fn else ("#ffffff" if len(trs) % 2 == 0 else "#f8fafc")
        tds = []
        for col in df.columns:
            val = row[col]
            if col in fmt_map and pd.notna(val):
                try:
                    disp = fmt_map[col].format(val)
                except Exception:
                    disp = str(val)
            else:
                disp = "" if pd.isna(val) else str(val)
            extra = cell_style_fn(col, val, row) if cell_style_fn else ""
            if (not extra) and isinstance(val, (int, float, np.number)) and pd.notna(val) and float(val) < 0:
                extra = "background:#fee2e2;color:#991b1b;font-weight:700;"
            wrap_css = (
                "white-space:normal;word-wrap:break-word;min-width:290px;max-width:440px;line-height:1.45;"
                if col in remark_cols
                else "white-space:nowrap;"
            )
            tds.append(
                f"<td style='padding:7px 10px;border:1px solid #e2e8f0;vertical-align:top;{wrap_css}{extra}'>"
                f"{html.escape(disp)}</td>"
            )
        trs.append(f"<tr style='background:{rbg};'>" + "".join(tds) + "</tr>")

    table_html = (
        f"<div style='max-height:{max_height_px}px;overflow:auto;border:1px solid #cbd5e1;border-radius:8px;'>"
        f"<table style='width:100%;border-collapse:collapse;font-size:0.84rem;color:#0f172a;'>"
        f"<thead><tr>{''.join(ths)}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def normalize_git_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize optional GIT (Goods In Transit) file into ProductID + GITQty."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["ProductID", "GITQty"])
    c_pid = find_col(
        raw_df,
        ["ProductID", "ProductId", "productID", "Product ID", "Product Id", "Product_ID", "SKU_ID", "SKU ID", "ItemID", "Item ID", "Item_ID"],
    )
    c_git = find_col(
        raw_df,
        ["GIT", "GITQty", "GIT Qty", "InTransitQty", "InTransit", "In Transit", "InTransit Qty", "PendingQty", "Pending Qty", "TransferQty", "Qty", "Quantity"],
    )
    if not c_pid or not c_git:
        return pd.DataFrame(columns=["ProductID", "GITQty"])
    out = pd.DataFrame(index=raw_df.index)
    out["ProductID"] = clean_pid(get_col_series(raw_df, c_pid))
    out["GITQty"] = pd.to_numeric(get_col_series(raw_df, c_git), errors="coerce").fillna(0.0).clip(lower=0.0)
    out = out[out["ProductID"] != ""].groupby("ProductID", as_index=False)["GITQty"].sum()
    return out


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
    """Normalize all Age / AFS Size variants across reports (e.g. '0 - 3 M', '0 M - 3 M', '0M-3M' -> '0-3M'; '2 - 3 Y', '2 Y - 3 Y', '2Y-3Y' -> '2-3Y')."""
    if pd.isna(raw_size):
        return "Free Size / Other"
    s = str(raw_size).strip().upper()
    # Normalize word units like MONTHS/MTHS -> M, YEARS/YRS -> Y, TO -> -
    s = re.sub(r"\b(MONTHS|MONTH|MTHS|MTH|MOS|MO)\b", "M", s)
    s = re.sub(r"\b(YEARS|YEAR|YRS|YR)\b", "Y", s)
    s = re.sub(r"\bTO\b", "-", s)
    s_clean = re.sub(r"\s+", "", s)
    s_clean = s_clean.replace("–", "-").replace("—", "-")

    if not s_clean or s_clean in ("-", "NA", "N/A", "NULL", "NONE", "NAN"):
        return "Free Size / Other"
    if any(x in s_clean for x in ["0-0M", "0M-0M", "0-0Y", "0Y-0Y", "101-", "45Y", "FREE", "FS", "OS", "ONESIZE"]):
        return "Free Size / Other"
    if s_clean in ("NB", "NEWBORN", "NEW-BORN"):
        return "0-3M"

    # Single value like 3M, 6M, 2Y, 3Y
    m_single = re.match(r"^(\d+)([MY])$", s_clean)
    if m_single:
        val = int(m_single.group(1))
        u = m_single.group(2)
        if val == 0:
            return "Free Size / Other"
        months = val if u == "M" else val * 12
        low_m, high_m = months, months
    else:
        m = re.match(r"^(\d+)([MY])?-(\d+)([MY])$", s_clean)
        if not m:
            return "Free Size / Other"
        low = int(m.group(1))
        low_unit = m.group(2)
        high = int(m.group(3))
        unit = m.group(4)

        if low == 0 and high == 0:
            return "Free Size / Other"

        high_m = high if unit == "M" else high * 12
        if low_unit == "M":
            low_m = low
        elif low_unit == "Y":
            low_m = low * 12
        else:
            # No unit on lower bound: e.g. '2 - 3 Y' (both Y) vs '12 - 2 Y' / '18 - 3 Y' / '6 - 2 Y' (low is M, high is Y)
            if unit == "M":
                low_m = low
            else:
                low_m = low if low > high else low * 12

    if high_m > 192:  # >16 Years (e.g. 0-45Y, 18-45Y, 25-45Y, 101-101Y)
        return "Free Size / Other"

    if high_m <= 3:
        return "0-3M"
    if high_m <= 6:
        return "3-6M" if low_m >= 3 else "0-3M" if high_m <= 3 else "3-6M"
    if high_m <= 9:
        return "6-9M"
    if high_m <= 12:
        return "9-12M"
    if high_m <= 18:
        return "12-18M"
    if high_m <= 24:
        if low_m >= 18:
            return "18-24M"
        return "1-2Y (12-24M)"
    if high_m <= 36:
        if low_m == 36:
            return "3-4Y"
        return "2-3Y"
    if high_m <= 48:
        if low_m == 48:
            return "4-5Y"
        return "3-4Y"
    if high_m <= 60:
        if low_m == 60:
            return "5-6Y"
        return "4-5Y"
    if high_m <= 72:
        if low_m == 72:
            return "6-8Y"
        return "5-6Y"
    if high_m <= 96:
        return "6-8Y"
    if high_m <= 120:
        return "8-10Y"
    return "10+Y"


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
    stores = ["Ayodhya Rekabganj"]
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
        ("Gift Certificate", "Gift Voucher", "FirstCry"),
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
        ptype = "Apparel" if cat == "Clothes & Shoes" else "Non-Apparel"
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
                "ProductType": ptype,
                "Age": size_ty,
            }
        )

        # Keep 15% of SOH out of Ageing file to demonstrate Fresh Stock bucket
        if i % 7 != 0:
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
                "ProductType": ptype,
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
            gc_amt = 250 if (i % 15 == 0) else 0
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
                    "GiftCertificate": gc_amt,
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
    c_pid = find_col(df, ["ProductID", "ProductId", "productID", "Product ID", "Product Id", "Product_ID", "SKU_ID", "SKU ID", "ItemID", "Item ID", "Item_ID"])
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
    out["Store"] = get_col_series(df, c_store).fillna("").astype(str).str.strip() if c_store else ""
    out["ProductID"] = clean_pid(get_col_series(df, c_pid)) if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = normalize_label(get_col_series(df, c_cat), "Uncategorized") if c_cat else "Uncategorized"
    out["SubCategory"] = normalize_label(get_col_series(df, c_subcat), "General") if c_subcat else "General"
    out["Brand"] = normalize_label(get_col_series(df, c_brand), "Generic") if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SOH"] = pd.to_numeric(get_col_series(df, c_soh), errors="coerce").fillna(0) if c_soh else 0.0

    if c_tot_mrp:
        out["StockMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SOH"] * out["MRP"])
    else:
        out["StockMRP"] = out["SOH"] * out["MRP"]

    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = normalize_gender(get_col_series(df, c_gender)) if c_gender else "Both / Unisex"
    out["ProductType"] = normalize_label(get_col_series(df, c_ptype), "Merchandise") if c_ptype else "Merchandise"

    if c_age_days:
        parsed_age = get_col_series(df, c_age_days).apply(standardize_age_bucket)
        out["AgeBucket"] = parsed_age.apply(lambda t: t[0])
        out["AgeDays"] = parsed_age.apply(lambda t: t[1])
    else:
        out["AgeBucket"] = "0-30 Days"
        out["AgeDays"] = 0.0

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def normalize_ageing_df(raw_df: pd.DataFrame, analysis_date: datetime.date | None = None) -> pd.DataFrame:
    df = raw_df.copy()
    c_store = find_col(df, ["CityName", "City", "Store", "StoreName", "Location"])
    c_pid = find_col(df, ["productID", "ProductID", "ProductId", "Product ID", "Product Id", "Product_ID", "SKU_ID", "SKU ID", "ItemID", "Item ID", "Item_ID"])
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
            "Age In Days",
            "ProductAge",
            "Product Age",
            "AgeDays",
            "Age Days",
            "AgeingDays",
            "Ageing Days",
            "StockAge",
            "Stock Age",
            "Ageing",
            "Days",
            "AgeBucket",
            "AgeingBucket",
            "Ageing Bucket",
            "Age Bucket",
            "Bucket",
        ],
    )
    c_ship_dt = find_col(df, ["ShippingDate", "Shipping Date", "GRNDate", "GRN Date", "InwardDate", "Inward Date", "PODate", "PO Date"])

    out = pd.DataFrame(index=df.index)
    out["Store"] = get_col_series(df, c_store).fillna("").astype(str).str.strip() if c_store else ""
    out["ProductID"] = clean_pid(get_col_series(df, c_pid)) if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = normalize_label(get_col_series(df, c_cat), "Uncategorized") if c_cat else "Uncategorized"
    out["SubCategory"] = normalize_label(get_col_series(df, c_subcat), "General") if c_subcat else "General"
    out["Brand"] = normalize_label(get_col_series(df, c_brand), "Generic") if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SOH"] = pd.to_numeric(get_col_series(df, c_soh), errors="coerce").fillna(0) if c_soh else 0.0

    if c_tot_mrp:
        out["StockMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SOH"] * out["MRP"])
    else:
        out["StockMRP"] = out["SOH"] * out["MRP"]

    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = normalize_gender(get_col_series(df, c_gender)) if c_gender else "Both / Unisex"
    out["ProductType"] = normalize_label(get_col_series(df, c_ptype), "Merchandise") if c_ptype else "Merchandise"

    if c_age:
        parsed_age = get_col_series(df, c_age).apply(standardize_age_bucket)
        out["AgeBucket"] = parsed_age.apply(lambda t: t[0])
        out["AgeDays"] = parsed_age.apply(lambda t: t[1])
    elif c_ship_dt:
        ref_dt = pd.Timestamp(analysis_date if analysis_date else datetime.date.today())
        ship_parsed = parse_dates_safe(get_col_series(df, c_ship_dt))
        days_calc = (ref_dt - ship_parsed).dt.days.fillna(0).clip(lower=0)
        out["AgeDays"] = days_calc.astype(float)
        out["AgeBucket"] = out["AgeDays"].apply(age_days_to_bucket)
    else:
        out["AgeBucket"] = "0-30 Days"
        out["AgeDays"] = 0.0

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def normalize_sales_df(raw_df: pd.DataFrame) -> pd.DataFrame:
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
    c_bill_no = find_col(df, ["BillNumber", "BillNo", "Bill No", "Bill_No", "Bill Number", "InvoiceNo", "InvoiceNo.", "Invoice No", "Invoice Number", "ReceiptNo", "VoucherNo"])
    c_pid = find_col(df, ["ProductID", "ProductId", "productID", "Product ID", "Product Id", "Product_ID", "SKU_ID", "SKU ID", "ItemID", "Item ID", "Item_ID"])
    c_prod = find_col(df, ["ProductName", "StyleCode", "ItemName", "SKU", "Product"])
    c_cat = find_col(df, ["CategoryName", "Category"])
    c_subcat = find_col(df, ["SubCategoryName", "SubCategory", "Subcategory", "Sub Category"])
    c_brand = find_col(df, ["BrandName", "Brand"])
    c_mrp = find_col(df, ["MRP", "UnitMRP", "Price", "mrp"])
    c_qty = find_col(df, ["Quantity", "Qty", "SalesQty", "NetQty", "SoldQty"])
    c_tot_mrp = find_col(df, ["TotalMRP", "GrossMRP", "GrossSales", "MRPValue"])
    c_net_val = find_col(df, ["TotalPrice", "NetSalesValue", "NetAmount", "NetSale", "SalesValue", "Amount"])
    c_disc = find_col(df, ["TotalDiscount", "Discount", "DiscountAmount", "TotalDisc"])
    c_gc = find_col(df, ["GiftCertificate", "GiftCertificateAmount", "GiftCert", "GiftCardAmount", "GiftCard"])
    c_size = find_col(df, ["AFSSize", "AFS Size", "Age", "Size", "AgeGroup", "Age Group"])
    c_gender = find_col(df, ["Gender"])
    c_ptype = find_col(df, ["ProductType", "ItemType"])

    out = pd.DataFrame(index=df.index)
    if c_date:
        out["BillDate"] = parse_dates_safe(get_col_series(df, c_date))
    else:
        out["BillDate"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    if c_month:
        out["Month"] = get_col_series(df, c_month).fillna("Period").astype(str).str.strip()
    elif c_date:
        out["Month"] = out["BillDate"].dt.strftime("%Y-%m").fillna("Period")
    else:
        out["Month"] = "Period"

    out["Store"] = get_col_series(df, c_store).fillna("").astype(str).str.strip() if c_store else ""
    out["Salesman"] = normalize_label(get_col_series(df, c_staff), "Unassigned") if c_staff else "Unassigned"
    out["BillNo"] = get_col_series(df, c_bill_no).fillna("").astype(str).str.strip().str.upper().str.replace(r"\.0+$", "", regex=True) if c_bill_no else ""
    out["ProductID"] = clean_pid(get_col_series(df, c_pid)) if c_pid else ""
    out["Product"] = get_col_series(df, c_prod).fillna("Unknown SKU").astype(str).str.strip() if c_prod else "Unknown SKU"
    out["Category"] = normalize_label(get_col_series(df, c_cat), "Uncategorized") if c_cat else "Uncategorized"
    out["SubCategory"] = normalize_label(get_col_series(df, c_subcat), "General") if c_subcat else "General"
    out["Brand"] = normalize_label(get_col_series(df, c_brand), "Generic") if c_brand else "Generic"
    out["MRP"] = pd.to_numeric(get_col_series(df, c_mrp), errors="coerce").fillna(0) if c_mrp else 0.0
    out["SalesQty"] = pd.to_numeric(get_col_series(df, c_qty), errors="coerce").fillna(0) if c_qty else 0.0

    if c_tot_mrp:
        out["SalesMRP"] = pd.to_numeric(get_col_series(df, c_tot_mrp), errors="coerce").fillna(out["SalesQty"] * out["MRP"])
    else:
        out["SalesMRP"] = out["SalesQty"] * out["MRP"]

    if c_net_val:
        out["NetSales"] = pd.to_numeric(get_col_series(df, c_net_val), errors="coerce").fillna(out["SalesMRP"])
    else:
        out["NetSales"] = out["SalesMRP"]

    if c_disc:
        disc_raw = pd.to_numeric(get_col_series(df, c_disc), errors="coerce").fillna(0.0)
        out["DiscountAmt"] = np.where(disc_raw > 0, disc_raw, np.maximum(0.0, out["SalesMRP"] - out["NetSales"]))
    else:
        out["DiscountAmt"] = np.maximum(0.0, out["SalesMRP"] - out["NetSales"])

    out["GiftCertAmt"] = pd.to_numeric(get_col_series(df, c_gc), errors="coerce").fillna(0.0) if c_gc else 0.0
    out["RawSize"] = get_col_series(df, c_size).fillna("Free Size").astype(str).str.strip() if c_size else "Free Size"
    out["AgeGroup"] = out["RawSize"].apply(standardize_age)
    out["Gender"] = normalize_gender(get_col_series(df, c_gender)) if c_gender else "Both / Unisex"
    out["ProductType"] = normalize_label(get_col_series(df, c_ptype), "Merchandise") if c_ptype else "Merchandise"

    mask_valid = ~is_excluded_merchandise(out["Category"], out["SubCategory"], out["ProductType"])
    return out[mask_valid].copy()


def enrich_via_product_id(
    target_df: pd.DataFrame,
    ref_dfs: list[pd.DataFrame],
    fill_gender: bool = True,
    fill_age: bool = False,
    fill_ptype: bool = True,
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
    if fill_ptype:
        pt_map = ref_all.set_index("ProductID")["ProductType"].to_dict()
        mapped_pt = out["ProductID"].map(pt_map)
        out["ProductType"] = np.where(
            (out["ProductType"].isin(["Merchandise", ""])) & mapped_pt.notna() & (mapped_pt != ""),
            mapped_pt,
            out["ProductType"],
        )
    return out


def build_sales_yoy_table(ty_df: pd.DataFrame, ly_df: pd.DataFrame, dim: str) -> pd.DataFrame:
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


def highlight_negative_cells(styler):
    """Highlight every negative numeric cell across any Streamlit DataFrame in soft light red."""
    def _neg_css(v):
        try:
            if isinstance(v, (int, float, np.number)) and pd.notna(v) and float(v) < 0:
                return "background-color:#fee2e2;color:#991b1b;font-weight:700;"
        except Exception:
            pass
        return ""
    if hasattr(styler, "map"):
        return styler.map(_neg_css)
    return styler.applymap(_neg_css)




def _show_df_neg(obj, **kwargs):
    """Display a Streamlit DataFrame or Styler with automatic light-red highlight on ALL negative numeric cells."""
    try:
        if hasattr(obj, "data") and hasattr(obj, "map"):  # Styler
            obj = highlight_negative_cells(obj)
        elif isinstance(obj, pd.DataFrame):
            obj = highlight_negative_cells(obj.style)
    except Exception:
        pass
    st.dataframe(obj, **kwargs)

def format_sales_yoy_styler(df: pd.DataFrame):
    return highlight_negative_cells(
        df.style.format(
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
    )


def build_degrowth_analysis(
    level_col: str,
    store_name: str,
    ty_sls_df: pd.DataFrame,
    ly_sls_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    ly_stk_df: pd.DataFrame,
    ty_yr_label: str,
    ly_yr_label: str,
    include_action: bool = True,
) -> pd.DataFrame:
    """Build Category / SubCategory / ProductType Degrowth Analysis with ProductID-specific remarks."""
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

    if level_col == "SubCategory":
        cat_map = (
            pd.concat([ty_sls_df[["SubCategory", "Category"]], merged_df[["SubCategory", "Category"]]], ignore_index=True)
            .drop_duplicates(subset=["SubCategory"])
            .set_index("SubCategory")["Category"]
            .to_dict()
        )
        base["ParentCategory"] = base["SubCategory"].map(cat_map).fillna("Other")

    stk_sig = merged_df.groupby(level_col, as_index=False).agg(
        SOH_Qty=("SOH", "sum"),
        Shortage_Qty=("ShortageQty", "sum"),
        Excess_Qty=("ExcessQty", "sum"),
        Old180_Qty=("Old180Qty", "sum"),
        Stockout_SKUs=("SOH", lambda s: int(((s == 0) & (merged_df.loc[s.index, "SalesQty"] > 0)).sum())),
    ).set_index(level_col)

    ly_stk_sig = ly_stk_df.groupby(level_col)["SOH"].sum().to_dict() if not ly_stk_df.empty else {}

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

        m_sub = merged_df[merged_df[level_col] == name]
        top_short_sz = ""
        if not m_sub.empty and m_sub["ShortageQty"].sum() > 0:
            sz_s = m_sub.groupby("AgeGroup")["ShortageQty"].sum().sort_values(ascending=False)
            top_sz = [f"{k} ({int(v)} Qty)" for k, v in sz_s.head(2).items() if v > 0 and k != "Free Size / Other"]
            if top_sz:
                top_short_sz = ", ".join(top_sz)

        # Top impacted ProductID inside this Category / SubCategory / ProductType (cited in remark, no extra column)
        top_pid_note = ""
        if not m_sub.empty:
            stkout_pids = m_sub[(m_sub["SOH"] == 0) & (m_sub["SalesQty"] > 0)].sort_values("NetSales", ascending=False)
            if not stkout_pids.empty and str(stkout_pids.iloc[0]["ProductID"]).strip():
                top_pid_note = f"key stocked-out ProductID {stkout_pids.iloc[0]['ProductID']} ({stkout_pids.iloc[0]['Product'][:28]})"
            elif not ly_sls_df.empty:
                p_ty = ty_sls_df[ty_sls_df[level_col] == name].groupby("ProductID")["NetSales"].sum()
                p_ly = ly_sls_df[ly_sls_df[level_col] == name].groupby("ProductID")["NetSales"].sum()
                p_diff = p_ty.subtract(p_ly, fill_value=0).sort_values()
                if not p_diff.empty and p_diff.iloc[0] < 0 and str(p_diff.index[0]).strip():
                    top_pid_note = f"major drop in ProductID {p_diff.index[0]} ({format_rs(p_diff.iloc[0])})"

        def _top_yoy_drop(dim_col: str, skip_vals: tuple = ("", "Free Size / Other")) -> str:
            if ly_sls_df.empty or dim_col == level_col:
                return ""
            d_ty = ty_sls_df[ty_sls_df[level_col] == name].groupby(dim_col)["NetSales"].sum()
            d_ly = ly_sls_df[ly_sls_df[level_col] == name].groupby(dim_col)["NetSales"].sum()
            d_diff = d_ty.subtract(d_ly, fill_value=0).sort_values()
            for k, v in d_diff.items():
                if v < 0 and str(k).strip() not in skip_vals:
                    return f"{k} ({format_rs(v)})"
            return ""

        top_drag_sub = _top_yoy_drop("SubCategory") if level_col == "Category" else ""
        top_drag_brand = _top_yoy_drop("Brand")
        top_drag_gender = _top_yoy_drop("Gender")
        top_drag_size = _top_yoy_drop("AgeGroup")

        dim_drivers = []
        if top_drag_sub:
            dim_drivers.append(f"SubCat: {top_drag_sub}")
        if top_drag_brand:
            dim_drivers.append(f"Brand: {top_drag_brand}")
        if top_drag_gender:
            dim_drivers.append(f"Gender: {top_drag_gender}")
        if top_drag_size:
            dim_drivers.append(f"Size/Age: {top_drag_size}")
        driver_summary = "; ".join(dim_drivers)

        top_short_brand = ""
        if not m_sub.empty and m_sub["ShortageQty"].sum() > 0:
            br_s = m_sub.groupby("Brand")["ShortageQty"].sum().sort_values(ascending=False)
            if not br_s.empty and br_s.iloc[0] > 0:
                top_short_brand = f"{br_s.index[0]} ({int(br_s.iloc[0])} Qty short)"

        if gap_rs >= 0 and qty_gap >= 0:
            reason = (
                f"{name} delivered +{net_pct}% value growth ({format_rs(gap_rs)}) with +{qty_pct}% Qty gain"
                + (f"; strong traction at ASP Rs.{ty_asp:,.0f}." if ty_asp > 0 else ".")
            )
            action = (
                f"Maintain {int(short_q)} Qty replenishment in fast-moving SKUs"
                + (f" ({top_short_sz})" if top_short_sz else "")
                + " to sustain momentum."
            )
        elif qty_gap >= 0 and gap_rs < 0:
            reason_parts = [f"{name} Qty grew {qty_pct:+}% ({qty_gap:+,} Qty) but Net Value dropped {net_pct}% ({format_rs(gap_rs)})"]
            if ty_asp > 0 and ly_asp > 0 and ty_asp < ly_asp:
                reason_parts.append(f"due to lower ASP (Rs.{ty_asp:,.0f} vs LY Rs.{ly_asp:,.0f})")
            if ty_disc_p > ly_disc_p + 1.0:
                reason_parts.append(f"and higher discounting ({ty_disc_p:.1f}% vs LY {ly_disc_p:.1f}%)")
            if driver_summary:
                reason_parts.append(f"led by [{driver_summary}]")
            if top_pid_note:
                reason_parts.append(f"({top_pid_note})")
            reason = " ".join(reason_parts) + "."
            action = (
                f"Push higher-ASP / combo packs in {name} and control extra discounting"
                + (f"; replenish {top_short_brand}" if top_short_brand else "")
                + " to recover value gap."
            )
        elif stkout_n > 0 or short_q > 0 or (ly_soh_q > 0 and soh_var_pct < -10):
            reason_parts = [f"{name} degrowth ({net_pct}% val / {qty_pct}% Qty) due to stock unavailability:"]
            if stkout_n > 0:
                reason_parts.append(f"{stkout_n} active SKUs at 0 SOH")
            if short_q > 0:
                reason_parts.append(f"{int(short_q):,} Qty shortage vs target")
            if ly_soh_q > 0 and soh_var_pct < -10:
                reason_parts.append(f"SOH {soh_var_pct:+.0f}% vs LY ({int(soh_q):,} vs {int(ly_soh_q):,} Qty)")
            if top_short_sz:
                reason_parts.append(f"cut sizes {top_short_sz}")
            if top_pid_note:
                reason_parts.append(top_pid_note)
            if driver_summary:
                reason_parts.append(f"drivers [{driver_summary}]")
            reason = ", ".join(reason_parts) + "."
            action = (
                f"Raise priority indent for {int(short_q):,} Qty"
                + (f" ({top_short_brand})" if top_short_brand else "")
                + (f" in sizes {top_short_sz}" if top_short_sz else "")
                + " and pitch available alternatives at billing."
            )
        elif old180_q > 0 or exc_q > 0:
            reason = (
                f"{name} declined {net_pct}% ({format_rs(gap_rs)}) due to slow stock rotation — "
                f"{int(exc_q):,} Qty excess (incl. {int(old180_q):,} Qty aged >180d)"
                + (f", {top_pid_note}" if top_pid_note else "")
                + (f", drivers [{driver_summary}]" if driver_summary else "")
                + "."
            )
            action = (
                f"Clear {int(old180_q):,} Qty 180+d aged stock via front display & promo discount, and induct fresh assortment in {name}."
            )
        else:
            reason = (
                f"{name} saw {net_pct}% value degrowth ({format_rs(gap_rs)}) with {qty_gap:+,} Qty variance"
                + (f", {top_pid_note}" if top_pid_note else "")
                + (f" driven by [{driver_summary}]" if driver_summary else "")
                + "."
            )
            action = f"Drive active floor pitching & add-on bundling in {name} to recover {format_rs(abs(gap_rs))} gap."

        row_dict = {"City": store_name}
        if level_col == "SubCategory":
            row_dict["Category Name"] = r["ParentCategory"]
            row_dict["SubCategory Name"] = name
        elif level_col == "ProductType":
            row_dict["Product Type"] = name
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
            }
        )
        if include_action:
            row_dict["Plan of Action"] = action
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
    "Merchandise only — Free Samples, Marketing Collaterals, Scrap Material, Consumables, Carry Bags & Hangers are excluded across all reports."
)

with st.expander("📂 Data Files, Store Name, Analysis Date & Cover Rules (Click to Upload Reports)", expanded=True):
    st.markdown("##### Current Period (TY) & Ageing Reports")
    u1, u2, u3 = st.columns(3)
    with u1:
        stock_file = st.file_uploader("1. TY Stock Report (SOH - CSV/Excel)", type=["csv", "xlsx", "xls"])
    with u2:
        sales_file = st.file_uploader("2. TY Sales Report (Product Wise Sale - CSV/Excel)", type=["csv", "xlsx", "xls"])
    with u3:
        ageing_file = st.file_uploader("3. Product Ageing Report (Optional - CSV/Excel)", type=["csv", "xlsx", "xls"])

    st.markdown("##### Last Year (LY) Comparison & Analysis Settings")
    u4, u5, u_git, u6, u7 = st.columns([1.05, 1.05, 1.05, 0.95, 0.95])
    with u4:
        ly_stock_file = st.file_uploader("4. LY SOH Report (Optional - CSV/Excel)", type=["csv", "xlsx", "xls"])
    with u5:
        ly_sales_file = st.file_uploader("5. LY Sales Report (Optional - CSV/Excel)", type=["csv", "xlsx", "xls"])
    with u_git:
        git_file = st.file_uploader("6. GIT Report (Goods In Transit - Optional)", type=["csv", "xlsx", "xls"])
    with u6:
        analysis_date = st.date_input("📅 Analysis Date", value=datetime.date.today())
        sales_months_divisor = st.number_input("Sales Period (Months)", min_value=1.0, max_value=12.0, value=3.0, step=1.0)
    with u7:
        apparel_target = st.number_input("Clothes & Shoes Target (Mo)", min_value=0.5, max_value=12.0, value=4.0, step=0.5)
        non_apparel_target = st.number_input("Non-Apparel Target (Mo)", min_value=0.5, max_value=12.0, value=2.5, step=0.5)

using_any_upload = any([stock_file, sales_file, ageing_file, ly_stock_file, ly_sales_file, git_file])
raw_git = read_uploaded_file(git_file) if git_file is not None else pd.DataFrame()
git_df = normalize_git_df(raw_git)

raw_stock = read_uploaded_file(stock_file) if stock_file is not None else pd.DataFrame()
raw_sales = read_uploaded_file(sales_file) if sales_file is not None else pd.DataFrame()

if ageing_file is not None:
    raw_ageing = read_uploaded_file(ageing_file)
    ageing_source = f"Ageing: `{ageing_file.name}`"
    has_separate_ageing = True
else:
    raw_ageing = None
    ageing_source = "Ageing: Not uploaded"
    has_separate_ageing = False

if ly_stock_file is not None:
    raw_ly_stock = read_uploaded_file(ly_stock_file)
    has_ly_stock = True
else:
    raw_ly_stock = pd.DataFrame()
    has_ly_stock = False

if ly_sales_file is not None:
    raw_ly_sales = read_uploaded_file(ly_sales_file)
    has_ly_sales = True
else:
    raw_ly_sales = pd.DataFrame()
    has_ly_sales = False

stock_df = normalize_stock_df(raw_stock)
sales_df = normalize_sales_df(raw_sales)
ageing_raw_norm = normalize_ageing_df(raw_ageing, analysis_date=analysis_date) if raw_ageing is not None else pd.DataFrame(columns=stock_df.columns)
ly_stock_df = normalize_stock_df(raw_ly_stock) if (has_ly_stock and not raw_ly_stock.empty) else pd.DataFrame(columns=stock_df.columns)
ly_sales_df = normalize_sales_df(raw_ly_sales) if (has_ly_sales and not raw_ly_sales.empty) else pd.DataFrame(columns=sales_df.columns)

sales_df = enrich_via_product_id(sales_df, [stock_df, ly_stock_df], fill_gender=True, fill_age=True, fill_ptype=True)
ly_sales_df = enrich_via_product_id(ly_sales_df, [ly_stock_df, stock_df], fill_gender=True, fill_age=True, fill_ptype=True)
ageing_raw_norm = enrich_via_product_id(ageing_raw_norm, [stock_df, ly_stock_df], fill_gender=True, fill_age=True, fill_ptype=True)

# Merge punctuation / comma / '&' / plural variants across all uploaded sheets (e.g. SubCategory names)
unify_label_variants(
    [stock_df, sales_df, ageing_raw_norm, ly_stock_df, ly_sales_df],
    cols=("Category", "SubCategory", "Brand", "ProductType"),
)

# Reconcile uploaded Ageing file with TY SOH so Qty & MRP match 100% of current SOH, plus Fresh Stock
if has_separate_ageing and not ageing_raw_norm.empty:
    age_work = ageing_raw_norm.copy()
    if not stock_df.empty:
        ty_pid_totals = stock_df.groupby("ProductID", as_index=False).agg(
            TY_SOH=("SOH", "sum"),
            TY_MRP=("StockMRP", "sum"),
            TY_UnitMRP=("MRP", "mean"),
        ).set_index("ProductID")
        age_pid_soh = age_work.groupby("ProductID")["SOH"].sum().to_dict()

        def _reconcile_row_soh(row):
            pid = row["ProductID"]
            if pid not in ty_pid_totals.index:
                return row["SOH"], row["StockMRP"]
            ty_q = float(ty_pid_totals.loc[pid, "TY_SOH"])
            ty_m = float(ty_pid_totals.loc[pid, "TY_MRP"])
            ag_q = float(age_pid_soh.get(pid, 0.0))
            if ty_q <= 0:
                return 0.0, 0.0
            if ag_q <= 0:
                cnt = int((age_work["ProductID"] == pid).sum()) or 1
                return ty_q / cnt, ty_m / cnt
            ratio = ty_q / ag_q
            new_q = round(float(row["SOH"]) * ratio)
            unit_m = float(row["MRP"]) if float(row["MRP"]) > 0 else float(ty_pid_totals.loc[pid, "TY_UnitMRP"])
            return float(new_q), float(new_q) * unit_m

        reconciled = age_work.apply(_reconcile_row_soh, axis=1)
        age_work["SOH"] = [r[0] for r in reconciled]
        age_work["StockMRP"] = [r[1] for r in reconciled]
        age_work = age_work[age_work["SOH"] > 0].copy()

    age_file_pids = {p for p in age_work["ProductID"].unique() if p != ""}
    fresh_from_soh = stock_df[(stock_df["SOH"] > 0) & (~stock_df["ProductID"].isin(age_file_pids))].copy()
    fresh_from_soh["AgeBucket"] = "Fresh Stock (Not in Ageing)"
    fresh_from_soh["AgeDays"] = 0.0
    ageing_df = pd.concat([age_work, fresh_from_soh], ignore_index=True)
else:
    age_file_pids = set()
    ageing_df = stock_df[stock_df["SOH"] > 0].copy()
    ageing_df["AgeBucket"] = "Fresh Stock (Not in Ageing)"
    ageing_df["AgeDays"] = 0.0

analysis_date_str = analysis_date.strftime("%d-%b-%Y")
status_parts = [
    f"Analysis Date: **{analysis_date_str}**",
    f"SOH: `{stock_file.name}`" if stock_file else "SOH: Not uploaded",
    f"Sales: `{sales_file.name}`" if sales_file else "Sales: Not uploaded",
    ageing_source,
    f"LY SOH: `{ly_stock_file.name}`" if ly_stock_file else "LY SOH: Not uploaded",
    f"LY Sales: `{ly_sales_file.name}`" if ly_sales_file else "LY Sales: Not uploaded",
    f"GIT: `{git_file.name}`" if git_file else "GIT: Not uploaded",
]
st.info(" | ".join(status_parts))

# ---------------------------------------------------------
# GLOBAL FILTERS BAR (NO STORE FILTER, MULTI-SELECT EVERYWHERE)
# ---------------------------------------------------------
detected_stores = sorted(
    {
        str(x)
        for x in set(stock_df["Store"]).union(set(ly_stock_df["Store"]) if not ly_stock_df.empty else set())
        if pd.notna(x) and str(x).strip() != ""
    }
)
all_cats = sorted({str(x) for x in set(stock_df["Category"]).union(set(sales_df["Category"])) if pd.notna(x)})

f0, f2, f3, f4, f5, f6 = st.columns([1.15, 1.0, 1.0, 1.0, 0.95, 1.0])
with f0:
    default_store_name = detected_stores[0] if len(detected_stores) == 1 else "My Store"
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
f_ageing_raw = apply_filters(ageing_raw_norm)
f_ly_stock = apply_filters(ly_stock_df)
f_ly_sales = apply_filters(ly_sales_df)

for _gdf in (f_stock, f_sales, f_ageing, f_ly_stock, f_ly_sales):
    if not _gdf.empty and "Gender" in _gdf.columns:
        _gdf["Gender"] = normalize_gender(_gdf["Gender"])
f_ageing["Old180Qty"] = np.where(f_ageing["AgeDays"] > 180, f_ageing["SOH"], 0)
f_ageing["Old180MRP"] = np.where(f_ageing["AgeDays"] > 180, f_ageing["StockMRP"], 0)

# ---------------------------------------------------------
# CORE MERGED LINE-LEVEL ENGINE
# ---------------------------------------------------------
ATTR_COLS = ["Category", "SubCategory", "Brand", "ProductType", "Product", "AgeGroup", "Gender"]

def _agg_by_pid(df_in: pd.DataFrame, metrics_spec: dict, suffix: str = "") -> pd.DataFrame:
    if df_in.empty:
        cols = ["ProductID"] + [f"{c}{suffix}" for c in ATTR_COLS] + list(metrics_spec.keys())
        return pd.DataFrame(columns=cols)
    work = df_in.copy()
    work["ProductID"] = work["ProductID"].astype(str).str.strip()
    work = work[work["ProductID"] != ""]
    if work.empty:
        cols = ["ProductID"] + [f"{c}{suffix}" for c in ATTR_COLS] + list(metrics_spec.keys())
        return pd.DataFrame(columns=cols)
    agg_dict = {f"{c}{suffix}": (c, "first") for c in ATTR_COLS}
    agg_dict.update(metrics_spec)
    return work.groupby("ProductID", as_index=False).agg(**agg_dict)

stk_grp = _agg_by_pid(f_stock, {"SOH": ("SOH", "sum"), "StockMRP": ("StockMRP", "sum"), "AvgMRP": ("MRP", "mean")}, "_stk")
sls_grp = _agg_by_pid(
    f_sales,
    {
        "SalesQty": ("SalesQty", "sum"),
        "SalesMRP": ("SalesMRP", "sum"),
        "NetSales": ("NetSales", "sum"),
        "DiscountAmt": ("DiscountAmt", "sum"),
        "SaleUnitMRP": ("MRP", "mean"),
    },
    "_sls",
)
age_grp = _agg_by_pid(
    f_ageing,
    {"MaxAgeDays": ("AgeDays", "max"), "Old180Qty": ("Old180Qty", "sum"), "Old180MRP": ("Old180MRP", "sum")},
    "_age",
)

merged = safe_merge(stk_grp, sls_grp, on=["ProductID"], how="outer")
merged = safe_merge(merged, age_grp, on=["ProductID"], how="left")

# Pick single canonical attribute per ProductID (prefer TY Stock -> TY Sales -> Ageing)
for _ac in ATTR_COLS:
    _cs = merged[f"{_ac}_stk"] if f"{_ac}_stk" in merged.columns else pd.Series("", index=merged.index)
    _cl = merged[f"{_ac}_sls"] if f"{_ac}_sls" in merged.columns else pd.Series("", index=merged.index)
    _ca = merged[f"{_ac}_age"] if f"{_ac}_age" in merged.columns else pd.Series("", index=merged.index)
    _pick = _cs.where(_cs.notna() & (~_cs.astype(str).str.strip().isin(["", "Unknown", "nan", "None"])), np.nan)
    _pick = _pick.fillna(_cl.where(_cl.notna() & (~_cl.astype(str).str.strip().isin(["", "Unknown", "nan", "None"])), np.nan))
    _pick = _pick.fillna(_ca.where(_ca.notna() & (~_ca.astype(str).str.strip().isin(["", "Unknown", "nan", "None"])), np.nan))
    _fallback = "Unknown" if _ac != "AgeGroup" else "Free Size / Other"
    merged[_ac] = _pick.fillna(_fallback).astype(str)
    for _suf in ("_stk", "_sls", "_age"):
        if f"{_ac}{_suf}" in merged.columns:
            merged.drop(columns=[f"{_ac}{_suf}"], inplace=True)

for _mc in ("SOH", "StockMRP", "AvgMRP", "SalesQty", "SalesMRP", "NetSales", "DiscountAmt", "SaleUnitMRP", "MaxAgeDays", "Old180Qty", "Old180MRP"):
    if _mc in merged.columns:
        merged[_mc] = pd.to_numeric(merged[_mc], errors="coerce").fillna(0.0)
    else:
        merged[_mc] = 0.0

if not git_df.empty and not merged.empty:
    _git_map = git_df.groupby("ProductID")["GITQty"].sum().to_dict()
    merged["GITQty"] = merged["ProductID"].map(_git_map).fillna(0.0).astype(float)
else:
    merged["GITQty"] = 0.0
merged["Gender"] = normalize_gender(merged["Gender"])
merged["EffectiveStock"] = merged["SOH"] + merged["GITQty"]

merged["UnitMRP"] = np.where(merged["AvgMRP"] > 0, merged["AvgMRP"], merged["SaleUnitMRP"])
merged["MonthlyRunRate"] = merged["SalesQty"] / max(sales_months_divisor, 1.0)
merged["TargetMonths"] = np.where(
    merged["Category"].str.lower() == "clothes & shoes", apparel_target, non_apparel_target
)
merged["TargetQty"] = np.ceil(merged["MonthlyRunRate"] * merged["TargetMonths"])

merged["CoverMonths"] = np.where(
    merged["MonthlyRunRate"] > 0,
    merged["EffectiveStock"] / merged["MonthlyRunRate"],
    np.where(merged["EffectiveStock"] > 0, 999.0, 0.0),
)

merged["ExcessQty"] = np.maximum(0, merged["EffectiveStock"] - merged["TargetQty"])
merged["ExcessMRP"] = merged["ExcessQty"] * merged["UnitMRP"]

merged["ShortageQty"] = np.maximum(0, merged["TargetQty"] - merged["EffectiveStock"])
merged["ShortageMRP"] = merged["ShortageQty"] * merged["UnitMRP"]


def classify_status(row):
    eff = row["EffectiveStock"]
    if row["MonthlyRunRate"] == 0 and eff > 0:
        return "No Sales"
    if eff == 0 and row["MonthlyRunRate"] > 0:
        return "Stockout (0 SOH)"
    if row["CoverMonths"] < 1.0:
        return "Low (<1 mo)"
    if row["CoverMonths"] < row["TargetMonths"]:
        return "Below Target"
    if row["CoverMonths"] <= row["TargetMonths"] * 1.5:
        return "Covered"
    return "Overstock"


merged["Status"] = merged.apply(classify_status, axis=1) if not merged.empty else pd.Series(dtype="object")

# ---------------------------------------------------------
# TOP KPI CARDS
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
weighted_target = (merged["TargetQty"].sum() / avg_monthly_qty) if avg_monthly_qty > 0 else non_apparel_target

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
sales_delta_str = f"Net: {format_rs(tot_net_sales)} | Disc: {tot_disc_pct:.1f}%"

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("STOCK ON HAND (QTY)", f"{tot_soh:,.0f} Qty", soh_delta_str)
r1c2.metric("NET SALES (QTY)", f"{tot_sales_qty:,.0f} Qty", sales_delta_str)
r1c3.metric("AVG MONTHLY SALES QTY", f"{avg_monthly_qty:,.0f} Qty", f"Based on {int(sales_months_divisor)}-mo avg")
r1c4.metric("STOCK COVER", f"{overall_cover:.1f} months", f"Weighted target: {weighted_target:.1f} mo")

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("EXCESS OVER TARGET (QTY)", f"{excess_qty:,.0f} Qty", f"{format_rs(excess_mrp)} · {excess_pct:.0f}% of stock")
r2c2.metric("SHORTAGE VS TARGET (QTY)", f"{shortage_qty:,.0f} Qty", f"{format_rs(shortage_mrp)} to indent/transfer")
r2c3.metric("STOCKOUTS", f"{stockout_lines:,} lines", "Sold in period, 0 SOH Qty now")
r2c4.metric("NO-SALES & 180+D STOCK", f"{no_sales_qty:,.0f} Qty", f"{format_rs(no_sales_mrp)} · {old_180_qty:,.0f} Qty >180d")

st.divider()

# ---------------------------------------------------------
# TABS (10 CLEAN TABS)
# ---------------------------------------------------------
tab_ov, tab_yoy_stk, tab_yoy_sls, tab_deg, tab_bga, tab_cat, tab_age, tab_staff, tab_pwr, tab_exp = st.tabs(
    [
        "Overview",
        "TY vs LY Stock",
        "TY vs LY Sales",
        "Degrowth Analysis",
        "Brand, Gender & AFS Size",
        "Category & Sub-Category",
        "Ageing (30/90/180/270/365+)",
        "Salesman Performance",
        "Product Wise Report",
        "Export & Email Report",
    ]
)

# ================= TAB 1: OVERVIEW =================
with tab_ov:
    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        st.subheader("Stock cover by category")
        cat_summary = merged.groupby("Category", as_index=False).agg(
            SOH=("SOH", "sum"),
            MonthlySales=("MonthlyRunRate", "sum"),
            TargetMonths=("TargetMonths", "first"),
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

# ================= TAB 2: TY vs LY STOCK (MRP & QTY GAP + SOH vs SALES %) =================
with tab_yoy_stk:
    st.subheader(f"📦 TY vs LY Stock Gap Analysis — MRP & Qty ({store_display_name} · {analysis_date_str})")

    if not has_ly_stock:
        st.warning("Upload **4. LY SOH Report** above to compare This Year (TY) Stock vs Last Year (LY) Stock.")
        yoy_stk_df = pd.DataFrame()
        soh_vs_sales_sub = pd.DataFrame()
    else:
        _ys_all_cats = sorted(set(f_stock["Category"].dropna().astype(str)).union(set(f_ly_stock["Category"].dropna().astype(str))))
        _ys_f1, _ys_f2, _ys_f3 = st.columns([1.2, 1.2, 1.3])
        with _ys_f1:
            _ys_sel_cats = st.multiselect("🏷️ Filter Category", options=_ys_all_cats, default=[], placeholder="All Categories (Click to select)", key="yoy_stk_cat_ms")
        _ty_s_view = f_stock[f_stock["Category"].isin(_ys_sel_cats)] if _ys_sel_cats else f_stock
        _ly_s_view = f_ly_stock[f_ly_stock["Category"].isin(_ys_sel_cats)] if _ys_sel_cats else f_ly_stock
        _ty_sl_view = f_sales[f_sales["Category"].isin(_ys_sel_cats)] if _ys_sel_cats else f_sales
        _ly_sl_view = f_ly_sales[f_ly_sales["Category"].isin(_ys_sel_cats)] if _ys_sel_cats else f_ly_sales

        _ys_all_subs = sorted(set(_ty_s_view["SubCategory"].dropna().astype(str)).union(set(_ly_s_view["SubCategory"].dropna().astype(str))))
        with _ys_f2:
            _ys_sel_subs = st.multiselect("Filter Sub-Category", options=_ys_all_subs, default=[], placeholder="All Sub-Categories (Click to select)", key="yoy_stk_sub_ms")
        if _ys_sel_subs:
            _ty_s_view = _ty_s_view[_ty_s_view["SubCategory"].isin(_ys_sel_subs)]
            _ly_s_view = _ly_s_view[_ly_s_view["SubCategory"].isin(_ys_sel_subs)]
            _ty_sl_view = _ty_sl_view[_ty_sl_view["SubCategory"].isin(_ys_sel_subs)]
            _ly_sl_view = _ly_sl_view[_ly_sl_view["SubCategory"].isin(_ys_sel_subs)]
        with _ys_f3:
            stk_slice = st.radio(
                "View By:",
                options=["Category", "SubCategory", "ProductType"],
                format_func=lambda x: {"Category": "Category", "SubCategory": "Sub-Category", "ProductType": "Product Type"}[x],
                horizontal=True,
                key="stk_yoy_radio",
            )

        _v_ty_q = float(_ty_s_view["SOH"].sum())
        _v_ly_q = float(_ly_s_view["SOH"].sum())
        _v_ty_m = float(_ty_s_view["StockMRP"].sum())
        _v_ly_m = float(_ly_s_view["StockMRP"].sum())
        sk1, sk2, sk3, sk4 = st.columns(4)
        sk1.metric("TY SOH QTY", f"{_v_ty_q:,.0f} Qty", f"LY: {_v_ly_q:,.0f} Qty ({pct_change_safe(_v_ty_q, _v_ly_q):+.1f}%)")
        sk2.metric("SOH QTY GAP (TY - LY)", f"{_v_ty_q - _v_ly_q:+,.0f} Qty", f"Var: {pct_change_safe(_v_ty_q, _v_ly_q):+.1f}%")
        sk3.metric("TY SOH MRP", format_rs(_v_ty_m), f"LY: {format_rs(_v_ly_m)} ({pct_change_safe(_v_ty_m, _v_ly_m):+.1f}%)")
        sk4.metric("SOH MRP GAP (TY - LY)", format_rs(_v_ty_m - _v_ly_m), f"Var: {pct_change_safe(_v_ty_m, _v_ly_m):+.1f}%")

        ty_k = _ty_s_view.groupby(stk_slice, as_index=False).agg(TY_SOH_Qty=("SOH", "sum"), TY_SOH_MRP=("StockMRP", "sum"))
        ly_k = _ly_s_view.groupby(stk_slice, as_index=False).agg(LY_SOH_Qty=("SOH", "sum"), LY_SOH_MRP=("StockMRP", "sum"))
        yoy_stk_df = ty_k.merge(ly_k, on=stk_slice, how="outer").fillna(0)
        yoy_stk_df["Qty_Gap"] = yoy_stk_df["TY_SOH_Qty"] - yoy_stk_df["LY_SOH_Qty"]
        yoy_stk_df["Qty_Var_%"] = [pct_change_safe(t, l) for t, l in zip(yoy_stk_df["TY_SOH_Qty"], yoy_stk_df["LY_SOH_Qty"])]
        yoy_stk_df["MRP_Gap"] = yoy_stk_df["TY_SOH_MRP"] - yoy_stk_df["LY_SOH_MRP"]
        yoy_stk_df["MRP_Var_%"] = [pct_change_safe(t, l) for t, l in zip(yoy_stk_df["TY_SOH_MRP"], yoy_stk_df["LY_SOH_MRP"])]
        yoy_stk_df = yoy_stk_df.sort_values("TY_SOH_MRP", ascending=False)

        sc_l, sc_r = st.columns(2)
        top_stk = yoy_stk_df.head(12)
        with sc_l:
            fig_sk1 = go.Figure()
            fig_sk1.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["TY_SOH_Qty"], name="TY SOH Qty", marker_color="#2563eb"))
            fig_sk1.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["LY_SOH_Qty"], name="LY SOH Qty", marker_color="#94a3b8"))
            fig_sk1.update_layout(barmode="group", height=320, title=f"TY vs LY SOH Qty by {stk_slice}", yaxis_title="Qty")
            st.plotly_chart(fig_sk1, use_container_width=True)
        with sc_r:
            fig_sk2 = go.Figure()
            fig_sk2.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["TY_SOH_MRP"], name="TY SOH MRP", marker_color="#16a34a"))
            fig_sk2.add_trace(go.Bar(x=top_stk[stk_slice], y=top_stk["LY_SOH_MRP"], name="LY SOH MRP", marker_color="#cbd5e1"))
            fig_sk2.update_layout(barmode="group", height=320, title=f"TY vs LY SOH MRP by {stk_slice}", yaxis_title="MRP (Rs.)")
            st.plotly_chart(fig_sk2, use_container_width=True)

        st.markdown(f"**1. TY vs LY Stock Gap ({stk_slice}-Wise — MRP & Qty Only)**")
        _show_df_neg(
            yoy_stk_df.style.format(
                {
                    "TY_SOH_Qty": "{:,.0f}",
                    "LY_SOH_Qty": "{:,.0f}",
                    "Qty_Gap": "{:+,.0f}",
                    "Qty_Var_%": "{:+.1f}%",
                    "TY_SOH_MRP": "Rs. {:,.0f}",
                    "LY_SOH_MRP": "Rs. {:,.0f}",
                    "MRP_Gap": "Rs. {:+,.0f}",
                    "MRP_Var_%": "{:+.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("**2. Category & Sub-Category SOH vs Sales % & SOH Gap (TY & LY)**")
        ty_stk_cs = _ty_s_view.groupby(["Category", "SubCategory"], as_index=False).agg(TY_SOH_Qty=("SOH", "sum"), TY_SOH_MRP=("StockMRP", "sum"))
        ly_stk_cs = _ly_s_view.groupby(["Category", "SubCategory"], as_index=False).agg(LY_SOH_Qty=("SOH", "sum"), LY_SOH_MRP=("StockMRP", "sum"))
        ty_sls_cs = _ty_sl_view.groupby(["Category", "SubCategory"], as_index=False).agg(TY_Sales_Qty=("SalesQty", "sum"), TY_Net_Sales=("NetSales", "sum"))
        ly_sls_cs = (
            _ly_sl_view.groupby(["Category", "SubCategory"], as_index=False).agg(LY_Sales_Qty=("SalesQty", "sum"), LY_Net_Sales=("NetSales", "sum"))
            if not _ly_sl_view.empty
            else pd.DataFrame(columns=["Category", "SubCategory", "LY_Sales_Qty", "LY_Net_Sales"])
        )

        soh_vs_sales_sub = ty_stk_cs.merge(ly_stk_cs, on=["Category", "SubCategory"], how="outer")
        soh_vs_sales_sub = soh_vs_sales_sub.merge(ty_sls_cs, on=["Category", "SubCategory"], how="outer")
        soh_vs_sales_sub = soh_vs_sales_sub.merge(ly_sls_cs, on=["Category", "SubCategory"], how="outer").fillna(0)
        soh_vs_sales_sub["TY_Sale_vs_SOH_%"] = np.where(
            soh_vs_sales_sub["TY_SOH_Qty"] > 0, soh_vs_sales_sub["TY_Sales_Qty"] / soh_vs_sales_sub["TY_SOH_Qty"] * 100, 0.0
        )
        soh_vs_sales_sub["LY_Sale_vs_SOH_%"] = np.where(
            soh_vs_sales_sub["LY_SOH_Qty"] > 0, soh_vs_sales_sub["LY_Sales_Qty"] / soh_vs_sales_sub["LY_SOH_Qty"] * 100, 0.0
        )
        soh_vs_sales_sub["SOH_Qty_Gap"] = soh_vs_sales_sub["TY_SOH_Qty"] - soh_vs_sales_sub["LY_SOH_Qty"]
        soh_vs_sales_sub["SOH_MRP_Gap"] = soh_vs_sales_sub["TY_SOH_MRP"] - soh_vs_sales_sub["LY_SOH_MRP"]
        soh_vs_sales_sub = soh_vs_sales_sub.sort_values("TY_Net_Sales", ascending=False)

        _show_df_neg(
            soh_vs_sales_sub.style.format(
                {
                    "TY_SOH_Qty": "{:,.0f}",
                    "TY_SOH_MRP": "Rs. {:,.0f}",
                    "LY_SOH_Qty": "{:,.0f}",
                    "LY_SOH_MRP": "Rs. {:,.0f}",
                    "TY_Sales_Qty": "{:,.0f}",
                    "TY_Net_Sales": "Rs. {:,.0f}",
                    "LY_Sales_Qty": "{:,.0f}",
                    "LY_Net_Sales": "Rs. {:,.0f}",
                    "TY_Sale_vs_SOH_%": "{:.1f}%",
                    "LY_Sale_vs_SOH_%": "{:.1f}%",
                    "SOH_Qty_Gap": "{:+,.0f}",
                    "SOH_MRP_Gap": "Rs. {:+,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 3: TY vs LY SALES COMPARISON =================
with tab_yoy_sls:
    st.subheader(f"💰 TY vs LY Sales Comparison — MRP, Net Sale & Discount ({analysis_date_str})")

    _ysls_c1, _ysls_c2 = st.columns(2)
    _ysls_all_cats = sorted(set(f_sales["Category"].dropna().astype(str)).union(set(f_ly_sales["Category"].dropna().astype(str))))
    with _ysls_c1:
        _ysls_sel_cats = st.multiselect("🏷️ Category Filter", options=_ysls_all_cats, default=[], placeholder="All Categories (Click to select)", key="yoy_sls_cat_ms")
    _ysls_ty_view = f_sales[f_sales["Category"].isin(_ysls_sel_cats)] if _ysls_sel_cats else f_sales
    _ysls_ly_view = f_ly_sales[f_ly_sales["Category"].isin(_ysls_sel_cats)] if _ysls_sel_cats else f_ly_sales
    _ysls_all_subs = sorted(set(_ysls_ty_view["SubCategory"].dropna().astype(str)).union(set(_ysls_ly_view["SubCategory"].dropna().astype(str))))
    with _ysls_c2:
        _ysls_sel_subs = st.multiselect("Sub-Category Filter", options=_ysls_all_subs, default=[], placeholder="All Sub-Categories (Click to select)", key="yoy_sls_sub_ms")
    if _ysls_sel_subs:
        _ysls_ty_view = _ysls_ty_view[_ysls_ty_view["SubCategory"].isin(_ysls_sel_subs)]
        _ysls_ly_view = _ysls_ly_view[_ysls_ly_view["SubCategory"].isin(_ysls_sel_subs)]

    _ys_ty_mrp = float(_ysls_ty_view["SalesMRP"].sum())
    _ys_ty_net = float(_ysls_ty_view["NetSales"].sum())
    _ys_ty_qty = float(_ysls_ty_view["SalesQty"].sum())
    _ys_ty_disc = float(_ysls_ty_view["DiscountAmt"].sum())
    _ys_ty_dp = (_ys_ty_disc / _ys_ty_mrp * 100) if _ys_ty_mrp > 0 else 0.0
    _ys_ly_mrp = float(_ysls_ly_view["SalesMRP"].sum())
    _ys_ly_net = float(_ysls_ly_view["NetSales"].sum())
    _ys_ly_qty = float(_ysls_ly_view["SalesQty"].sum())
    _ys_ly_disc = float(_ysls_ly_view["DiscountAmt"].sum())
    _ys_ly_dp = (_ys_ly_disc / _ys_ly_mrp * 100) if _ys_ly_mrp > 0 else 0.0

    sl1, sl2, sl3, sl4, sl5 = st.columns(5)
    sl1.metric("TY GROSS MRP", format_rs(_ys_ty_mrp), f"LY: {format_rs(_ys_ly_mrp)} ({pct_change_safe(_ys_ty_mrp, _ys_ly_mrp):+.1f}%)")
    sl2.metric("TY NET SALE (TOTAL PRICE)", format_rs(_ys_ty_net), f"LY: {format_rs(_ys_ly_net)} ({pct_change_safe(_ys_ty_net, _ys_ly_net):+.1f}%)")
    sl3.metric("TY SALES QTY", f"{_ys_ty_qty:,.0f} Qty", f"LY: {_ys_ly_qty:,.0f} Qty ({pct_change_safe(_ys_ty_qty, _ys_ly_qty):+.1f}%)")
    sl4.metric("TY DISCOUNT (RS.)", format_rs(_ys_ty_disc), f"LY: {format_rs(_ys_ly_disc)}")
    sl5.metric("TY DISCOUNT %", f"{_ys_ty_dp:.2f}%", f"LY: {_ys_ly_dp:.2f}%")

    sls_cat_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Category")
    sls_sub_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "SubCategory")
    sls_brand_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Brand")
    sls_gender_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "Gender")
    sls_age_yoy = build_sales_yoy_table(f_sales, f_ly_sales, "AgeGroup")

    st_cat, st_sub, st_brd, st_gen, st_age = st.tabs(
        ["1. Category", "2. Sub-Category", "3. Brand", "4. Gender", "5. AFS Size / Age × Category"]
    )
    with st_cat:
        _show_df_neg(format_sales_yoy_styler(sls_cat_yoy), use_container_width=True, hide_index=True)
    with st_sub:
        _show_df_neg(format_sales_yoy_styler(sls_sub_yoy), use_container_width=True, hide_index=True)
    with st_brd:
        _show_df_neg(format_sales_yoy_styler(sls_brand_yoy), use_container_width=True, hide_index=True)
    with st_gen:
        _show_df_neg(format_sales_yoy_styler(sls_gender_yoy), use_container_width=True, hide_index=True)
    with st_age:
        _show_df_neg(format_sales_yoy_styler(sls_age_yoy), use_container_width=True, hide_index=True)
        st.divider()
        st.markdown("**Category × AFS Size / Age Matrix (Har Category Mein Kis Age/Size Ki Kitni Qty Biki)**")
        if not f_sales.empty:
            age_cat_piv = pd.pivot_table(f_sales, values="SalesQty", index="AgeGroup", columns="Category", aggfunc="sum", fill_value=0)
            ordered_idx = [a for a in AGE_ORDER if a in age_cat_piv.index] + [a for a in age_cat_piv.index if a not in AGE_ORDER]
            age_cat_piv = age_cat_piv.reindex(ordered_idx)
            age_cat_piv["Total_Qty"] = age_cat_piv.sum(axis=1)
            _show_df_neg(age_cat_piv.style.format("{:,.0f}"), use_container_width=True)

# ================= TAB 4: DEGROWTH ANALYSIS (DATE FILTER + SUBCAT FILTER + NO ACTION ON SUBCAT) =================
with tab_deg:
    st.subheader(f"📉 Category, Sub-Category & Product Type Degrowth Analysis ({store_display_name})")
    if not has_ly_sales:
        st.warning("Upload **5. LY Sales Report** above to populate LY values, GAPs, and genuine data-backed degrowth reasons.")

    dc1, dc2, dc3 = st.columns([1.2, 1.2, 1.0])
    deg_ty_sales = f_sales.copy()
    deg_ly_sales = f_ly_sales.copy()

    with dc1:
        if deg_ty_sales["BillDate"].notna().any():
            ty_min_d, ty_max_d = deg_ty_sales["BillDate"].min().date(), deg_ty_sales["BillDate"].max().date()
            ty_dr = st.date_input("📅 TY Date Range", value=(ty_min_d, ty_max_d), min_value=ty_min_d, max_value=ty_max_d, key="deg_ty_dt")
            if isinstance(ty_dr, tuple) and len(ty_dr) == 2:
                deg_ty_sales = deg_ty_sales[(deg_ty_sales["BillDate"].dt.date >= ty_dr[0]) & (deg_ty_sales["BillDate"].dt.date <= ty_dr[1])]
    with dc2:
        if not deg_ly_sales.empty and deg_ly_sales["BillDate"].notna().any():
            ly_min_d, ly_max_d = deg_ly_sales["BillDate"].min().date(), deg_ly_sales["BillDate"].max().date()
            ly_dr = st.date_input("📅 LY Date Range", value=(ly_min_d, ly_max_d), min_value=ly_min_d, max_value=ly_max_d, key="deg_ly_dt")
            if isinstance(ly_dr, tuple) and len(ly_dr) == 2:
                deg_ly_sales = deg_ly_sales[(deg_ly_sales["BillDate"].dt.date >= ly_dr[0]) & (deg_ly_sales["BillDate"].dt.date <= ly_dr[1])]
    with dc3:
        deg_filter = st.radio("Show Rows:", options=["Degrowth Only (Negative GAP)", "All Rows"], horizontal=True, key="deg_show_rad")

    ty_yr_lbl = str(analysis_date.year)
    ly_yr_lbl = str(analysis_date.year - 1)
    deg_cat_df = build_degrowth_analysis("Category", store_display_name, deg_ty_sales, deg_ly_sales, merged, f_ly_stock, ty_yr_lbl, ly_yr_lbl, include_action=True)
    deg_sub_df = build_degrowth_analysis("SubCategory", store_display_name, deg_ty_sales, deg_ly_sales, merged, f_ly_stock, ty_yr_lbl, ly_yr_lbl, include_action=False)
    deg_ptype_df = build_degrowth_analysis("ProductType", store_display_name, deg_ty_sales, deg_ly_sales, merged, f_ly_stock, ty_yr_lbl, ly_yr_lbl, include_action=True)

    disp_deg_cat = deg_cat_df[deg_cat_df["GAP"] < 0] if (deg_filter.startswith("Degrowth") and not deg_cat_df.empty) else deg_cat_df
    disp_deg_sub = deg_sub_df[deg_sub_df["GAP"] < 0] if (deg_filter.startswith("Degrowth") and not deg_sub_df.empty) else deg_sub_df
    disp_deg_ptype = deg_ptype_df[deg_ptype_df["GAP"] < 0] if (deg_filter.startswith("Degrowth") and not deg_ptype_df.empty) else deg_ptype_df

    _deg_fmt = {
        f"{ty_yr_lbl} NET": "{:,.0f}",
        f"{ty_yr_lbl} Qty": "{:,.0f}",
        f"{ly_yr_lbl} NET": "{:,.0f}",
        f"{ly_yr_lbl} Qty": "{:,.0f}",
        "NET %": "{:+.0f}%",
        "QTY %": "{:+.0f}%",
        "GAP": "{:+,.0f}",
        "Qty Gap": "{:+,.0f}",
    }
    def _deg_hdr_bg(c):
        if c in ("NET %", "QTY %", "GAP", "Qty Gap"):
            return "#fce4ec"
        if c in ("DE GROWTH REASON", "Plan of Action"):
            return "#fff3e0"
        return "#e3f2fd"
    def _deg_cell_css(c, v, r):
        if isinstance(v, (int, float, np.number)) and pd.notna(v) and float(v) < 0:
            return "background:#fee2e2;color:#991b1b;font-weight:700;"
        return ""

    st.markdown("**1. Category-Level Degrowth Analysis & Plan of Action**")
    render_wrapped_table(
        disp_deg_cat,
        fmt_map=_deg_fmt,
        header_bg_fn=_deg_hdr_bg,
        cell_style_fn=_deg_cell_css,
        remark_cols={"DE GROWTH REASON", "Plan of Action"},
    )

    st.markdown("**2. Sub-Category-Level Degrowth Analysis (Category & Sub-Category Multi-Select)**")
    ds1, ds2 = st.columns(2)
    with ds1:
        deg_cat_sel = st.multiselect(
            "Filter Category (Sub-Category Degrowth)",
            options=sorted({str(x) for x in disp_deg_sub["Category Name"].unique() if pd.notna(x)}) if not disp_deg_sub.empty else [],
            default=[],
            placeholder="All Categories (Click to select)",
            key="deg_sub_cat_ms",
        )
    sub_pool_deg = disp_deg_sub[disp_deg_sub["Category Name"].isin(deg_cat_sel)] if deg_cat_sel else disp_deg_sub
    with ds2:
        deg_sub_sel = st.multiselect(
            "Filter Sub-Category",
            options=sorted({str(x) for x in sub_pool_deg["SubCategory Name"].unique() if pd.notna(x)}) if not sub_pool_deg.empty else [],
            default=[],
            placeholder="All Sub-Categories (Click to select)",
            key="deg_sub_ms",
        )
    if deg_sub_sel:
        sub_pool_deg = sub_pool_deg[sub_pool_deg["SubCategory Name"].isin(deg_sub_sel)]

    render_wrapped_table(
        sub_pool_deg,
        fmt_map=_deg_fmt,
        header_bg_fn=_deg_hdr_bg,
        cell_style_fn=_deg_cell_css,
        remark_cols={"DE GROWTH REASON"},
    )

    if not disp_deg_ptype.empty:
        st.markdown("**3. Product Type-Level Degrowth Analysis & Plan of Action**")
        render_wrapped_table(
            disp_deg_ptype,
            fmt_map=_deg_fmt,
            header_bg_fn=_deg_hdr_bg,
            cell_style_fn=_deg_cell_css,
            remark_cols={"DE GROWTH REASON", "Plan of Action"},
        )

# ================= TAB 5: BRAND, GENDER & AFS SIZE =================
with tab_bga:
    st.subheader("🏷️ Brand, Gender & AFS Size / Age-Group Stock Gap")
    _bg_f1, _bg_f2, _bg_f3 = st.columns(3)
    with _bg_f1:
        _bg_brands = st.multiselect("Brand Filter", options=sorted({str(x) for x in merged["Brand"].dropna().unique()}) if not merged.empty else [], default=[], placeholder="All Brands (Click to select)", key="bga_brand_ms")
    with _bg_f2:
        _bg_genders = st.multiselect("Gender Filter", options=sorted({str(x) for x in merged["Gender"].dropna().unique()}) if not merged.empty else [], default=[], placeholder="All Genders (Click to select)", key="bga_gender_ms")
    with _bg_f3:
        _bg_ages = st.multiselect("AFS Size / Age Filter", options=sorted({str(x) for x in merged["AgeGroup"].dropna().unique()}) if not merged.empty else [], default=[], placeholder="All Sizes (Click to select)", key="bga_age_ms")
    _bga_df = merged.copy()
    if _bg_brands:
        _bga_df = _bga_df[_bga_df["Brand"].isin(_bg_brands)]
    if _bg_genders:
        _bga_df = _bga_df[_bga_df["Gender"].isin(_bg_genders)]
    if _bg_ages:
        _bga_df = _bga_df[_bga_df["AgeGroup"].isin(_bg_ages)]

    st.markdown("### 1. Brand-Wise Stock Gap & Sales")
    brand_tbl = _bga_df.groupby("Brand", as_index=False).agg(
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
    brand_tbl["Cover_Mo"] = np.where(brand_tbl["Monthly_Avg_Qty"] > 0, brand_tbl["SOH_Qty"] / brand_tbl["Monthly_Avg_Qty"], 0.0)
    brand_tbl["SOH_Share_Qty_%"] = np.where(tot_soh > 0, brand_tbl["SOH_Qty"] / tot_soh * 100, 0.0)
    brand_tbl["SOH_Share_MRP_%"] = np.where(tot_soh_mrp > 0, brand_tbl["SOH_MRP"] / tot_soh_mrp * 100, 0.0)
    brand_tbl["Sales_Share_Qty_%"] = np.where(tot_sales_qty > 0, brand_tbl["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    brand_tbl["Sales_Share_Val_%"] = np.where(tot_net_sales > 0, brand_tbl["Net_Sales"] / tot_net_sales * 100, 0.0)
    brand_tbl = brand_tbl.sort_values("Net_Sales", ascending=False)
    _show_df_neg(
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
                "SOH_Share_Qty_%": "{:.1f}%",
                "SOH_Share_MRP_%": "{:.1f}%",
                "Sales_Share_Qty_%": "{:.1f}%",
                "Sales_Share_Val_%": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("### 2. Gender-Wise Stock vs Sales Mix")
    gender_tbl = _bga_df.groupby("Gender", as_index=False).agg(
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
    gender_tbl["Cover_Mo"] = np.where(gender_tbl["Monthly_Avg_Qty"] > 0, gender_tbl["SOH_Qty"] / gender_tbl["Monthly_Avg_Qty"], 0.0)
    gender_tbl["SOH_Share_Qty_%"] = np.where(tot_soh > 0, gender_tbl["SOH_Qty"] / tot_soh * 100, 0.0)
    gender_tbl["SOH_Share_MRP_%"] = np.where(tot_soh_mrp > 0, gender_tbl["SOH_MRP"] / tot_soh_mrp * 100, 0.0)
    gender_tbl["Sales_Share_Qty_%"] = np.where(tot_sales_qty > 0, gender_tbl["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    gender_tbl["Sales_Share_Val_%"] = np.where(tot_net_sales > 0, gender_tbl["Net_Sales"] / tot_net_sales * 100, 0.0)
    gender_tbl = gender_tbl.sort_values("Net_Sales", ascending=False)
    _show_df_neg(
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
                "SOH_Share_Qty_%": "{:.1f}%",
                "SOH_Share_MRP_%": "{:.1f}%",
                "Sales_Share_Qty_%": "{:.1f}%",
                "Sales_Share_Val_%": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("### 3. AFS Size / Age-Group & Gender Gap Matrix")
    age_tbl = _bga_df.groupby(["AgeGroup", "Gender"], as_index=False).agg(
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
    age_tbl["Cover_Mo"] = np.where(age_tbl["Monthly_Avg_Qty"] > 0, age_tbl["SOH_Qty"] / age_tbl["Monthly_Avg_Qty"], 0.0)
    age_tbl["AgeRank"] = age_tbl["AgeGroup"].apply(lambda x: AGE_ORDER.index(x) if x in AGE_ORDER else 99)
    age_tbl = age_tbl.sort_values(["AgeRank", "Gender"]).drop(columns=["AgeRank"])
    _show_df_neg(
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

# ================= TAB 6: CATEGORY & SUB-CATEGORY =================
with tab_cat:
    st.subheader("Category & Sub-Category Performance Drill-Down")
    _cs_f1, _cs_f2 = st.columns(2)
    with _cs_f1:
        _cs_cat_opts = sorted({str(x) for x in merged["Category"].dropna().unique()}) if not merged.empty else []
        _cs_sel_cats = st.multiselect("🏷️ Category Filter", options=_cs_cat_opts, default=[], placeholder="All Categories (Click to select)", key="cat_drill_cat_ms")
    _cs_pool = merged[merged["Category"].isin(_cs_sel_cats)] if _cs_sel_cats else merged
    with _cs_f2:
        _cs_sub_opts = sorted({str(x) for x in _cs_pool["SubCategory"].dropna().unique()}) if not _cs_pool.empty else []
        _cs_sel_subs = st.multiselect("Sub-Category Filter", options=_cs_sub_opts, default=[], placeholder="All Sub-Categories (Click to select)", key="cat_drill_sub_ms")
    if _cs_sel_subs:
        _cs_pool = _cs_pool[_cs_pool["SubCategory"].isin(_cs_sel_subs)]
    div_m = max(sales_months_divisor, 1.0)
    cat_sub = _cs_pool.groupby(["Category", "SubCategory"], as_index=False).agg(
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
    cat_sub["Monthly_Avg_MRP"] = cat_sub["Gross_MRP"] / div_m
    cat_sub["Monthly_Avg_Net_Sale"] = cat_sub["Net_Sales"] / div_m
    cat_sub["Discount_%"] = np.where(cat_sub["Gross_MRP"] > 0, cat_sub["Discount_Rs"] / cat_sub["Gross_MRP"] * 100, 0.0)
    cat_sub["Cover_Months"] = np.where(cat_sub["Monthly_Avg_Qty"] > 0, cat_sub["SOH_Qty"] / cat_sub["Monthly_Avg_Qty"], 0.0)
    cat_sub = cat_sub[
        [
            "Category",
            "SubCategory",
            "SOH_Qty",
            "SOH_MRP",
            "Sales_Qty",
            "Gross_MRP",
            "Net_Sales",
            "Discount_Rs",
            "Discount_%",
            "Monthly_Avg_Qty",
            "Monthly_Avg_MRP",
            "Monthly_Avg_Net_Sale",
            "Cover_Months",
            "Target_Qty",
            "Shortage_Qty",
            "Shortage_MRP",
            "Excess_Qty",
            "Excess_MRP",
        ]
    ].sort_values("Net_Sales", ascending=False)

    _show_df_neg(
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

# ================= TAB 8: AGEING (UNIFIED SHEET + CUMULATIVE + PRODUCTID TOP/BOTTOM) =================
with tab_age:
    st.subheader("⏳ Ageing Analysis (Fresh + 0-30, 31-90, 91-180, 181-270, 271-365, 365+ Days & Sold-Out) — Unified View")
    if not has_separate_ageing:
        st.warning("Upload **3. Product Ageing Report** above for ageing days (currently all SOH is treated as Fresh Stock).")

    # Map each ProductID's Ageing Bucket onto Sales so 100% of Sales Qty & Net Sales are reconciled
    sls_by_pid = f_sales.groupby("ProductID", as_index=False).agg(Sales_Qty=("SalesQty", "sum"), Net_Sales=("NetSales", "sum"))

    _fa_valid = f_ageing[f_ageing["ProductID"] != ""].copy()
    _fa_valid["_is_aged"] = _fa_valid["AgeBucket"] != "Fresh Stock (Not in Ageing)"
    pid_age_map_df = _fa_valid.groupby("ProductID", as_index=False).agg(
        AgeDays=("AgeDays", "max"),
        HasAged=("_is_aged", "any"),
    )
    pid_age_map_df["AgeBucket"] = np.where(
        pid_age_map_df["HasAged"],
        pid_age_map_df["AgeDays"].apply(age_days_to_bucket),
        "Fresh Stock (Not in Ageing)",
    )
    pid_age_map_df = pid_age_map_df.drop(columns=["HasAged"])

    sls_with_age = sls_by_pid.merge(pid_age_map_df, on="ProductID", how="left")
    sls_with_age["AgeBucket"] = sls_with_age["AgeBucket"].fillna("Sold-Out (Not in Ageing / Not in SOH)")

    age_b_stk = f_ageing.groupby("AgeBucket", as_index=False).agg(SOH_Qty=("SOH", "sum"), Stock_MRP=("StockMRP", "sum"))
    age_b_sls = sls_with_age.groupby("AgeBucket", as_index=False).agg(Sales_Qty=("Sales_Qty", "sum"), Net_Sales=("Net_Sales", "sum"))

    full_bucket_order = BUCKET_ORDER + ["Sold-Out (Not in Ageing / Not in SOH)"]
    age_b_df = pd.DataFrame({"AgeBucket": full_bucket_order}).merge(age_b_stk, on="AgeBucket", how="left").merge(age_b_sls, on="AgeBucket", how="left").fillna(0)

    tot_age_qty = age_b_df["SOH_Qty"].sum()
    tot_age_mrp = age_b_df["Stock_MRP"].sum()
    age_b_df["SOH_Share_%"] = np.where(tot_age_qty > 0, age_b_df["SOH_Qty"] / tot_age_qty * 100, 0.0)
    age_b_df["Sale_Qty_Contrib_%"] = np.where(tot_sales_qty > 0, age_b_df["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    age_b_df["Sale_Val_Contrib_%"] = np.where(tot_net_sales > 0, age_b_df["Net_Sales"] / tot_net_sales * 100, 0.0)
    age_b_df["Sell_Through_%"] = np.where(
        (age_b_df["SOH_Qty"] + age_b_df["Sales_Qty"]) > 0,
        age_b_df["Sales_Qty"] / (age_b_df["SOH_Qty"] + age_b_df["Sales_Qty"]) * 100,
        0.0,
    )

    total_row_age = pd.DataFrame(
        [
            {
                "AgeBucket": "TOTAL (100% SOH + 100% Sales)",
                "SOH_Qty": tot_age_qty,
                "Stock_MRP": tot_age_mrp,
                "SOH_Share_%": 100.0 if tot_age_qty > 0 else 0.0,
                "Sales_Qty": age_b_df["Sales_Qty"].sum(),
                "Sale_Qty_Contrib_%": age_b_df["Sale_Qty_Contrib_%"].sum(),
                "Net_Sales": age_b_df["Net_Sales"].sum(),
                "Sale_Val_Contrib_%": age_b_df["Sale_Val_Contrib_%"].sum(),
                "Sell_Through_%": (age_b_df["Sales_Qty"].sum() / (tot_age_qty + age_b_df["Sales_Qty"].sum()) * 100)
                if (tot_age_qty + age_b_df["Sales_Qty"].sum()) > 0
                else 0.0,
            }
        ]
    )
    unified_age_df = pd.concat(
        [
            age_b_df[
                [
                    "AgeBucket",
                    "SOH_Qty",
                    "Stock_MRP",
                    "SOH_Share_%",
                    "Sales_Qty",
                    "Sale_Qty_Contrib_%",
                    "Net_Sales",
                    "Sale_Val_Contrib_%",
                    "Sell_Through_%",
                ]
            ],
            total_row_age,
        ],
        ignore_index=True,
    )

    st.markdown("**1. Unified Ageing Stock, Sales Contribution & Sell-Through (100% SOH + Fresh + Sold-Out in One Table)**")
    _show_df_neg(
        unified_age_df.style.format(
            {
                "SOH_Qty": "{:,.0f}",
                "Stock_MRP": "Rs. {:,.0f}",
                "SOH_Share_%": "{:.1f}%",
                "Sales_Qty": "{:,.0f}",
                "Sale_Qty_Contrib_%": "{:.1f}%",
                "Net_Sales": "Rs. {:,.0f}",
                "Sale_Val_Contrib_%": "{:.1f}%",
                "Sell_Through_%": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Cumulative Thresholds: 30+, 90+, 180+, 270+, 365+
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
                "Sell_Through_%": (sl_qty / (s_qty + sl_qty) * 100) if (s_qty + sl_qty) > 0 else 0.0,
            }
        )
    cum_age_df = pd.DataFrame(cum_rows)

    c_a1, c_a2 = st.columns([1.0, 1.3])
    with c_a1:
        fig_b = px.bar(age_b_df, x="AgeBucket", y="SOH_Qty", text_auto=True, title="Stock Qty by Ageing Bucket (incl. Fresh Stock)", color="AgeBucket")
        fig_b.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_b, use_container_width=True)
    with c_a2:
        st.markdown("**2. Cumulative Total Summary (> 30d, > 90d, > 180d, > 270d, > 365d — Running Total)**")
        _show_df_neg(
            cum_age_df.style.format(
                {
                    "SOH_Qty": "{:,.0f}",
                    "SOH_MRP": "Rs. {:,.0f}",
                    "SOH_Share_%": "{:.1f}%",
                    "Sales_Qty": "{:,.0f}",
                    "Sale_Qty_Contrib_%": "{:.1f}%",
                    "Net_Sales": "Rs. {:,.0f}",
                    "Sale_Val_Contrib_%": "{:.1f}%",
                    "Sell_Through_%": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("**3. ProductID Ageing & Top/Bottom Seller Analysis (Same Format with Ageing Bucket & Days)**")
    ac1, ac2, ac3, ac4, ac5 = st.columns([1.15, 1.15, 1.1, 0.9, 1.2])
    with ac1:
        age_pid_cats = st.multiselect("Category (Multi-Select)", sorted(merged["Category"].unique()), default=[], placeholder="All Categories (Click to select)", key="age_pid_cat_ms")
    age_sub_opts = sorted(merged[merged["Category"].isin(age_pid_cats)]["SubCategory"].unique()) if age_pid_cats else sorted(merged["SubCategory"].unique())
    with ac2:
        age_pid_subs = st.multiselect("Sub-Category (Multi-Select)", age_sub_opts, default=[], placeholder="All Sub-Categories (Click to select)", key="age_pid_sub_ms")
    with ac3:
        age_rank_mode = st.selectbox("View Type", ["All Products", "Best Sellers (Top N)", "Bottom Sellers (Bottom N)"], key="age_rank_mode")
    with ac4:
        age_top_n = st.selectbox("Limit (N)", [10, 50, 100, 200, "All"], index=1, key="age_top_n")
    with ac5:
        age_bucket_filt = st.multiselect("Filter Ageing Bucket", full_bucket_order, default=[], placeholder="All Buckets (Click to select)", key="age_bkt_ms")

    age_pid_base = merged.merge(pid_age_map_df, on="ProductID", how="left")
    age_pid_base["AgeBucket"] = np.where(
        age_pid_base["SOH"] == 0,
        "Sold-Out (Not in Ageing / Not in SOH)",
        age_pid_base["AgeBucket"].fillna("Fresh Stock (Not in Ageing)"),
    )
    age_pid_base["AgeDays"] = age_pid_base["AgeDays"].fillna(0.0)

    if age_pid_cats:
        age_pid_base = age_pid_base[age_pid_base["Category"].isin(age_pid_cats)]
    if age_pid_subs:
        age_pid_base = age_pid_base[age_pid_base["SubCategory"].isin(age_pid_subs)]
    if age_bucket_filt:
        age_pid_base = age_pid_base[age_pid_base["AgeBucket"].isin(age_bucket_filt)]

    age_pid_df = (
        age_pid_base[
            [
                "ProductID",
                "Product",
                "Category",
                "SubCategory",
                "Brand",
                "Gender",
                "AgeGroup",
                "AgeBucket",
                "AgeDays",
                "UnitMRP",
                "SOH",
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
                "SalesQty": "Sales_Qty",
                "SalesMRP": "Gross_MRP",
                "NetSales": "Net_Sales",
                "DiscountAmt": "Discount_Rs",
                "MonthlyRunRate": "Monthly_Avg_Qty",
                "CoverMonths": "Cover_Mo",
            }
        )
    )
    age_pid_df["Discount_%"] = np.where(age_pid_df["Gross_MRP"] > 0, age_pid_df["Discount_Rs"] / age_pid_df["Gross_MRP"] * 100, 0.0)

    if age_rank_mode == "Best Sellers (Top N)":
        age_pid_disp = age_pid_df.sort_values(["Net_Sales", "Sales_Qty"], ascending=False)
    elif age_rank_mode == "Bottom Sellers (Bottom N)":
        age_pid_disp = age_pid_df.sort_values(["Sales_Qty", "Net_Sales", "SOH_Qty"], ascending=[True, True, False])
    else:
        age_pid_disp = age_pid_df.sort_values(["AgeDays", "SOH_Qty"], ascending=False)

    if age_top_n != "All":
        age_pid_disp = age_pid_disp.head(int(age_top_n))

    st.caption(f"Showing {len(age_pid_disp):,} ProductIDs out of {len(age_pid_df):,} matching rows.")
    _show_df_neg(
        age_pid_disp.style.format(
            {
                "AgeDays": "{:,.0f}",
                "UnitMRP": "Rs. {:,.0f}",
                "SOH_Qty": "{:,.0f}",
                "Sales_Qty": "{:,.0f}",
                "Gross_MRP": "Rs. {:,.0f}",
                "Net_Sales": "Rs. {:,.0f}",
                "Discount_Rs": "Rs. {:,.0f}",
                "Discount_%": "{:.1f}%",
                "Monthly_Avg_Qty": "{:,.1f}",
                "Cover_Mo": "{:.1f}",
                "TargetQty": "{:,.0f}",
                "ShortageQty": "{:,.0f}",
                "ExcessQty": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("**4. Sold Items Not in Ageing File (Sold-Out + Fresh Stock Sales)**")
    not_in_age_mask = ~f_sales["ProductID"].isin(age_file_pids) if age_file_pids else pd.Series(True, index=f_sales.index)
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
    sold_not_in_age_df["Bucket_Type"] = np.where(sold_not_in_age_df["Current_SOH_Qty"] > 0, "Fresh Stock (In SOH)", "Sold-Out (0 SOH)")
    sold_not_in_age_df["Sale_Qty_Contrib_%"] = np.where(tot_sales_qty > 0, sold_not_in_age_df["Sales_Qty"] / tot_sales_qty * 100, 0.0)
    sold_not_in_age_df["Sale_Val_Contrib_%"] = np.where(tot_net_sales > 0, sold_not_in_age_df["Net_Sales"] / tot_net_sales * 100, 0.0)

    if not sold_not_in_age_df.empty:
        _show_df_neg(
            sold_not_in_age_df.head(200).style.format(
                {
                    "Sales_Qty": "{:,.0f}",
                    "Gross_MRP": "Rs. {:,.0f}",
                    "Net_Sales": "Rs. {:,.0f}",
                    "Current_SOH_Qty": "{:,.0f}",
                    "Sale_Qty_Contrib_%": "{:.2f}%",
                    "Sale_Val_Contrib_%": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ================= TAB 9: SALESMAN PERFORMANCE =================
with tab_staff:
    st.subheader("🧑‍💼 Salesman Performance & Contribution")

    staff_sales_df = f_sales.copy()
    has_valid_dates = staff_sales_df["BillDate"].notna().any()

    sc1, sc2, sc3, sc4 = st.columns([1.1, 1.1, 1.0, 1.35])
    with sc1:
        staff_list = sorted({str(x) for x in staff_sales_df["Salesman"].unique() if pd.notna(x)})
        selected_staff_ms = st.multiselect("🔍 Salesman (Multi-Select)", options=staff_list, default=[], placeholder="All Salesmen (Click to select)", key="staff_ms")
    with sc2:
        staff_cat_opts = sorted({str(x) for x in staff_sales_df["Category"].unique() if pd.notna(x)})
        selected_staff_cats = st.multiselect("🏷️ Category (Multi-Select)", options=staff_cat_opts, default=[], placeholder="All Categories (Click to select)", key="staff_cat_ms")
    with sc3:
        time_freq = st.radio("📅 Trend View", options=["Weekly", "Monthly", "Quarterly"], horizontal=True, key="staff_freq_rad")
    with sc4:
        selected_days = int(sales_months_divisor * 30)
        pro_rata_months = float(sales_months_divisor)
        d_start, d_end = None, None
        if has_valid_dates:
            min_d = staff_sales_df["BillDate"].min().date()
            max_d = staff_sales_df["BillDate"].max().date()
            date_range = st.date_input("Date Duration", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="staff_dt_rng")
            if isinstance(date_range, tuple) and len(date_range) == 2:
                d_start, d_end = date_range[0], date_range[1]
                staff_sales_df = staff_sales_df[
                    (staff_sales_df["BillDate"].dt.date >= d_start) & (staff_sales_df["BillDate"].dt.date <= d_end)
                ]
            else:
                d_start, d_end = min_d, max_d

            selected_days = max(1, (d_end - d_start).days + 1)
            cur = datetime.date(d_start.year, d_start.month, 1)
            end_m = datetime.date(d_end.year, d_end.month, 1)
            pro_rata_months = 0.0
            while cur <= end_m:
                dim = calendar.monthrange(cur.year, cur.month)[1]
                m_start = max(d_start, cur)
                m_end = min(d_end, datetime.date(cur.year, cur.month, dim))
                pro_rata_months += max(0, (m_end - m_start).days + 1) / dim
                cur = datetime.date(cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1)

    if selected_staff_cats:
        staff_sales_df = staff_sales_df[staff_sales_df["Category"].isin(selected_staff_cats)]
    if selected_staff_ms:
        staff_sales_df = staff_sales_df[staff_sales_df["Salesman"].isin(selected_staff_ms)]

    active_staff_in_period = [s for s in staff_sales_df["Salesman"].unique() if str(s).strip().lower() not in ("unassigned", "nan", "")]
    auto_staff_cnt = max(1, len(active_staff_in_period) if active_staff_in_period else staff_sales_df["Salesman"].nunique())

    # Target Input: Month-Wise Target OR Single Monthly Target (both auto pro-rata MTD Target by selected days!)
    tg1, tg2 = st.columns([1.45, 0.85])
    with tg1:
        target_input_mode = st.radio(
            "🎯 Target Input Type",
            options=["Month-Wise Store Target (Auto Pro-Rata by Date)", "Monthly Store Target (Auto Pro-Rata by Date)"],
            horizontal=True,
            key="tgt_mode_rad",
        )
    with tg2:
        staff_count_for_target = st.number_input("Total Staff Count (Equal Split)", min_value=1, max_value=100, value=int(auto_staff_cnt), step=1)

    store_period_target = 0.0
    full_month_store_target = 0.0
    _total_dim_days = 0
    if target_input_mode.startswith("Month-Wise"):
        if has_valid_dates:
            _avail_months = sorted(f_sales["BillDate"].dropna().dt.strftime("%Y-%m").unique().tolist())
        else:
            _avail_months = [analysis_date.strftime("%Y-%m")]
        _init_tgt_df = pd.DataFrame({"Month": _avail_months, "Monthly_Target_Rs": [1500000.0] * len(_avail_months)})
        st.caption("Har month ka full Store Target dal dein — MTD Target selected dates ke hisab se (Month Target ÷ Month Days × Selected Days) auto calculate hoga:")
        edited_tgts = st.data_editor(
            _init_tgt_df,
            column_config={
                "Month": st.column_config.TextColumn("Month (YYYY-MM)", disabled=True),
                "Monthly_Target_Rs": st.column_config.NumberColumn("Store Target (Rs.)", min_value=0.0, step=50000.0, format="Rs. %.0f"),
            },
            hide_index=True,
            use_container_width=True,
            key="month_wise_tgt_editor",
        )
        _tgt_map = {str(r["Month"]): float(r["Monthly_Target_Rs"] or 0.0) for _, r in edited_tgts.iterrows()}
        if d_start and d_end:
            cur = datetime.date(d_start.year, d_start.month, 1)
            end_m = datetime.date(d_end.year, d_end.month, 1)
            while cur <= end_m:
                dim = calendar.monthrange(cur.year, cur.month)[1]
                _total_dim_days += dim
                m_start = max(d_start, cur)
                m_end = min(d_end, datetime.date(cur.year, cur.month, dim))
                days_in_m = max(0, (m_end - m_start).days + 1)
                m_key = cur.strftime("%Y-%m")
                _m_tgt = _tgt_map.get(m_key, 0.0)
                full_month_store_target += _m_tgt
                store_period_target += (_m_tgt / dim) * days_in_m
                cur = datetime.date(cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1)
        else:
            full_month_store_target = sum(_tgt_map.values())
            store_period_target = full_month_store_target
    else:
        _monthly_store_input = st.number_input("Enter Monthly Store Target (Rs.)", min_value=0.0, value=1500000.0, step=50000.0)
        if d_start and d_end:
            cur = datetime.date(d_start.year, d_start.month, 1)
            end_m = datetime.date(d_end.year, d_end.month, 1)
            while cur <= end_m:
                dim = calendar.monthrange(cur.year, cur.month)[1]
                _total_dim_days += dim
                m_start = max(d_start, cur)
                m_end = min(d_end, datetime.date(cur.year, cur.month, dim))
                days_in_m = max(0, (m_end - m_start).days + 1)
                full_month_store_target += _monthly_store_input
                store_period_target += (_monthly_store_input / dim) * days_in_m
                cur = datetime.date(cur.year + (1 if cur.month == 12 else 0), 1 if cur.month == 12 else cur.month + 1, 1)
        else:
            full_month_store_target = _monthly_store_input
            store_period_target = _monthly_store_input * pro_rata_months

    per_staff_month_target = full_month_store_target / max(int(staff_count_for_target), 1)
    per_staff_target = store_period_target / max(int(staff_count_for_target), 1)
    store_period_net = float(staff_sales_df["NetSales"].sum()) if not staff_sales_df.empty else 0.0
    store_ach_pct = (store_period_net / store_period_target * 100) if store_period_target > 0 else 0.0
    _days_lbl = f"{selected_days} / {_total_dim_days} days" if _total_dim_days > 0 else f"{selected_days} days"

    st.info(
        f"📅 Period: **{_days_lbl}** | "
        f"🏬 Month Target: **{format_rs(full_month_store_target)}** | "
        f"🎯 MTD Target: **{format_rs(store_period_target)}** (Ach: **{store_ach_pct:.1f}%**) | "
        f"👥 Staff: **{int(staff_count_for_target)}** | "
        f"👤 Per-Staff Month: **{format_rs(per_staff_month_target)}** | MTD: **{format_rs(per_staff_target)}**"
    )

    if staff_sales_df.empty:
        staff_leaderboard = pd.DataFrame(
            columns=["Rank", "Salesman", "Gross_MRP_Rs", "Net_Sales_Rs", "Discount_Rs", "Sales_Qty", "Unique_Bills"]
        )
        for _nc in ("Gross_MRP_Rs", "Net_Sales_Rs", "Discount_Rs", "Sales_Qty", "Unique_Bills"):
            staff_leaderboard[_nc] = staff_leaderboard[_nc].astype(float)
    else:
        staff_leaderboard = (
            staff_sales_df.groupby("Salesman", as_index=False)
            .agg(
                Gross_MRP_Rs=("SalesMRP", "sum"),
                Net_Sales_Rs=("NetSales", "sum"),
                Discount_Rs=("DiscountAmt", "sum"),
                Sales_Qty=("SalesQty", "sum"),
                Unique_Bills=("BillNo", lambda x: int(x[x != ""].nunique()) if (x != "").any() else len(x)),
            )
            .sort_values("Net_Sales_Rs", ascending=False)
            .reset_index(drop=True)
        )
        for _nc in ("Gross_MRP_Rs", "Net_Sales_Rs", "Discount_Rs", "Sales_Qty", "Unique_Bills"):
            staff_leaderboard[_nc] = pd.to_numeric(staff_leaderboard[_nc], errors="coerce").fillna(0.0).astype(float)
        staff_leaderboard.insert(0, "Rank", range(1, len(staff_leaderboard) + 1))

    # Manual Unique_Bills override so manager can fix any mismatched bill counts
    if not staff_leaderboard.empty:
        with st.expander("✏️ Manually Modify Total Unique Bills (Optional — Auto UPT & AVPT Update)", expanded=False):
            _bill_init = staff_leaderboard[["Salesman", "Unique_Bills"]].rename(columns={"Unique_Bills": "Manual_Total_Bills"})
            _bill_edit = st.data_editor(
                _bill_init,
                column_config={
                    "Salesman": st.column_config.TextColumn("Salesman", disabled=True),
                    "Manual_Total_Bills": st.column_config.NumberColumn("Total Unique Bills", min_value=0, step=1, format="%d"),
                },
                hide_index=True,
                use_container_width=True,
                key="manual_bills_editor",
            )
            _bmap = {str(r["Salesman"]): float(r["Manual_Total_Bills"] or 0.0) for _, r in _bill_edit.iterrows()}
            staff_leaderboard["Unique_Bills"] = staff_leaderboard["Salesman"].map(_bmap).fillna(staff_leaderboard["Unique_Bills"]).astype(float)

    _gmrp = staff_leaderboard["Gross_MRP_Rs"].to_numpy(dtype=float)
    _disc = staff_leaderboard["Discount_Rs"].to_numpy(dtype=float)
    _ub = staff_leaderboard["Unique_Bills"].to_numpy(dtype=float)
    _sq = staff_leaderboard["Sales_Qty"].to_numpy(dtype=float)
    _ns = staff_leaderboard["Net_Sales_Rs"].to_numpy(dtype=float)

    _disc_pct = np.where(_gmrp > 0, _disc / np.where(_gmrp > 0, _gmrp, 1.0) * 100, 0.0)
    _mo_ach = np.where(per_staff_month_target > 0, _ns / (per_staff_month_target if per_staff_month_target > 0 else 1.0) * 100, 0.0)
    _mtd_ach = np.where(per_staff_target > 0, _ns / (per_staff_target if per_staff_target > 0 else 1.0) * 100, 0.0)
    _share = np.where(store_period_net > 0, _ns / (store_period_net if store_period_net > 0 else 1.0) * 100, 0.0)
    _upt = np.where(_ub > 0, _sq / np.where(_ub > 0, _ub, 1.0), 0.0)
    _avpt = np.where(_ub > 0, _ns / np.where(_ub > 0, _ub, 1.0), 0.0)
    _asp = np.where(_sq > 0, _ns / np.where(_sq > 0, _sq, 1.0), 0.0)

    # Keep numeric leaderboard columns for internal reference / exports
    staff_leaderboard["Month Target"] = per_staff_month_target
    staff_leaderboard["MTD Target"] = per_staff_target
    staff_leaderboard["MRP Sale"] = _gmrp
    staff_leaderboard["Net Sale"] = _ns
    staff_leaderboard["Month Ach%"] = _mo_ach
    staff_leaderboard["MTD Ach%"] = _mtd_ach
    staff_leaderboard["Discount"] = _disc
    staff_leaderboard["Discount%"] = _disc_pct
    staff_leaderboard["Total Qty"] = _sq
    staff_leaderboard["Total Bill"] = _ub
    staff_leaderboard["UPT"] = _upt
    staff_leaderboard["AVPT_Rs"] = _avpt
    staff_leaderboard["ASP_Rs"] = _asp
    staff_leaderboard["Sale Con.%"] = _share

    # Auto-generated Staff-Specific Degrowth Reason & Remark (PURE SALES DATA ANALYSIS ONLY — No Ageing, No Category Shortfall)
    _avg_disc = float(staff_leaderboard["Discount%"].mean()) if not staff_leaderboard.empty else 0.0
    _avg_bills = float(staff_leaderboard["Total Bill"].mean()) if not staff_leaderboard.empty else 0.0
    _avg_qty = float(staff_leaderboard["Total Qty"].mean()) if not staff_leaderboard.empty else 0.0
    _avg_asp = float(staff_leaderboard["ASP_Rs"].mean()) if not staff_leaderboard.empty else 0.0

    # Pre-compute per-staff bill profile (positive bills only) for pure sales-data reasoning
    _staff_bill_stats = {}
    if not staff_sales_df.empty:
        _sb = staff_sales_df.copy()
        _sb["BillKey"] = _sb["BillNo"].astype(str).str.strip()
        _sb = _sb[_sb["BillKey"] != ""]
        if not _sb.empty:
            _ba = _sb.groupby(["Salesman", "BillKey"], as_index=False).agg(
                Qty=("SalesQty", "sum"),
                Val=("NetSales", "sum"),
            )
            _ba = _ba[(_ba["Qty"] > 0) & (_ba["Val"] > 0)]
            for _sm, _bg in _ba.groupby("Salesman"):
                _tot = len(_bg)
                _single = int((_bg["Qty"] == 1).sum())
                _low1k = int((_bg["Val"] <= 1000).sum())
                _big8k = int((_bg["Val"] > 8000).sum())
                _staff_bill_stats[_sm] = {
                    "tot": _tot,
                    "single": _single,
                    "single_pct": (_single / _tot * 100.0) if _tot > 0 else 0.0,
                    "low1k": _low1k,
                    "low1k_pct": (_low1k / _tot * 100.0) if _tot > 0 else 0.0,
                    "big8k": _big8k,
                }

    # Pre-compute store-wide Category & SubCategory sales baseline for Remark gap note
    _store_cat_sub_map = {}
    _store_cats_set = set()
    if not staff_sales_df.empty:
        _store_cats_set = set(staff_sales_df["Category"].dropna().astype(str).unique().tolist())
        for (_c_nm, _sc_nm), _val in staff_sales_df.groupby(["Category", "SubCategory"])["NetSales"].sum().items():
            _store_cat_sub_map.setdefault(_c_nm, {})[_sc_nm] = float(_val)

    _deg_reasons = []
    _staff_remarks = []

    for _, sr in staff_leaderboard.iterrows():
        s_name = sr["Salesman"]
        mtd_ach = float(sr["MTD Ach%"])
        mtd_tgt = float(sr["MTD Target"])
        gap = float(sr["Net Sale"]) - mtd_tgt
        upt = float(sr["UPT"])
        avpt = float(sr["AVPT_Rs"])
        asp = float(sr["ASP_Rs"])
        bills = float(sr["Total Bill"])
        qty = float(sr["Total Qty"])
        disc_p = float(sr["Discount%"])
        s_net = float(sr["Net Sale"])
        bs = _staff_bill_stats.get(s_name, {"tot": 0, "single": 0, "single_pct": 0.0, "low1k": 0, "low1k_pct": 0.0, "big8k": 0})

        reasons = []
        if mtd_tgt > 0:
            if mtd_ach >= 100:
                reasons.append(f"Target achieved at {mtd_ach:.0f}% (+{format_rs(gap)}).")
            else:
                reasons.append(f"Target missed by {format_rs(abs(gap))} ({mtd_ach:.0f}% done).")
        else:
            reasons.append(f"Total net sale is {format_rs(s_net)}.")

        gaps = []
        actions = []
        if _avg_bills > 0 and bills < _avg_bills * 0.9:
            gaps.append(f"fewer bills ({int(bills)} vs team avg {int(_avg_bills)})")
            actions.append("make more bills")
        if _avg_qty > 0 and qty < _avg_qty * 0.9:
            gaps.append(f"fewer items sold ({int(qty)} vs avg {int(_avg_qty)})")
        if upt < 3.5:
            gaps.append(f"low UPT ({upt:.2f} vs 3.5)")
            actions.append("add extra items to push UPT above 3.5")
        if avpt < 2200:
            gaps.append(f"low bill value (AVPT Rs.{avpt:,.0f} vs Rs.2,200)")
            actions.append("suggest higher-price items to push AVPT above Rs.2,200")
        if _avg_asp > 0 and asp < _avg_asp * 0.92:
            gaps.append(f"low average item price (Rs.{asp:,.0f} vs avg Rs.{_avg_asp:,.0f})")
        if disc_p > _avg_disc + 2.0:
            gaps.append(f"more discount given ({disc_p:.1f}% vs avg {_avg_disc:.1f}%)")
            actions.append("give less discount and sell more full-price items")
        if bs["tot"] > 0 and bs["single_pct"] >= 35.0:
            gaps.append(f"many 1-item bills ({bs['single']} out of {bs['tot']}, {bs['single_pct']:.0f}%)")
            actions.append("turn 1-item bills into multi-item bills")
        if bs["tot"] > 0 and bs["big8k"] == 0:
            gaps.append("no big bills above Rs.8,000")
            actions.append("make big bills above Rs.8,000")

        if gaps:
            reasons.append("Main reasons are " + ", ".join(gaps) + ".")
        else:
            reasons.append("Good number of bills, UPT, and bill value helped keep sales strong.")

        _deg_reasons.append(" ".join(reasons))

        if actions:
            _base_rm = "Please " + ", ".join(actions[:3]) + "."
        elif mtd_ach >= 100:
            _base_rm = "Keep doing well in bills, UPT, and big-value sales."
        else:
            _base_rm = "Make more bills every day to reach the target."

        # Append THIS staff's Category & Sub-Category gap vs CATEGORY_CONTRIB_TARGETS (easy English, no colons/semicolons)
        _s_df_rm = staff_sales_df[staff_sales_df["Salesman"] == s_name]
        _s_cat_val = _s_df_rm.groupby("Category")["NetSales"].sum().to_dict() if not _s_df_rm.empty else {}
        _s_sub_val = _s_df_rm.groupby(["Category", "SubCategory"])["NetSales"].sum().to_dict() if not _s_df_rm.empty else {}
        _n_staff = max(len(staff_leaderboard), 1)
        _short_rm = []
        for _tc_name, _t_pct in CATEGORY_CONTRIB_TARGETS.items():
            if _t_pct <= 0:
                continue
            _matched_c = next((c for c in _store_cats_set if _canonical_text_key(c) == _canonical_text_key(_tc_name)), None)
            if not _matched_c:
                continue
            _act_pct = (float(_s_cat_val.get(_matched_c, 0.0)) / s_net * 100.0) if s_net > 0 else 0.0
            if _act_pct < _t_pct - 0.1:
                _short_rm.append((_matched_c, _act_pct, _t_pct, _t_pct - _act_pct))
        _short_rm.sort(key=lambda x: x[3], reverse=True)

        if _short_rm:
            _gap_bits = []
            for _mc, _ap, _tp, _ in _short_rm[:2]:
                _sub_dict = _store_cat_sub_map.get(_mc, {})
                _low_subs = []
                for _sn, _sv in sorted(_sub_dict.items(), key=lambda kv: kv[1], reverse=True):
                    if float(_s_sub_val.get((_mc, _sn), 0.0)) < (_sv / _n_staff) * 0.65:
                        _low_subs.append(_sn)
                    if len(_low_subs) >= 2:
                        break
                _sub_txt = f", focus on {', '.join(_low_subs)}" if _low_subs else ""
                _gap_bits.append(f"{_mc} ({_ap:.1f}% vs {_tp:.0f}% target{_sub_txt})")
            _base_rm = f"{_base_rm} Low sales in " + " and ".join(_gap_bits) + "."

        _staff_remarks.append(_base_rm)

    staff_leaderboard["Degrowth Reason"] = _deg_reasons
    staff_leaderboard["Remark"] = _staff_remarks

    _sp_cols = [
        "Rank",
        "Salesman",
        "Month Target",
        "MTD Target",
        "MRP Sale",
        "Net Sale",
        "Month Ach%",
        "MTD Ach%",
        "Discount",
        "Discount%",
        "Total Qty",
        "Total Bill",
        "UPT",
        "AVPT_Rs",
        "ASP_Rs",
        "Sale Con.%",
        "Degrowth Reason",
        "Remark",
    ]
    staff_perf_disp = staff_leaderboard[_sp_cols].copy()

    st.markdown("**1. Salesman Performance**")
    def _sp_cell_css(col, val, row):
        if col in ("Rank", "Salesman"):
            return "background:#eef2f7;color:#0f172a;font-weight:600;"
        if pd.isna(val) or not isinstance(val, (int, float, np.number)):
            return ""
        v = float(val)
        if col == "MTD Ach%" and v < 100 and float(row.get("MTD Target", 0)) > 0:
            return "background:#fecdd3;color:#9f1239;font-weight:700;"
        if col == "UPT" and v < 3.5:
            return "background:#fecdd3;color:#9f1239;font-weight:700;"
        if col == "AVPT_Rs" and v < 2200:
            return "background:#fecdd3;color:#9f1239;font-weight:700;"
        if col == "Net Sale" and v < 0:
            return "background:#fecdd3;color:#9f1239;font-weight:700;"
        return ""

    render_wrapped_table(
        staff_perf_disp,
        fmt_map={
            "Month Target": "{:,.0f}",
            "MTD Target": "{:,.0f}",
            "MRP Sale": "{:,.0f}",
            "Net Sale": "{:,.0f}",
            "Month Ach%": "{:.0f}%",
            "MTD Ach%": "{:.0f}%",
            "Discount": "{:,.0f}",
            "Discount%": "{:.0f}%",
            "Total Qty": "{:,.0f}",
            "Total Bill": "{:,.0f}",
            "UPT": "{:.2f}",
            "AVPT_Rs": "{:,.0f}",
            "ASP_Rs": "{:,.0f}",
            "Sale Con.%": "{:.0f}%",
        },
        row_bg_fn=None,
        cell_style_fn=_sp_cell_css,
        header_bg_fn=lambda c: "#fff3e0" if c in ("Degrowth Reason", "Remark") else ("#eef2f7" if c in ("Rank", "Salesman") else "#f8fafc"),
        remark_cols={"Degrowth Reason", "Remark"},
    )

    # 2. Salesman x Category Contribution (Per-Category Net Sale + Target % Contrib, NO Total Net Sale column)
    st.divider()
    st.markdown("**2. Salesman Category Contribution Report**")
    if not staff_sales_df.empty:
        _tgt_key_map = {_canonical_text_key(k): v for k, v in CATEGORY_CONTRIB_TARGETS.items()}
        staff_cat_raw = staff_sales_df.groupby(["Salesman", "Category"], as_index=False).agg(Net_Sales=("NetSales", "sum"))
        piv_net = staff_cat_raw.pivot(index="Salesman", columns="Category", values="Net_Sales").fillna(0)
        staff_totals = piv_net.sum(axis=1)
        piv_pct = piv_net.div(staff_totals.replace(0, np.nan), axis=0).fillna(0) * 100

        unified_staff_df = staff_leaderboard[["Salesman"]].copy()
        _col_target_map = {}
        _target_summary_row = {"Salesman": "TARGET %"}
        fmt_unified = {}

        for cat_col in piv_net.columns:
            _t_val = float(_tgt_key_map.get(_canonical_text_key(cat_col), 0.0))
            _sale_col = f"{cat_col}_Sale_Rs"
            _pct_col = f"{cat_col} (Tgt {_t_val:.0f}%)" if _t_val > 0 else f"{cat_col} (%)"
            unified_staff_df[_sale_col] = unified_staff_df["Salesman"].map(piv_net[cat_col]).fillna(0)
            unified_staff_df[_pct_col] = unified_staff_df["Salesman"].map(piv_pct[cat_col]).fillna(0)
            _col_target_map[_pct_col] = _t_val
            _target_summary_row[_sale_col] = np.nan
            _target_summary_row[_pct_col] = _t_val
            fmt_unified[_sale_col] = "Rs. {:,.0f}"
            fmt_unified[_pct_col] = "{:.1f}%"

        unified_staff_disp = pd.concat([pd.DataFrame([_target_summary_row]), unified_staff_df], ignore_index=True)

        def _cat_cell_css(col, val, row):
            if str(row.get("Salesman", "")) == "TARGET %":
                return "background:#eef2f7;color:#0f172a;font-weight:700;"
            if col == "Salesman":
                return "background:#eef2f7;color:#0f172a;font-weight:600;"
            if pd.isna(val) or not isinstance(val, (int, float, np.number)):
                return ""
            v = float(val)
            if col in _col_target_map:
                _tgt = _col_target_map[col]
                if _tgt > 0 and v < _tgt:
                    return "background:#fecdd3;color:#9f1239;font-weight:700;"
            return ""

        render_wrapped_table(
            unified_staff_disp,
            fmt_map=fmt_unified,
            row_bg_fn=None,
            cell_style_fn=_cat_cell_css,
            header_bg_fn=lambda c: "#eef2f7" if c == "Salesman" else "#f8fafc",
        )
    else:
        unified_staff_df = pd.DataFrame(columns=["Salesman"])
        st.info("No data available.")

    # 3. Staff Bill Wise report (Strictly Non-Overlapping Slabs — ZERO Double Counting)
    st.divider()
    st.markdown("**3. Staff Bill Wise report**")

    bill_summary_cols = [
        "Salesman",
        "1 Qty Bills",
        "2 Qty Bills",
        "3 Qty Bills",
        "4+ Qty Bills",
        "Below 500 Rs.",
        "501 to 1000 Rs.",
        "1001 to 2000 Rs.",
        "2001 to 8000 Rs.",
        "8001 to 10000 Rs.",
        "10000 Rs.+ (WOW)",
        "Total Bills",
    ]
    bill_detail_cols = ["BillNo", "BillDate", "Salesman", "Bill_Qty", "Bill_MRP_Rs", "Bill_Net_Sales_Rs", "Categories"]
    pos_bill_df = pd.DataFrame(columns=bill_detail_cols)
    wow_summary_df = pd.DataFrame(columns=bill_summary_cols)

    if not staff_sales_df.empty:
        _bs_work = staff_sales_df.copy()
        _bs_work["BillKey"] = _bs_work["BillNo"].astype(str).str.strip()
        _bs_work = _bs_work[_bs_work["BillKey"] != ""]
        if not _bs_work.empty:
            _agg_bills = (
                _bs_work.groupby(["Salesman", "BillKey"], as_index=False)
                .agg(
                    BillDate=("BillDate", "min"),
                    Bill_Qty=("SalesQty", "sum"),
                    Bill_MRP_Rs=("SalesMRP", "sum"),
                    Bill_Net_Sales_Rs=("NetSales", "sum"),
                    Categories=("Category", lambda x: ", ".join(sorted({str(v) for v in x if str(v).strip()}))),
                )
                .rename(columns={"BillKey": "BillNo"})
            )
            _agg_bills["Bill_Qty"] = pd.to_numeric(_agg_bills["Bill_Qty"], errors="coerce").fillna(0.0).astype(float)
            _agg_bills["Bill_MRP_Rs"] = pd.to_numeric(_agg_bills["Bill_MRP_Rs"], errors="coerce").fillna(0.0).astype(float)
            _agg_bills["Bill_Net_Sales_Rs"] = pd.to_numeric(_agg_bills["Bill_Net_Sales_Rs"], errors="coerce").fillna(0.0).astype(float)

            pos_bill_df = _agg_bills[(_agg_bills["Bill_Net_Sales_Rs"] > 0) & (_agg_bills["Bill_Qty"] > 0)].copy()

            if not pos_bill_df.empty:
                pos_bill_df["q1"] = pos_bill_df["Bill_Qty"] == 1
                pos_bill_df["q2"] = pos_bill_df["Bill_Qty"] == 2
                pos_bill_df["q3"] = pos_bill_df["Bill_Qty"] == 3
                pos_bill_df["q4p"] = pos_bill_df["Bill_Qty"] >= 4
                pos_bill_df["v_0_500"] = pos_bill_df["Bill_Net_Sales_Rs"] <= 500
                pos_bill_df["v_501_1000"] = (pos_bill_df["Bill_Net_Sales_Rs"] > 500) & (pos_bill_df["Bill_Net_Sales_Rs"] <= 1000)
                pos_bill_df["v_1001_2000"] = (pos_bill_df["Bill_Net_Sales_Rs"] > 1000) & (pos_bill_df["Bill_Net_Sales_Rs"] <= 2000)
                pos_bill_df["v_2001_8000"] = (pos_bill_df["Bill_Net_Sales_Rs"] > 2000) & (pos_bill_df["Bill_Net_Sales_Rs"] <= 8000)
                pos_bill_df["v_8001_10000"] = (pos_bill_df["Bill_Net_Sales_Rs"] > 8000) & (pos_bill_df["Bill_Net_Sales_Rs"] <= 10000)
                pos_bill_df["v_10000p"] = pos_bill_df["Bill_Net_Sales_Rs"] > 10000

                _w_grp = pos_bill_df.groupby("Salesman", as_index=False).agg(
                    **{
                        "1 Qty Bills": ("q1", "sum"),
                        "2 Qty Bills": ("q2", "sum"),
                        "3 Qty Bills": ("q3", "sum"),
                        "4+ Qty Bills": ("q4p", "sum"),
                        "Below 500 Rs.": ("v_0_500", "sum"),
                        "501 to 1000 Rs.": ("v_501_1000", "sum"),
                        "1001 to 2000 Rs.": ("v_1001_2000", "sum"),
                        "2001 to 8000 Rs.": ("v_2001_8000", "sum"),
                        "8001 to 10000 Rs.": ("v_8001_10000", "sum"),
                        "10000 Rs.+ (WOW)": ("v_10000p", "sum"),
                        "Total Bills": ("BillNo", "count"),
                    }
                )
                for _c in bill_summary_cols[1:]:
                    _w_grp[_c] = pd.to_numeric(_w_grp[_c], errors="coerce").fillna(0.0).astype(float)

                _w_grp = _w_grp[bill_summary_cols].sort_values(["10000 Rs.+ (WOW)", "8001 to 10000 Rs.", "Total Bills"], ascending=False)
                _tot_row = pd.DataFrame(
                    [{"Salesman": "TOTAL (All Staff)", **{c: float(_w_grp[c].sum()) for c in bill_summary_cols[1:]}}]
                )
                wow_summary_df = pd.concat([_w_grp, _tot_row], ignore_index=True)

    _show_df_neg(
        wow_summary_df.style.format({c: "{:,.0f}" for c in bill_summary_cols[1:]}),
        use_container_width=True,
        hide_index=True,
    )

# ================= NEW TAB: PRODUCT WISE REPORT (FULL VIEW + GIT + HIGHLIGHT) =================
with tab_pwr:
    st.subheader("📋 Product Wise Report")

    pw1, pw2, pw3, pw4, pw5 = st.columns([1.05, 1.05, 1.05, 0.95, 1.1])
    with pw1:
        pw_cats = st.multiselect("Category (Multi-Select)", sorted(merged["Category"].unique()) if not merged.empty else [], default=[], placeholder="All Categories (Click to select)", key="pwr_cat_ms")
    pw_sub_opts = sorted(merged[merged["Category"].isin(pw_cats)]["SubCategory"].unique()) if (pw_cats and not merged.empty) else (sorted(merged["SubCategory"].unique()) if not merged.empty else [])
    with pw2:
        pw_subs = st.multiselect("Sub-Category (Multi-Select)", pw_sub_opts, default=[], placeholder="All Sub-Categories (Click to select)", key="pwr_sub_ms")
    with pw3:
        pw_recs = st.multiselect(
            "Action Status",
            options=["Replenish", "IBT (Transfer Out)", "Covered / Healthy", "No Sales - Clear/IBT"],
            default=[],
            placeholder="All Status (Click to select)",
            key="pwr_rec_ms",
        )
    with pw4:
        pw_period = st.selectbox("Report View", ["Monthly", "Weekly", "Quarterly"], key="pwr_period_sel")
    with pw5:
        pw_search = st.text_input("Search ProductID / Name", value="", key="pwr_search")

    pwr_base = merged.copy()
    if not pwr_base.empty:
        _mult = 0.25 if pw_period == "Weekly" else (3.0 if pw_period == "Quarterly" else 1.0)
        pwr_base["Period_Avg_Qty"] = pwr_base["MonthlyRunRate"] * _mult

        def _pwr_rec(row):
            if row["ShortageQty"] > 0:
                return "Replenish"
            if row["SalesQty"] == 0 and row["EffectiveStock"] > 0:
                return "No Sales - Clear/IBT"
            if row["ExcessQty"] > 0:
                return "IBT (Transfer Out)"
            return "Covered / Healthy"

        def _pwr_remark(row):
            rec = row["Recommendation"]
            git_note = f" (GIT: {int(row['GITQty'])} Qty included)" if row["GITQty"] > 0 else ""
            if rec == "Replenish":
                return f"SOH {int(row['SOH'])} Qty{git_note} is below target {int(row['TargetQty'])} Qty; replenish {int(row['ShortageQty'])} Qty."
            if rec == "No Sales - Clear/IBT":
                return f"0 sales in period with {int(row['EffectiveStock'])} Qty in stock{git_note}; plan clearance or IBT."
            if rec == "IBT (Transfer Out)":
                return f"Excess of {int(row['ExcessQty'])} Qty over target ({row['CoverMonths']:.1f} mo cover){git_note}; transfer out via IBT."
            return f"Healthy stock cover ({row['CoverMonths']:.1f} mo vs target {row['TargetMonths']:.1f} mo){git_note}."

        pwr_base["Recommendation"] = pwr_base.apply(_pwr_rec, axis=1)
        pwr_base["Action_Step"] = np.where(
            (pwr_base["ShortageQty"] > 0) & (pwr_base["EffectiveStock"] == 0),
            "Step 1 (Urgent): Raise Immediate Indent — 0 Stock",
            np.where(
                (pwr_base["ShortageQty"] > 0) & (pwr_base["CoverMonths"] < 1.0),
                "Step 2 (This Week): Priority Reorder — Cover < 1 Month",
                np.where(
                    pwr_base["ShortageQty"] > 0,
                    "Step 3 (Next Cycle): Add to Weekly Replenishment Indent",
                    np.where(
                        pwr_base["Old180Qty"] > 0,
                        "Step 1 (Immediate): Front Display + Clearance Discount",
                        np.where(
                            pwr_base["Recommendation"].isin(["IBT (Transfer Out)", "No Sales - Clear/IBT"]),
                            "Step 2 (Control): Hold Fresh Indent & Plan IBT / Bundle",
                            "No Action Needed",
                        ),
                    ),
                ),
            ),
        )
        pwr_base["Remark"] = pwr_base.apply(_pwr_remark, axis=1)

        if pw_cats:
            pwr_base = pwr_base[pwr_base["Category"].isin(pw_cats)]
        if pw_subs:
            pwr_base = pwr_base[pwr_base["SubCategory"].isin(pw_subs)]
        if pw_recs:
            pwr_base = pwr_base[pwr_base["Recommendation"].isin(pw_recs)]
        if pw_search.strip():
            _q = pw_search.strip().lower()
            pwr_base = pwr_base[
                pwr_base["ProductID"].astype(str).str.lower().str.contains(_q, na=False)
                | pwr_base["Product"].astype(str).str.lower().str.contains(_q, na=False)
            ]

        pwr_df = (
            pwr_base[
                [
                    "ProductID",
                    "Product",
                    "Category",
                    "SubCategory",
                    "Brand",
                    "AgeGroup",
                    "Gender",
                    "UnitMRP",
                    "SOH",
                    "GITQty",
                    "EffectiveStock",
                    "SalesQty",
                    "NetSales",
                    "Period_Avg_Qty",
                    "CoverMonths",
                    "TargetQty",
                    "ShortageQty",
                    "ExcessQty",
                    "Old180Qty",
                    "Recommendation",
                    "Action_Step",
                    "Remark",
                ]
            ]
            .rename(
                columns={
                    "AgeGroup": "AFS_Size",
                    "SOH": "SOH_Qty",
                    "GITQty": "GIT_Qty",
                    "EffectiveStock": "Effective_Stock",
                    "SalesQty": "Sales_Qty",
                    "NetSales": "Net_Sales",
                    "Period_Avg_Qty": f"{pw_period}_Avg_Qty",
                    "CoverMonths": "Cover_Mo",
                    "TargetQty": "Target_Qty",
                    "ShortageQty": "Shortage_Qty",
                    "ExcessQty": "Excess_Qty",
                    "Old180Qty": "Old180_Qty",
                }
            )
            .sort_values(["Shortage_Qty", "Excess_Qty", "Net_Sales"], ascending=[False, False, False])
        )
    else:
        pwr_df = pd.DataFrame()

    st.caption(f"Showing {len(pwr_df):,} ProductIDs | Period Avg scales to {pw_period}; Target/Shortage/Excess use Monthly Cover | Light Red = Replenish | Light Orange = IBT / Excess | Light Green = Healthy")
    render_wrapped_table(
        pwr_df.head(500),
        fmt_map={
            "UnitMRP": "Rs. {:,.0f}",
            "SOH_Qty": "{:,.0f}",
            "GIT_Qty": "{:,.0f}",
            "Effective_Stock": "{:,.0f}",
            "Sales_Qty": "{:,.0f}",
            "Net_Sales": "Rs. {:,.0f}",
            f"{pw_period}_Avg_Qty": "{:,.1f}",
            "Cover_Mo": "{:.1f}",
            "Target_Qty": "{:,.0f}",
            "Shortage_Qty": "{:,.0f}",
            "Excess_Qty": "{:,.0f}",
            "Old180_Qty": "{:,.0f}",
        },
        row_bg_fn=lambda r: (
            "#fee2e2"
            if r.get("Recommendation") == "Replenish"
            else (
                "#ffedd5"
                if r.get("Recommendation") in ("IBT (Transfer Out)", "No Sales - Clear/IBT")
                else "#dcfce7"
            )
        ),
        remark_cols={"Remark"},
    )

# Compute Priority Replenishment & Excess lists silently for Excel export (Actions UI merged into Product Wise Report to remove duplicates)
reorder_df = (
    merged[merged["ShortageQty"] > 0]
    .sort_values(["ShortageMRP", "MonthlyRunRate"], ascending=False)[
        ["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "GITQty", "EffectiveStock", "MonthlyRunRate", "TargetQty", "ShortageQty", "ShortageMRP", "Status"]
    ]
    .rename(columns={"SOH": "SOH_Qty", "GITQty": "GIT_Qty", "EffectiveStock": "Effective_Stock", "MonthlyRunRate": "Monthly_Avg_Qty"})
)
reorder_df["Action_Step"] = np.where(
    reorder_df["Effective_Stock"] == 0,
    "Step 1 (Urgent): Raise Immediate Indent — 0 Stock",
    np.where(
        reorder_df["Status"] == "Low (<1 mo)",
        "Step 2 (This Week): Priority Reorder — Cover < 1 Month",
        "Step 3 (Next Cycle): Add to Weekly Replenishment Indent",
    ),
)
excess_df = (
    merged[(merged["ExcessQty"] > 0) | (merged["Old180Qty"] > 0)]
    .sort_values(["Old180MRP", "ExcessMRP"], ascending=False)[
        ["ProductID", "Category", "SubCategory", "Brand", "Product", "AgeGroup", "Gender", "SOH", "GITQty", "Old180Qty", "ExcessQty", "ExcessMRP", "Status"]
    ]
    .rename(columns={"SOH": "SOH_Qty", "GITQty": "GIT_Qty"})
)
excess_df["Action_Step"] = np.where(
    excess_df["Old180Qty"] > 0,
    "Step 1 (Immediate): Move to Front Display + Apply Clearance Discount / Scheme",
    "Step 2 (Control): Hold Fresh Indent & Bundle with Fast-Moving Items",
)

# ================= TAB 11: EXPORT & EMAIL =================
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
        wb = writer.book
        _hdr_blue = wb.add_format({"bold": True, "bg_color": "#E8F0FE", "font_color": "#0F172A", "border": 1, "border_color": "#CBD5E1", "text_wrap": True, "valign": "vcenter", "align": "center"})
        _hdr_slate = wb.add_format({"bold": True, "bg_color": "#EEF2F7", "font_color": "#0F172A", "border": 1, "border_color": "#CBD5E1", "text_wrap": True, "valign": "vcenter", "align": "center"})
        _hdr_pink = wb.add_format({"bold": True, "bg_color": "#FCE4EC", "font_color": "#881337", "border": 1, "border_color": "#CBD5E1", "text_wrap": True, "valign": "vcenter", "align": "center"})
        _hdr_peach = wb.add_format({"bold": True, "bg_color": "#FEF3C7", "font_color": "#78350F", "border": 1, "border_color": "#CBD5E1", "text_wrap": True, "valign": "vcenter", "align": "center"})
        _hdr_orange = wb.add_format({"bold": True, "bg_color": "#FFEDD5", "font_color": "#9A3412", "border": 1, "border_color": "#CBD5E1", "text_wrap": True, "valign": "vcenter", "align": "center"})

        _cf_red = wb.add_format({"bg_color": "#FEE2E2", "font_color": "#991B1B", "bold": True})
        _cf_orange = wb.add_format({"bg_color": "#FFEDD5", "font_color": "#9A3412", "bold": True})
        _cf_green = wb.add_format({"bg_color": "#DCFCE7", "font_color": "#166534"})
        _fmt_summary_row = wb.add_format({"bold": True, "bg_color": "#EEF2F7", "font_color": "#0F172A", "border": 1, "border_color": "#CBD5E1"})
        _fmt_wrap_cell = wb.add_format({"text_wrap": True, "valign": "top", "border": 1, "border_color": "#E2E8F0"})
        _fmt_plain_cell = wb.add_format({"valign": "vcenter", "border": 1, "border_color": "#E2E8F0"})
        _fmt_num = wb.add_format({"num_format": "#,##0", "valign": "vcenter", "border": 1, "border_color": "#E2E8F0"})
        _fmt_dec = wb.add_format({"num_format": "#,##0.0", "valign": "vcenter", "border": 1, "border_color": "#E2E8F0"})
        _fmt_pct = wb.add_format({"num_format": '0.0"%"', "valign": "vcenter", "border": 1, "border_color": "#E2E8F0"})
        _fmt_rs = wb.add_format({"num_format": '"Rs. "#,##0', "valign": "vcenter", "border": 1, "border_color": "#E2E8F0"})

        _text_wrap_cols = {"DE GROWTH REASON", "Plan of Action", "Degrowth Reason", "Remark", "Action_Step"}
        _excess_cols = {"Excess_Qty", "ExcessQty", "Excess_MRP", "ExcessMRP", "Old180Qty", "Old180_Qty", "Old180MRP"}
        _short_cols = {"Shortage_Qty", "ShortageQty", "Shortage_MRP", "ShortageMRP"}
        _gap_cols = {"NET %", "QTY %", "GAP", "Qty Gap", "Qty_Gap", "MRP_Gap", "SOH_Qty_Gap", "SOH_MRP_Gap", "Qty_Var_%", "MRP_Var_%"}
        _slate_cols = {"Rank", "Salesman"}
        _status_cols = {"Status", "Recommendation", "Action_Step"}

        def _write_styled_sheet(df_in: pd.DataFrame, s_name: str, is_salesman_perf: bool = False, is_cat_contrib: bool = False):
            clean_name = re.sub(r"[\[\]\:\*\?\/\\]", "_", str(s_name))[:31]
            if df_in is None or df_in.empty:
                return
            work = df_in.copy()
            # Replace inf/-inf so Excel never writes #NUM! or errors
            work = work.replace([np.inf, -np.inf], 0)
            work.to_excel(writer, sheet_name=clean_name, index=False)
            ws = writer.sheets[clean_name]
            n_rows, n_cols = work.shape
            ws.set_row(0, 28)
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, n_rows, n_cols - 1)

            for c_idx, col_name in enumerate(work.columns):
                cn = str(col_name)
                if cn in _text_wrap_cols:
                    ws.write(0, c_idx, cn, _hdr_peach)
                    col_w = 44
                elif cn in _excess_cols:
                    ws.write(0, c_idx, cn, _hdr_orange)
                    col_w = 15
                elif cn in _gap_cols or cn in _short_cols:
                    ws.write(0, c_idx, cn, _hdr_pink)
                    col_w = 15
                elif cn in _slate_cols:
                    ws.write(0, c_idx, cn, _hdr_slate)
                    col_w = 18 if cn == "Salesman" else 8
                else:
                    ws.write(0, c_idx, cn, _hdr_blue)
                    sample_len = max([len(cn)] + [len(str(x)) for x in work[col_name].head(30).tolist()])
                    col_w = min(max(sample_len + 3, 12), 28)

                is_num = pd.api.types.is_numeric_dtype(work[col_name])
                if cn in _text_wrap_cols:
                    ws.set_column(c_idx, c_idx, col_w, _fmt_wrap_cell)
                elif is_num:
                    if "%" in cn or "Pct" in cn:
                        ws.set_column(c_idx, c_idx, col_w, _fmt_pct)
                    elif any(k in cn for k in ("MRP", "Net_Sale", "Net Sale", "Sale_Rs", "Discount", "AVPT", "ASP", "Target", "Value", "GAP")):
                        if cn not in ("Target_Qty", "TargetQty", "Total Qty"):
                            ws.set_column(c_idx, c_idx, max(col_w, 15), _fmt_rs)
                        else:
                            ws.set_column(c_idx, c_idx, col_w, _fmt_num)
                    elif any(k in cn for k in ("Avg", "Cover", "UPT", "Mo")):
                        ws.set_column(c_idx, c_idx, col_w, _fmt_dec)
                    else:
                        ws.set_column(c_idx, c_idx, col_w, _fmt_num)
                else:
                    ws.set_column(c_idx, c_idx, col_w, _fmt_plain_cell)

                # Conditional highlighting on data rows
                if n_rows >= 1:
                    if is_num:
                        # Highlight ANY negative value in light red!
                        ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": "<", "value": 0, "format": _cf_red})
                        if cn in _excess_cols:
                            ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": ">", "value": 0, "format": _cf_orange})
                        if cn in _short_cols:
                            ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": ">", "value": 0, "format": _cf_red})
                        if is_salesman_perf:
                            if cn == "MTD Ach%":
                                ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": "<", "value": 100, "format": _cf_red})
                            elif cn == "UPT":
                                ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": "<", "value": 3.5, "format": _cf_red})
                            elif cn == "AVPT_Rs":
                                ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "cell", "criteria": "<", "value": 2200, "format": _cf_red})
                        if is_cat_contrib:
                            _m = re.search(r"\(Tgt\s+(\d+(?:\.\d+)?)%\)", cn)
                            if _m:
                                _tv = float(_m.group(1))
                                if _tv > 0 and n_rows >= 2:
                                    # Skip row 1 (TARGET % summary row)
                                    ws.conditional_format(2, c_idx, n_rows, c_idx, {"type": "cell", "criteria": "<", "value": _tv, "format": _cf_red})
                    elif cn in _status_cols:
                        for kw in ("Replenish", "Stockout", "Low (<1 mo)", "Urgent"):
                            ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "text", "criteria": "containing", "value": kw, "format": _cf_red})
                        for kw in ("IBT", "No Sales", "Overstock", "Immediate", "Control"):
                            ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "text", "criteria": "containing", "value": kw, "format": _cf_orange})
                        for kw in ("Covered", "Healthy", "No Action"):
                            ws.conditional_format(1, c_idx, n_rows, c_idx, {"type": "text", "criteria": "containing", "value": kw, "format": _cf_green})

            # Subtle light tint for TARGET % / TOTAL summary rows
            _first_col = work.columns[0]
            for r_idx, fval in enumerate(work[_first_col].tolist(), start=1):
                _fv = str(fval).strip().upper()
                if _fv.startswith("TOTAL") or _fv == "TARGET %":
                    ws.set_row(r_idx, 20, _fmt_summary_row)

        _write_styled_sheet(summary_sheet, "Executive_Summary")
        if not yoy_stk_df.empty:
            _write_styled_sheet(yoy_stk_df, "TY_vs_LY_Stock_Gap")
        if not soh_vs_sales_sub.empty:
            _write_styled_sheet(soh_vs_sales_sub, "SOH_vs_Sales_SubCat")
        _write_styled_sheet(sls_cat_yoy, "Sales_TY_LY_Category")
        _write_styled_sheet(sls_sub_yoy, "Sales_TY_LY_SubCategory")
        _write_styled_sheet(sls_brand_yoy, "Sales_TY_LY_Brand")
        _write_styled_sheet(sls_gender_yoy, "Sales_TY_LY_Gender")
        _write_styled_sheet(sls_age_yoy, "Sales_TY_LY_AFS_Size")

        deg_cat_only = deg_cat_df[deg_cat_df["GAP"] < 0] if not deg_cat_df.empty else deg_cat_df
        deg_sub_only = deg_sub_df[deg_sub_df["GAP"] < 0] if not deg_sub_df.empty else deg_sub_df
        deg_ptype_only = deg_ptype_df[deg_ptype_df["GAP"] < 0] if not deg_ptype_df.empty else deg_ptype_df
        _write_styled_sheet(deg_cat_only, "Degrowth_Category")
        _write_styled_sheet(deg_sub_only, "Degrowth_SubCategory")
        _write_styled_sheet(deg_ptype_only, "Degrowth_ProductType")

        _write_styled_sheet(age_pid_df, "ProductID_Ageing_Analysis")
        _write_styled_sheet(cum_age_df, "Ageing_Thresholds_30_365")
        _write_styled_sheet(unified_age_df, "Ageing_Buckets_and_Sales")
        if not sold_not_in_age_df.empty:
            _write_styled_sheet(sold_not_in_age_df, "Sold_Not_In_Ageing")
        _write_styled_sheet(staff_perf_disp, "Salesman_Performance", is_salesman_perf=True)
        _write_styled_sheet(
            unified_staff_disp if "unified_staff_disp" in globals() and not staff_sales_df.empty else unified_staff_df,
            "Salesman_Category_Unified",
            is_cat_contrib=True,
        )
        _write_styled_sheet(wow_summary_df, "Staff_Bill_Wise_Report")
        if not pwr_df.empty:
            _write_styled_sheet(pwr_df, "Product_Wise_Report")
        if not pos_bill_df.empty:
            _exp_bd = pos_bill_df[bill_detail_cols].sort_values("Bill_Net_Sales_Rs", ascending=False).copy()
            if pd.api.types.is_datetime64_any_dtype(_exp_bd["BillDate"]):
                _exp_bd["BillDate"] = _exp_bd["BillDate"].dt.strftime("%d-%b-%Y").fillna("")
            _write_styled_sheet(_exp_bd, "Bill_Wise_Details")
        _write_styled_sheet(reorder_df, "Priority_Replenishment")
        _write_styled_sheet(excess_df, "Excess_and_180d_Ageing")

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

Please find below the merchandise-only inventory and sales summary for {store_display_name} as on {analysis_date_str} (Free Samples, Marketing Collaterals, Scrap Material, Consumables, Carry Bags & Hangers excluded):

1. Overall Stock & Cover Position:
  - Total Stock on Hand: {tot_soh:,.0f} Qty ({format_rs(tot_soh_mrp)} at MRP)
  - Net Sales (Period): {tot_sales_qty:,.0f} Qty | Gross MRP: {format_rs(tot_sales_mrp)} | Net Sale: {format_rs(tot_net_sales)} (Discount: {tot_disc_pct:.1f}%)
  - Average Monthly Sales: {avg_monthly_qty:,.0f} Qty/month | Current Stock Cover: {overall_cover:.1f} months (Target: {weighted_target:.1f} mo)

2. Stock Imbalance (Excess & Shortage):
  - Shortage vs Target: {shortage_qty:,.0f} Qty ({format_rs(shortage_mrp)}) across {stockout_lines:,} active stocked-out lines.
  - Top Shortage AFS Sizes: {short_str.replace('**', '')}
  - Excess / Slow Stock: {excess_qty:,.0f} Qty ({format_rs(excess_mrp)}), including {old_180_qty:,.0f} Qty ({format_rs(old_180_mrp)}) aged over 180 days.

3. Immediate Support Requested:
  - Prioritizing replenishment indent for core running AFS sizes and stocked-out subcategories ({short_cat_str.replace('**', '')}).
  - Review/clearance discount approval for 180+ days aged stock to free up floor space.

Detailed TY vs LY Stock & Sales, Degrowth Analysis, ProductID-level, Ageing (30/90/180/270/365+), Unified Salesman, and Action sheets are attached in the Excel report.

Regards,
Yash
Store Manager – {store_display_name}"""

    st.text_area("Copy-Paste Email Body", value=email_text, height=340)