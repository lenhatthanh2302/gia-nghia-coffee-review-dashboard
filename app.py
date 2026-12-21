"""Dashboard 4.5 - Khách Gia Nghĩa khen/chê gì ở quán cà phê? (Highlands Coffee – kế hoạch mở rộng khu vực)
Nhóm Gia đình Haha – Phân tích Marketing số. Chạy: streamlit run app.py"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
RED, BLUE, GREY = "#C0392B", "#2E5C8A", "#9AA5B1"
ASPECT = {"SP": "Không gian / view", "ST": "Thái độ nhân viên", "SPD": "Tốc độ phục vụ", "DR": "Đồ uống / đồ ăn",
          "PR": "Giá cả", "HY": "Vệ sinh / cơ sở vật chất", "PK": "Chỗ đậu xe", "LC": "Vị trí"}
MAIN = ["SP", "ST", "SPD", "DR", "PR", "HY"]          # PK, LC quá ít mẫu → chỉ mô tả
GROUP = {"Quan dia phuong khac": "Quán địa phương khác"}

st.set_page_config(page_title="Khách Gia Nghĩa khen/chê gì?", page_icon=":material/local_cafe:", layout="wide")


@st.cache_data
def load_reviews() -> pd.DataFrame:
    d = pd.read_csv(DATA / "reviews.csv")
    d["nhom_quan"] = d.brand_group.replace(GROUP)
    return d


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


reviews = load_reviews()

# ---------------- bộ lọc chung ----------------
with st.sidebar:
    st.header("Bộ lọc")
    groups = sorted(reviews.nhom_quan.unique())
    pick = st.multiselect("Nhóm quán", groups, default=groups)
    y0, y1 = int(reviews.year.min()), int(reviews.year.max())
    years = st.slider("Năm đăng review", y0, y1, (y0, y1))
    st.caption("Bộ lọc chỉ áp dụng cho các tab xem dữ liệu review. Mô hình (odds ratio, so sánh mô hình) tính trên toàn bộ dữ liệu.")

df = reviews[reviews.nhom_quan.isin(pick) & reviews.year.between(*years)]

st.title("Khách Gia Nghĩa khen và chê gì ở quán cà phê?")
st.caption("Dữ liệu: review Google tiếng Việt của các quán cà phê ở Gia Nghĩa, Đắk Nông. "
           "Mục đích: tìm điều Highlands Coffee nên giữ và nên chỉnh khi mở rộng khu vực này.")

if df.empty:
    st.warning("Bộ lọc hiện không còn review nào. Hãy chọn lại nhóm quán hoặc năm.")
    st.stop()

tabs = st.tabs([":material/summarize: Tóm tắt", ":material/thumbs_up_down: Khen và chê",
                ":material/trending_down: Chê gì kéo điểm xuống", ":material/forum: Đọc review",
                ":material/fact_check: Độ tin cậy", ":material/music_video: TikTok"])


def rate(sub: pd.DataFrame, a: str, v: int) -> float:
    return (sub["a_" + a] == v).mean() * 100


# ---------------- 1. Tóm tắt ----------------
with tabs[0]:
    lo, hi = df[df.low_star == 1], df[df.low_star == 0]
    with st.container(horizontal=True):
        st.metric("Review phân tích", f"{len(df):,}", border=True)
        st.metric("Số quán", df.place.nunique(), border=True)
        st.metric("Điểm sao trung bình", f"{df.rating.mean():.2f}", border=True)
        st.metric("Review 1–2 sao", f"{df.low_star.mean() * 100:.1f}%", border=True)

    with st.container(border=True):
        st.subheader("Điều rút ra cho Highlands")
        st.markdown(
            f"- **Không gian là lý do khách thích quán.** {rate(df, 'SP', 1):.0f}% review khen không gian/view, "
            f"chỉ {rate(df, 'SP', -1):.1f}% chê. Highlands nên giữ lợi thế này khi chọn mặt bằng và thiết kế.\n"
            f"- **Thái độ nhân viên là thứ làm quán mất điểm.** {rate(lo, 'ST', -1):.0f}% review 1–2 sao chê nhân viên, "
            f"so với {rate(hi, 'ST', -1):.1f}% ở review 3–5 sao. Cần đầu tư tuyển và đào tạo trước khi khai trương.\n"
            f"- **Tốc độ phục vụ, đồ uống và giá** cũng làm tăng khả năng bị 1–2 sao, nhưng ít review nhắc hơn.\n"
            f"- **Chỗ đậu xe và vị trí** có quá ít review để kết luận."
        )
        st.caption("Đây là kết quả từ review của các quán đang hoạt động ở Gia Nghĩa, dùng để suy ra kỳ vọng của khách địa phương. "
                   "Không phải review của Highlands tại đây.")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Phân bố số sao**")
            dist = df.rating.value_counts().sort_index().rename_axis("Số sao").reset_index(name="Số review")
            st.bar_chart(dist, x="Số sao", y="Số review", color=BLUE)
    with right:
        with st.container(border=True):
            st.markdown("**Review theo năm**")
            yr = df.groupby("year").size().rename("Số review").reset_index().rename(columns={"year": "Năm"})
            st.bar_chart(yr, x="Năm", y="Số review", color=BLUE)

# ---------------- 2. Khen và chê ----------------
with tabs[1]:
    st.subheader("Khía cạnh nào được nhắc, khen hay chê?")
    rows = []
    for a in ASPECT:
        n = int(df["a_" + a].notna().sum())
        rows.append({"Khía cạnh": ASPECT[a], "Khen": rate(df, a, 1), "Chê": rate(df, a, -1), "Số review nhắc": n})
    t = pd.DataFrame(rows)
    long = t.melt(id_vars=["Khía cạnh", "Số review nhắc"], value_vars=["Khen", "Chê"], var_name="Loại", value_name="% review")
    ch = alt.Chart(long).mark_bar().encode(
        y=alt.Y("Khía cạnh:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)), x=alt.X("% review:Q", title="% review có nhắc"),
        yOffset="Loại:N", color=alt.Color("Loại:N", scale=alt.Scale(domain=["Khen", "Chê"], range=[BLUE, RED]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Khía cạnh", "Loại", alt.Tooltip("% review:Q", format=".1f"), "Số review nhắc"])
    with st.container(border=True):
        st.altair_chart(ch, height=380)
    st.caption("Một review có thể nhắc nhiều khía cạnh. Review vừa khen vừa chê cùng khía cạnh được xếp là trung tính nên không tính vào hai cột trên.")

    st.subheader("Chê khía cạnh nào trong review 1–2 sao so với 3–5 sao?")
    lo, hi = df[df.low_star == 1], df[df.low_star == 0]
    if len(lo) < 30:
        st.info(f"Bộ lọc hiện chỉ có {len(lo)} review 1–2 sao, quá ít để so sánh. Hãy mở rộng năm hoặc nhóm quán.")
    else:
        cmp = pd.DataFrame([{"Khía cạnh": ASPECT[a], "Nhóm": g, "% review chê": rate(s, a, -1)}
                            for a in MAIN for g, s in (("Review 1–2 sao", lo), ("Review 3–5 sao", hi))])
        ch2 = alt.Chart(cmp).mark_bar().encode(
            y=alt.Y("Khía cạnh:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)), x=alt.X("% review chê:Q"), yOffset="Nhóm:N",
            color=alt.Color("Nhóm:N", scale=alt.Scale(domain=["Review 1–2 sao", "Review 3–5 sao"], range=[RED, GREY]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Khía cạnh", "Nhóm", alt.Tooltip("% review chê:Q", format=".1f")])
        with st.container(border=True):
            st.altair_chart(ch2, height=340)
        st.caption(f"Cơ sở: {len(lo)} review 1–2 sao và {len(hi)} review 3–5 sao.")

    st.subheader("So sánh giữa các nhóm quán")
    cmpg = df.groupby("nhom_quan").apply(lambda s: pd.Series({"Số review": len(s), "Số quán": s.place.nunique(),
                                                               "Sao trung bình": round(s.rating.mean(), 2),
                                                               "% 1–2 sao": round(s.low_star.mean() * 100, 1),
                                                               "% chê nhân viên": round(rate(s, "ST", -1), 1),
                                                               "% khen không gian": round(rate(s, "SP", 1), 1)}),
                                          include_groups=False).reset_index().rename(columns={"nhom_quan": "Nhóm quán"})
    st.dataframe(cmpg, hide_index=True)
    st.caption("Nhóm có ít quán (ví dụ TocoToco chỉ 1 quán, 6 review) không nên đọc như xu hướng của cả thương hiệu.")

# ---------------- 3. Chê gì kéo điểm xuống ----------------
with tabs[2]:
    st.subheader("Chê khía cạnh nào thì dễ bị 1–2 sao nhất?")
    orr = load_table("T08_odds_ratio")
    che = orr[orr.huong == "che"].copy()
    che["Nhãn"] = che.khia_canh + " (n=" + che.n_feature.astype(str) + ")"
    base = alt.Chart(che).encode(y=alt.Y("Nhãn:N", sort=alt.EncodingSortField("OR", order="descending"), title=None, axis=alt.Axis(labelLimit=320)))
    pts = base.mark_point(color=RED, filled=True, size=70).encode(
        x=alt.X("OR:Q", scale=alt.Scale(type="log"), title="Odds ratio (thang log, khoảng tin cậy 95%)"),
        tooltip=["khia_canh", alt.Tooltip("OR:Q", format=".1f"), alt.Tooltip("CI_low:Q", format=".1f"), alt.Tooltip("CI_high:Q", format=".1f"), "n_feature"])
    bars = base.mark_rule(color=RED).encode(x="CI_low:Q", x2="CI_high:Q")
    one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4], color="#555").encode(x="x:Q")
    with st.container(border=True):
        st.altair_chart(bars + pts + one, height=300)
    st.markdown(
        "- Chê **nhân viên** là dấu hiệu mạnh nhất của review 1–2 sao, tiếp theo là **giá**, **đồ uống**, **tốc độ** và **vệ sinh**.\n"
        "- Chê **không gian** gần như không làm tăng khả năng bị 1–2 sao (khoảng tin cậy chứa số 1, chỉ 33 lượt chê). "
        "Nhưng *khen* không gian lại giảm khả năng này rõ rệt, nghĩa là không gian là điểm cộng chứ không phải điểm gây mất khách.")
    with st.expander("Cách đọc đúng con số này"):
        st.markdown(
            "- Odds ratio đo mức *đi cùng nhau*, không chứng minh nhân quả. Lời chê và số sao thấp vốn liên quan chặt, nên con số tuyệt đối rất lớn. "
            "Hãy đọc **thứ hạng** giữa các khía cạnh.\n"
            "- Giá chỉ có 36 lượt chê nên khoảng tin cậy rộng (5,7–38,2).\n"
            "- Khi bỏ 3 quán nhiều review nhất hoặc chỉ giữ review từ 5 từ trở lên, thứ hạng vẫn giữ nguyên (bảng dưới).")
    rob = load_table("T11_do_ben_OR").rename(columns={
        "mau": "Mẫu", "n": "Số review", "OR_ST_che": "OR chê nhân viên", "OR_DR_che": "OR chê đồ uống",
        "OR_PR_che": "OR chê giá", "OR_SP_che": "OR chê không gian", "OR_HY_che": "OR chê vệ sinh"})
    rob["Mẫu"] = rob["Mẫu"].replace({"Tat ca": "Tất cả", "Bo 3 quan nhieu review nhat": "Bỏ 3 quán nhiều review nhất",
                                      "Chi review >=5 tu": "Chỉ review từ 5 từ trở lên"})
    st.dataframe(rob, hide_index=True)

    st.subheader("Dự báo review 1–2 sao: mô hình nào tốt hơn?")
    cm = load_table("T09_so_sanh_mo_hinh")
    cm["Mô hình"] = ["M0 Tỷ lệ nền", "M1 Khía cạnh", "M2 TF-IDF", "M3 Kết hợp"]
    c3 = alt.Chart(cm).mark_bar(color=BLUE).encode(
        x=alt.X("Mô hình:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("PR_AUC:Q", title="PR-AUC (kiểm chứng chéo theo quán)"),
        tooltip=["Mô hình", "AUC", "PR_AUC", "Brier"])
    with st.container(border=True):
        st.altair_chart(c3, height=280)
    st.caption("Chia fold theo quán để quán trong tập kiểm tra không xuất hiện trong tập huấn luyện. Mô hình ngẫu nhiên đạt PR-AUC bằng tỷ lệ review 1–2 sao (khoảng 0,12). "
               "M1 kém M2 một chút nhưng giải thích được từng khía cạnh nên dùng M1 để diễn giải. M2 và M3 gần như ngang nhau.")

# ---------------- 4. Đọc review ----------------
with tabs[3]:
    st.subheader("Đọc review gốc")
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("Khía cạnh", list(ASPECT), format_func=ASPECT.get)
    pol = c2.segmented_control("Khen hay chê", ["Khen", "Chê", "Cả hai"], default="Chê")
    stars = c3.slider("Số sao", 1, 5, (1, 5))
    col = df["a_" + a]
    m = {"Khen": col == 1, "Chê": col == -1}.get(pol, col.isin([1, -1]))
    sel = df[m & df.rating.between(*stars)][["place", "rating", "year", "text"]].rename(
        columns={"place": "Quán", "rating": "Sao", "year": "Năm", "text": "Nội dung"})
    st.caption(f"{len(sel)} review phù hợp.")
    st.dataframe(sel.sample(min(len(sel), 300), random_state=1) if len(sel) > 300 else sel, hide_index=True,
                 column_config={"Nội dung": st.column_config.TextColumn(width="large")})
    st.caption("Nếu hơn 300 review, bảng hiển thị ngẫu nhiên 300 dòng. Từ điển có thể gắn sai một số review, xem tab Độ tin cậy.")

# ---------------- 5. Độ tin cậy ----------------
with tabs[4]:
    st.subheader("Từ điển tiếng Việt gắn khía cạnh chính xác đến đâu?")
    st.markdown("Nhóm gắn nhãn tay 150 review ngẫu nhiên. Từ điển chỉ được chỉnh trên 50 review đầu. 100 review còn lại (tập kiểm tra) không được dùng để chỉnh.")
    v = load_table("T06_danh_gia_tu_dien_test")
    v["Khía cạnh"] = v.aspect.map(ASPECT)
    v = v[["Khía cạnh", "n_true", "n_pred", "P", "R", "F1", "acc_polarity"]].rename(columns={
        "n_true": "Số review thật", "n_pred": "Số từ điển bắt", "P": "Precision", "R": "Recall", "F1": "F1 phát hiện",
        "acc_polarity": "Đúng khen/chê"})
    st.dataframe(v, hide_index=True)
    st.warning(
        "**Giới hạn cần biết.**\n"
        "- Nhãn kiểm chứng khởi tạo bằng AI rồi được một thành viên nhóm rà soát (sửa 8/150 dòng), không phải hai người gắn độc lập.\n"
        "- Với 100 review kiểm tra, khoảng tin cậy rộng (ví dụ F1 của giá nằm trong 0,70–0,97).\n"
        "- Vệ sinh, tốc độ, chỗ đậu xe và vị trí có quá ít nhãn (chỗ đậu xe không có nhãn nào), chỉ nên xem là mô tả.\n"
        "- Từ điển có sửa thêm dựa trên lỗi quan sát ở review 1–2 sao của toàn bộ dữ liệu, nên mối liên hệ giữa lời chê và số sao có thể hơi cao hơn thực tế.")
    st.subheader("Dữ liệu đã làm sạch thế nào?")
    t1 = load_table("T01_lam_sach_tom_tat").rename(columns={"buoc": "Bước", "so_dong": "Số dòng"})
    st.dataframe(t1, hide_index=True)

# ---------------- 6. TikTok ----------------
with tabs[5]:
    st.subheader("TikTok: chỉ mô tả, không dự báo")
    st.markdown("Nhóm thu 160 video bằng 8 từ khóa kiểu “Highlands + Gia Nghĩa / Đắk Nông”. Sau khi đọc và lọc nhiễu, kết quả như sau.")
    t13 = load_table("T13_tiktok_loc_nhieu").rename(columns={"nhom": "Nhóm", "so_video": "Số video", "median_luot_xem": "Lượt xem (trung vị)"})
    c4 = alt.Chart(t13).mark_bar().encode(
        y=alt.Y("Nhóm:N", sort="-x", title=None, axis=alt.Axis(labelLimit=380)), x=alt.X("Số video:Q"),
        color=alt.condition(alt.datum["Nhóm"] == "Highlands Coffee", alt.value(RED), alt.value(GREY)),
        tooltip=["Nhóm", "Số video", "Lượt xem (trung vị)"])
    with st.container(border=True):
        st.altair_chart(c4, height=300)
    st.markdown("Chỉ **58/160 video (36%)** thật sự nói về Highlands Coffee. Trong 58 video đó **không video nào** nhắc Gia Nghĩa hay Đắk Nông.")
    t14 = load_table("T14_tiktok_chu_de_HC").rename(columns={"chu_de": "Chủ đề", "so_video": "Số video", "median_luot_xem": "Lượt xem (trung vị)", "median_like": "Like (trung vị)"})
    st.dataframe(t14[["Chủ đề", "Số video", "Lượt xem (trung vị)", "Like (trung vị)"]], hide_index=True)
    st.info("Kết luận đúng chỉ là TikTok không đủ dữ liệu để nói về khách Highlands ở Gia Nghĩa. "
            "Không suy ra “Highlands chưa có mặt trên TikTok ở đây”, vì nhóm chỉ lấy 20 video mỗi từ khóa. "
            "Phân loại sơ bộ bằng quy tắc từ khóa, sau đó một thành viên nhóm gắn lại toàn bộ 160 video (trùng 83% với quy tắc). Mỗi chủ đề chỉ có 4–15 video nên lượt xem chỉ mang tính gợi ý.")
