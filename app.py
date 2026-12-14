import io
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Cấu hình trang web rộng rãi, tiêu đề chuyên nghiệp
st.set_page_config(
    page_title="Mô phỏng Quản lý Nhiệt Pin EV (TP.HCM - ĐBSCL)",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 Mô phỏng Quản lý Nhiệt Pin Xe Điện (Hành trình TP.HCM – Cần Thơ)")
st.caption("Mô hình nhiệt Lõi – Vỏ (2-Node) kết hợp thuật toán làm mát dự báo trước (LSTM–NMPC)")

# ==============================================================================
# THANH BÊN TRÁI (SIDEBAR): CÁC THANH TRƯỢT ĐIỀU KHIỂN CHO NGƯỜI DÙNG
# ==============================================================================
st.sidebar.header("⚙️ Thiết lập kịch bản vận hành")

T_moi_truong = st.sidebar.slider(
    "Nhiệt độ trời nắng ngoài trời (°C)",
    min_value=28.0, max_value=42.0, value=38.0, step=0.5
)
bat_du_bao_AI = st.sidebar.checkbox(
    "Bật AI Dự báo làm mát trước (LSTM–NMPC)",
    value=True
)
tam_nhin_du_bao = st.sidebar.slider(
    "Tầm nhìn dự báo của AI (phút)",
    min_value=0, max_value=20, value=12, step=1,
    disabled=not bat_du_bao_AI
)
cong_suat_lam_mat = st.sidebar.slider(
    "Công suất tối đa hệ thống làm mát (%)",
    min_value=40, max_value=100, value=75, step=5
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Gợi ý thử nghiệm:** Kéo nhiệt độ lên **40°C**, sau đó bật/tắt ô **AI Dự báo** "
    "để thấy sự khác biệt ở chặng sạc nhanh DC cuối hành trình."
)

# ==============================================================================
# TÍNH TOÁN MÔ PHỎNG VẬT LÝ (2-NODE ELECTRO-THERMAL MODEL)
# ==============================================================================
dt = 60.0
so_buoc = 90
thoi_gian = np.arange(0, so_buoc)

dong_dien = np.zeros(so_buoc)
dong_dien[0:35] = 35.0 + 10.0 * np.sin(np.linspace(0, 8 * np.pi, 35))  # Nội đô TP.HCM
dong_dien[35:70] = 115.0  # Cao tốc Trung Lương - Mỹ Thuận
dong_dien[70:90] = 160.0  # Sạc nhanh DC

T_mat_duong = T_moi_truong + 18.0

C_loi, C_vo = 42000.0, 14000.0
R_loi_vo, R_lam_mat, R_noi = 0.045, 0.030, 0.032
h_amb_A = 12.0

Tc_truyen_thong = np.zeros(so_buoc)
Ts_truyen_thong = np.zeros(so_buoc)
P_dien_truyen_thong = np.zeros(so_buoc)

Tc_du_bao = np.zeros(so_buoc)
Ts_du_bao = np.zeros(so_buoc)
P_dien_du_bao = np.zeros(so_buoc)

Tc_truyen_thong[0] = Ts_truyen_thong[0] = T_moi_truong - 3.0
Tc_du_bao[0] = Ts_du_bao[0] = T_moi_truong - 3.0
Q_max = (cong_suat_lam_mat / 100.0) * 3200.0

for t in range(so_buoc - 1):
    I = dong_dien[t]
    Q_sinh_ra = (I ** 2) * R_noi
    T_nguon_nong_ngoai = 0.6 * T_moi_truong + 0.4 * T_mat_duong

    # A. Truyền thống (đo vỏ pin)
    if Ts_truyen_thong[t] > 34.0:
        Q_hut_A = Q_max
    elif Ts_truyen_thong[t] > 32.0:
        Q_hut_A = 0.4 * Q_max
    else:
        Q_hut_A = 0.0

    Q_loi_ra_vo_A = (Tc_truyen_thong[t] - Ts_truyen_thong[t]) / R_loi_vo
    Q_nong_xam_nhap_A = h_amb_A * (T_nguon_nong_ngoai - Ts_truyen_thong[t])

    Tc_truyen_thong[t + 1] = Tc_truyen_thong[t] + (Q_sinh_ra - Q_loi_ra_vo_A) * dt / C_loi
    Ts_truyen_thong[t + 1] = Ts_truyen_thong[t] + (Q_loi_ra_vo_A + Q_nong_xam_nhap_A - Q_hut_A) * dt / C_vo
    P_dien_truyen_thong[t] = (Q_hut_A / 2.6) / 1000.0

    # B. AI Dự báo trước (Pre-cooling)
    if bat_du_bao_AI:
        buoc_nhin = min(so_buoc, t + tam_nhin_du_bao + 1)
        dong_tuong_lai_tb = np.mean(dong_dien[t:buoc_nhin])
        if dong_tuong_lai_tb > 85.0 and Tc_du_bao[t] > 29.5:
            Q_hut_B = 0.65 * Q_max
        elif Tc_du_bao[t] > 35.5:
            Q_hut_B = Q_max
        elif Tc_du_bao[t] > 32.0:
            Q_hut_B = 0.35 * Q_max
        else:
            Q_hut_B = 0.0
    else:
        Q_hut_B = Q_hut_A

    Q_loi_ra_vo_B = (Tc_du_bao[t] - Ts_du_bao[t]) / R_loi_vo
    Q_nong_xam_nhap_B = h_amb_A * (T_nguon_nong_ngoai - Ts_du_bao[t])

    Tc_du_bao[t + 1] = Tc_du_bao[t] + (Q_sinh_ra - Q_loi_ra_vo_B) * dt / C_loi
    Ts_du_bao[t + 1] = Ts_du_bao[t] + (Q_loi_ra_vo_B + Q_nong_xam_nhap_B - Q_hut_B) * dt / C_vo
    P_dien_du_bao[t] = (Q_hut_B / 2.9) / 1000.0

# ==============================================================================
# HIỂN THỊ THẺ CHỈ SỐ TỔNG QUAN (KPI METRIC CARDS)
# ==============================================================================
max_Tc_A = np.max(Tc_truyen_thong)
max_Tc_B = np.max(Tc_du_bao)
dien_A = np.sum(P_dien_truyen_thong) / 60.0
dien_B = np.sum(P_dien_du_bao) / 60.0

col1, col2, col3 = st.columns(3)
col1.metric(
    label="Đỉnh nhiệt LÕI (Truyền thống)",
    value=f"{max_Tc_A:.1f} °C",
    delta="Vượt ngưỡng 40°C" if max_Tc_A > 40.0 else "Trong ngưỡng an toàn",
    delta_color="inverse"
)
col2.metric(
    label="Đỉnh nhiệt LÕI (AI Dự báo)",
    value=f"{max_Tc_B:.1f} °C" if bat_du_bao_AI else "Đang tắt AI",
    delta=f"{max_Tc_B - max_Tc_A:.1f} °C so với truyền thống" if bat_du_bao_AI else None,
    delta_color="inverse"
)
col3.metric(
    label="Điện năng tiêu thụ làm mát",
    value=f"{dien_B:.2f} kWh" if bat_du_bao_AI else f"{dien_A:.2f} kWh",
    delta=f"{dien_B - dien_A:+.2f} kWh so với truyền thống" if bat_du_bao_AI else None,
    delta_color="inverse"
)

# ==============================================================================
# VẼ BIỂU ĐỒ KẾT QUẢ & NÚT TẢI ẢNH CHẤT LƯỢNG CAO
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
)
plt.subplots_adjust(hspace=0.18)

ax1.axvspan(0, 35, color="#E8F0FE", alpha=0.55, label="Chặng 1: Nội đô TP.HCM")
ax1.axvspan(35, 70, color="#FEF7E0", alpha=0.65, label="Chặng 2: Cao tốc đi Cần Thơ")
ax1.axvspan(70, 90, color="#FCE8E6", alpha=0.55, label="Chặng 3: Sạc nhanh DC")

ax1.axhline(40.0, color="#D93025", linestyle="--", linewidth=1.3, label="Ngưỡng cảnh báo lão hóa (40°C)")
ax1.plot(thoi_gian, Tc_truyen_thong, color="#D93025", linewidth=2.5, label="Nhiệt độ LÕI - Truyền thống")
ax1.plot(thoi_gian, Ts_truyen_thong, color="#F29900", linestyle=":", linewidth=1.8, label="Nhiệt độ VỎ - Truyền thống")

if bat_du_bao_AI:
    ax1.plot(thoi_gian, Tc_du_bao, color="#1A73E8", linewidth=2.8, label="Nhiệt độ LÕI - AI Dự báo trước")

ax1.set_ylabel("Nhiệt độ pin (°C)", fontsize=11, fontweight="bold")
ax1.set_title(
    f"Diễn biến Nhiệt Pin 90 phút (Trời nắng {T_moi_truong}°C | Mặt đường {T_mat_duong}°C)",
    fontsize=12.5, fontweight="bold", pad=10
)
ax1.set_ylim(25, 48)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

ax2.fill_between(thoi_gian, P_dien_truyen_thong, color="#D93025", alpha=0.22, label="Công suất lạnh - Truyền thống")
ax2.plot(thoi_gian, P_dien_truyen_thong, color="#D93025", linewidth=1.5)
if bat_du_bao_AI:
    ax2.fill_between(thoi_gian, P_dien_du_bao, color="#1A73E8", alpha=0.32, label="Công suất lạnh - AI Dự báo")
    ax2.plot(thoi_gian, P_dien_du_bao, color="#1A73E8", linewidth=1.8)

ax2.set_xlabel("Thời gian hành trình (phút)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Công suất lạnh (kW)", fontsize=11, fontweight="bold")
ax2.set_ylim(0, 1.6)
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(loc="upper left", fontsize=8.5)

st.pyplot(fig)

# Nút cho phép đồng nghiệp tải biểu đồ độ phân giải cao (300 DPI)
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
st.download_button(
    label="📥 Tải biểu đồ kết quả (PNG 300 DPI)",
    data=buf.getvalue(),
    file_name=f"mo_phong_nhiet_pin_{int(T_moi_truong)}C.png",
    mime="image/png"
)
