import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans'})
# drawn at print size: 16 cm wide, so font sizes below are real points
fig, ax = plt.subplots(figsize=(6.3, 3.9), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
W, H = 23, 16
def box(x, y, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1.0))
    ax.text(x+W/2, y+H-3.6, title, ha='center', va='center', fontsize=7.8, weight='bold', color='#1b2a41')
    ax.text(x+W/2, y+(H-6)/2, '\n'.join(lines), ha='center', va='center', fontsize=6.4, color='#222', linespacing=1.3)
def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.9, color='#444', shrinkA=0, shrinkB=0))
B = ('#eef3fb', '#2a5ea8'); G = ('#f1f7ec', '#4c8a2e'); O = ('#fbf1e8', '#b5651d')
top, bot = 37, 6
xs = [0.5, 26, 51.5, 76.5]
box(xs[0], top, 'Ảnh đầu vào', ['JPG/PNG, uint8', 'chuẩn hướng EXIF', 'cạnh dài ≤ 256 px'], *B)
box(xs[1], top, 'Tiền xử lý', ['gray-world', 'CLAHE trên L*', 'mặt nạ chói G'], *B)
box(xs[2], top, 'Tách lá L', ['HSV + hạt giống ExG', 'mở, đóng 3×3', '(Thuật toán 3.1)'], *B)
box(xs[3], top, 'Tổn thương D', ['K-means (a*, b*), K = 3', 'cụm xa cụm đông nhất', '(Thuật toán 3.2)'], *B)
box(xs[3], bot, 'Tỷ lệ diện tích', ['r = |D| / |L|', '4 mức: <1, 1–5,', '5–20, ≥20 %'], *G)
box(xs[2], bot, '403 đặc trưng', ['vùng tổn thương 135', 'toàn lá 268'], *G)
box(xs[1], bot, 'Phân lớp', ['k-NN, LDA + k-NN', 'hoặc kernel ridge', '(Thuật toán 3.3)'], *O)
box(xs[0], bot, 'Kết quả', ['nhãn bệnh hoặc', '“chưa đủ bằng chứng”'], *O)
yt, yb = top+H/2, bot+H/2
for a, b in ((0, 1), (1, 2), (2, 3)): arrow(xs[a]+W+0.3, yt, xs[b]-0.3, yt)
for a, b in ((3, 2), (2, 1), (1, 0)): arrow(xs[a]-0.3, yb, xs[b]+W+0.3, yb)
arrow(xs[3]+W/2, top-0.3, xs[3]+W/2, bot+H+0.3)
yy = top+H+4.5
ax.plot([xs[0]+W/2, xs[0]+W/2, xs[2]+W/2], [top+H+0.5, yy, yy], ls='--', lw=0.8, color='#777')
ax.annotate('', xy=(xs[2]+W/2, top+H+0.5), xytext=(xs[2]+W/2, yy), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#777', ls='--', shrinkA=0, shrinkB=0))
ax.text(xs[1]+W/2, yy+1.6, 'mặt nạ lá tính trên ảnh RGB gốc', ha='center', fontsize=6.2, color='#555', style='italic')
fig.savefig('results/figures_ch4/Hinh_3_1_pipeline.png', bbox_inches='tight', pad_inches=0.03)
