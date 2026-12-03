# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số pretrained COCO của YOLO26n). Cả 3 vòng huấn luyện (`round0`, `round1`, `round2`) đều dùng cùng trọng số khởi tạo và cùng cấu hình cố định: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23` (chỉ huấn luyện đầu phát hiện), `optimizer=AdamW`, `lr0=0.001`, `lrf=0.1`, `seed=19`.
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):**
  - Tổng cộng **30 ảnh test** từ 3 đoạn ghi (`R04`, `R05`, `R06` — mỗi đoạn 10 ảnh), trong đó có 4 ảnh không chứa vật thể đạt tiêu chí (`d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
  - Tổng cộng **98 box** (trung bình 3,27 box/ảnh), phân bố theo lớp:
    - `car`: **81** box (82,7%)
    - `truck`: **7** box (7,1%)
    - `pedestrian`: **10** box (10,2%)
  - Bộ test được chốt từ đầu trước khi đánh giá baseline và giữ nguyên SHA-256 (`29ce4c71fedb4fbcaaf1cdd76001c9d5638f20c3aa1f5ed23ed3ae26460e6603`) xuyên suốt mọi vòng.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:**
  - Dùng lệnh `python3 tools/al.py init --seed 42` để chọn 20 ảnh từ `data/pool/images/`.
  - **Lý do:** Cách chọn phân tầng theo đoạn ghi đảm bảo 20 ảnh trải đều trên toàn bộ 7 đoạn ghi của pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và mọi ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Nhờ đó tập khởi đầu có độ đa dạng bối cảnh, góc nhìn và ánh sáng tốt, tránh trùng lặp khung hình liên tiếp. Tập vòng 0 gồm 40 box (30 `car`, 6 `truck`, 4 `pedestrian`; 4 ảnh trống).
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt chẽ [docs/GUIDELINE.md](docs/GUIDELINE.md) (ngưỡng chiều cao ≥ 16 px trên ảnh 480 × 300, không gán xe buýt, người đạp xe, bóng đổ hay nắp capo) và giữ nhất quán các trường hợp biên sau:
  - **Người đang cúi/với vào cốp xe mở ngoài cabin** (`d19_266.jpg`): vẫn gán `pedestrian` cho phần thân người đứng bên ngoài xe (không coi là người ngồi trong xe).
  - **Xe RV / xe nhà di động (motorhome) thân hộp cỡ lớn và xe chuyên dụng lắp khung cao** (`d19_272.jpg`): gán `truck` nhất quán thay vì `car`.
  - **Xe bị cắt gần hết ở sát mép ảnh, chỉ còn một mảng hẹp không rõ chủng loại** (`d19_184.jpg` góc trái): bỏ qua, không cố đoán nhãn.
  - **Cụm xe chở hàng/khung kéo tối màu chạy ngay phía trước cùng một đoạn ghi** (`d19_051.jpg`, `d19_075.jpg`, `d19_228.jpg`, `d19_127.jpg`): giữ nhất quán cách đóng khung và lớp `truck` giữa các khung hình cùng đoạn ghi để tránh gây nhiễu tín hiệu học.

## 2. Kết quả từng phase

Bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.619 | 0.796 | 0.796 | 0.796 | 0.885 | 0.196 | 0.778 |
| round0 | 20 | 0.700 | 0.851 | 0.816 | 0.833 | 0.925 | 0.476 | 0.698 |
| round1 | 35 | 0.745 | 0.862 | 0.827 | 0.844 | 0.941 | 0.524 | 0.769 |
| round2 | 50 | 0.740 | 0.866 | 0.857 | 0.862 | 0.942 | 0.543 | 0.735 |

## 3. Từng vòng active learning

Số ảnh mẫu số lấy từ `selections/roundN.txt`; thống kê chỉnh sửa lấy từ `labels/roundN.edits.json`. Cả hai vòng đều đã duyệt đủ 100% ảnh model chọn (chưa thực hiện vòng 3 tự chọn).

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 11 / 0 / 8 / 11 | `d19_091.jpg` (độ bất định 0,8920): cảnh ngược sáng mạnh có nhiều bóng cây, chiếc SUV tối màu bị cắt ở mép phải hòa vào nền hiên nhà khiến model vẽ chồng cả `car` lẫn một box `truck` quá khổ (đã xóa box `truck` thừa). `d19_228.jpg` (độ bất định 0,8768): nhiều xe chồng lấp gần ngã tư và xe tải trắng bị xe con phía trước che một phần, làm model gán trùng cả `car` và `truck` lên cùng vùng xe và lệch cạnh box. |
| round2 | 15 / 15 | 41 / 1 / 0 / 2 / 1 | `d19_117.jpg` (độ bất định 0,8183, cao nhất vòng 2): ngã tư rộng có các xe ở xa sát ngưỡng 16 px; một xe SUV nhỏ kích thước `18×18 px` nhìn từ phía sau có dáng hộp khiến model gán trùng đồng thời cả `car` và `truck` lên cùng một tọa độ (đã xóa box `truck` thừa). `d19_094.jpg` (độ bất định 0,5891): có xe ở làn xa bị sót pre-label (đã thêm 1 box `car`). Ngoài ra có 2 ảnh trống `d19_048.jpg`, `d19_061.jpg` được chọn với điểm bất định 0,5000 (0 box gợi ý). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Huấn luyện trên nhãn tự gán giúp chất lượng tổng thể cải thiện rõ rệt so với baseline COCO (`0` ảnh train): `mAP50` tăng từ **0,619** lên **0,700** (`round0`), đạt đỉnh **0,745** (`round1`) và ở mức **0,740** (`round2`, tăng ròng **+0,121**).
  - Các chỉ số tại ngưỡng tin cậy 0,25 tăng đều liên tục qua mọi vòng: `Precision` tăng từ **0,796 → 0,851 → 0,862 → 0,866** (+0,070), `Recall` tăng từ **0,796 → 0,816 → 0,827 → 0,857** (+0,061) và `F1` tăng từ **0,796 → 0,833 → 0,844 → 0,862** (+0,066).
  - Xét từng lớp từ `baseline` đến `round2`:
    - `car`: `AP50` tăng đều từ **0,885 → 0,925 → 0,941 → 0,942** (+0,057); TP tăng từ 67 lên 73 trên 81 GT, FN giảm từ 14 xuống 8, F1 tăng từ 0,859 lên 0,901.
    - `truck`: `AP50` tăng mạnh từ **0,196 → 0,476 → 0,524 → 0,543** (+0,347); FP giảm mạnh từ 11 xuống còn 4 (Precision tăng từ 0,267 lên 0,500, F1 tăng từ 0,364 lên 0,533), trong khi TP giữ nguyên 4/7 (Recall 0,571).
    - `pedestrian`: `AP50` dao động và thấp hơn nhẹ so với baseline (**0,778 → 0,698 → 0,769 → 0,735**, ròng -0,043), dù ở `round2` các chỉ số ngưỡng 0,25 (TP=7, FP=1, FN=3, Precision=0,875, Recall=0,700, F1=0,778) đã trở về bằng đúng baseline.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất về AP50:** `truck` (+0,347, từ 0,196 lên 0,543). Nguyên nhân chính là định nghĩa `truck` của COCO lệch khá xa guideline bài lab (baseline hay gán nhầm pickup, xe buýt, rơ-moóc thành `truck`, gây tới 11 FP trên 7 GT). Sau khi fine-tune bằng nhãn đúng guideline, model học bỏ các nhận nhầm này (FP giảm từ 11 xuống 4), kéo Precision và AP50 tăng vọt.
  - **Có kết quả thấp nhất (`AP50` cuối cùng):** `truck` vẫn có AP50 thấp nhất ở `round2` (**0,543**, F1 **0,533**). Lý do là dữ liệu train mất cân bằng nghiêm trọng — toàn bộ 50 ảnh train chỉ có **14 box `truck`** (6 ở vòng 0, 6 ở vòng 1, 2 ở vòng 2) so với **127 box `car`**, trong khi `truck` rất đa dạng hình dáng (xe thùng kín, xe chuyên dụng, RV) nên model vẫn dễ nhầm với `car` hoặc nhận nhầm vật khối hộp ở rìa ảnh.
  - **Cải thiện kém nhất so với baseline:** `pedestrian` (-0,043 về AP50 so với baseline). Pretrained COCO vốn đã rất mạnh ở lớp `person`, nhưng tập train 50 ảnh của ta chỉ cung cấp đúng **12 box `pedestrian`** (4 box mỗi vòng) và hầu như không có mẫu âm tính khó là người đạp xe. Việc fine-tune head trên quá ít mẫu làm lệch nhẹ phân phối điểm tin cậy (calibration) trong khi vẫn giữ lại lỗi nhận nhầm người đạp xe từ COCO (1 FP có confidence cao `0,665` trên tập chỉ có 10 GT kéo tụt diện tích dưới đường cong PR).

- **Lỗi theo ID ảnh (trên model `round2`, ngưỡng tin cậy ≥ 0,25):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_253.jpg` (`pedestrian`, hộp GT `[259, 146, 265, 175]`, kích thước `6×29 px`, không có dự đoán chồng lấp): đây là người đi bộ đứng ở giữa nhóm 3 người qua đường, bị che khuất một phần phía sau người đi trước nên thân người hiện ra rất hẹp (bề rộng chỉ 6 px) và tối màu hòa vào nền cây/tòa nhà phía sau. Model phát hiện được 2 người đứng rõ ở hai bên nhưng bỏ sót người bị che ở giữa.
    - Ngoài ra, ở lớp `car`, `d19_145.jpg` (hộp GT `[164, 154, 187, 170]`, `23×16 px`, thấy rõ trong `results/round2/preview.jpg`) bỏ sót một xe con màu sáng chạy từ xa ở làn đối diện vì chiều cao vừa đúng ngưỡng tối thiểu 16 px, khiến đặc trưng bị mờ sau khi co giãn ảnh vào `imgsz=640`. Ở lớp `truck`, `d19_024.jpg` (GT `[275, 150, 320, 168]`) và `d19_272.jpg` (GT `[58, 126, 121, 167]`) bị bỏ sót do model phát hiện đúng vị trí (IoU lần lượt 0,88 và 0,82) nhưng gán nhầm nhãn thành `car`.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_253.jpg` (`pedestrian`, độ tin cậy `0,665`, hộp dự đoán `[440, 123, 466, 181]`, thấy rõ box đỏ ở mép phải trong `results/round2/preview.jpg`): đây là **người đang đạp xe đạp màu vàng**. Theo guideline, người đang ngồi/đạp xe đạp không được gán `pedestrian`. Giả thuyết: trọng số khởi tạo COCO gán mọi người đi xe đạp là `person`, còn tập train 50 ảnh hầu như thiếu mẫu âm tính có người đạp xe để model học loại trừ quy tắc này.
    - Ngoài ra, ở lớp `truck`, `d19_267.jpg` (ảnh test trống 0 GT) bị nhận nhầm 1 box `truck` (`conf=0,402`, `[384, 151, 453, 211]`) trên dãy thùng rác có bánh xe tối màu nằm dưới bóng cây bên lề phải — do hình khối chữ nhật sẫm màu kèm bánh xe dưới đáy giống đuôi xe tải nhỏ trong bóng tối, cộng với số mẫu `truck` huấn luyện quá ít nên biên quyết định của lớp `truck` còn lỏng.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **Phân bố theo đoạn ghi và mật độ vật thể:** Vòng 0 (chọn bằng `init --seed 42`) rải đều trên cả 7 đoạn ghi của pool, trung bình chỉ **2,00 box/ảnh** (40 box / 20 ảnh) và có **4 ảnh trống** (20%), nhiều cảnh đường thoáng, dễ nhận diện. Ngược lại, ảnh model chọn qua active learning tập trung vào các đoạn ghi đông đúc và phức tạp hơn (`R03`, `R07`, `R08` chiếm 10/15 ảnh ở vòng 1 và 12/15 ảnh ở vòng 2), với mật độ vật thể cao hơn hẳn — đặc biệt vòng 1 đạt **4,60 box/ảnh** (69 box / 15 ảnh, gấp 2,3 lần vòng 0, không có ảnh trống), vòng 2 đạt **2,93 box/ảnh** (44 box / 15 ảnh, gồm 2 ảnh trống được lấy theo quy tắc điểm 0,5 cho ảnh 0 box).
  - **Độ khó thị giác:** Ảnh model chọn đánh trúng các ca biên (hard examples) mà vòng 0 ít gặp: hàng xe đỗ/chờ đèn đỏ chồng lấp (`d19_085.jpg`, `d19_192.jpg`, `d19_129.jpg`), xe bị che khuất hoặc ngược sáng đậm (`d19_091.jpg`, `d19_228.jpg`, `d19_075.jpg`), và xe nhỏ ở xa sát ngưỡng 16 px dễ nhầm giữa `car` và `truck` (`d19_117.jpg`). Hiệu quả thể hiện trực tiếp qua tỷ lệ giữ nguyên pre-label tăng vọt từ **50/72 box (~69,4%)** ở vòng 1 lên **41/43 box (~95,3%)** ở vòng 2, và độ bất định trung bình của các ảnh đầu bảng giảm từ ~0,85–0,90 (vòng 1) xuống ~0,50–0,82 (vòng 2).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Phương sai thống kê rất lớn ở các lớp ít mẫu:** Toàn bộ 30 ảnh test chỉ có **7 box `truck`** và **10 box `pedestrian`** (so với 81 `car`). Chỉ cần đúng/sai lệch đi **1 box duy nhất** đã làm Recall nhảy ~14,3% (với `truck`) hoặc 10% (với `pedestrian`) và kéo `mAP50` dao động vài phần nghìn đến vài phần trăm. Vì vậy, mức giảm nhẹ `0,005` của `mAP50` từ `round1` (`0,745`) sang `round2` (`0,740`) nằm trong vùng nhiễu đo lường, không đủ bằng chứng để kết luận model vòng 2 kém hơn vòng 1 (thực tế Precision, Recall, F1 tổng thể và AP50 của cả `car` lẫn `truck` đều tăng ở `round2`).
  - **Phạm vi bối cảnh hẹp:** Ba đoạn ghi `R04`, `R05`, `R06` đều quay ban ngày trong cùng khu vực đô thị/ngoại ô thời tiết khô ráo, nên điểm đo không phản ánh được hiệu năng khi gặp ban đêm, mưa, sương mù, đường cao tốc hay khu vực đông người đi bộ.
  - **Không có tập validation tách biệt:** Vì chỉ có một bộ test cố định 30 ảnh, không thể dùng điểm test để tinh chỉnh siêu tham số hay ngưỡng tin cậy nếu không muốn bị overfit vào đúng 3 đoạn ghi test.

- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Dừng ở vòng:** Sau khi hoàn thành huấn luyện và đánh giá **`round2`** (tổng 50 ảnh train; lưu `results/round2/model.pt` thành `models/final.pt`).
  - **Lý do dừng:** Đã hoàn thành trọn vẹn 2 vòng active learning cốt lõi theo kế hoạch bài lab và quỹ thời gian; đồng thời đã thấy rõ dấu hiệu **lợi ích biên giảm dần** — `mAP50` tăng mạnh `+0,045` ở vòng 1 nhưng chững lại quanh `0,740–0,745` ở vòng 2, tỷ lệ sửa pre-label giảm mạnh (chỉ phải chỉnh 1, thêm 2, xóa 1 trên 44 box ở vòng 2) và điểm bất định trên pool đã hạ xuống đáng kể.
  - **Nếu có thêm hai giờ, tôi sẽ làm:**
    1. **Gán và chạy tiếp vòng 3** từ `selections/round3.txt`, kết hợp rà soát kỹ nhất quán nhãn giữa các vòng (`round0`–`round2`) đặc biệt ở ranh giới `car`/`truck` và ngưỡng kích thước 16 px.
    2. **Ưu tiên lấy mẫu cân bằng theo lớp (class-balanced active learning):** Chiến lược bất định hiện tại chưa có trọng số theo lớp nên vòng 2 chỉ bổ sung được 2 `truck` và 4 `pedestrian`. Tôi sẽ ưu tiên chọn thêm ảnh từ pool chứa `truck`, `pedestrian` bị che khuất và các mẫu âm tính khó (người đạp xe, xe buýt, thùng rác) để giảm trực tiếp các lỗi FP/FN đã phân tích.
    3. **Thử nghiệm có kiểm soát với tập validation tách từ pool (giữ nguyên bộ test không đụng tới):** Kiểm chứng tác động của việc tăng `imgsz` (ví dụ 800 hoặc 960 để bắt tốt hơn xe/người gần ngưỡng 16 px như `d19_145.jpg`, `d19_253.jpg`), mở khóa thêm một phần backbone (`freeze` thấp hơn 23) hoặc thử trọng số lớn hơn (`yolo26s.pt`) trước khi đánh giá một lần cuối trên bộ test.
