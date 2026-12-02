# Báo cáo Day 18

Mã số: 2A202603120
Link fork GitHub: https://github.com/tiennguyeniotd22-ops/K5-L2L3-Lab-Day18-NguyenAnhTien-2A202603120-DomainGap-Augmentation.git
Nơi train và thiết bị (CPU/GPU): Máy cá nhân · GPU (`device: "0"`)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Theo kết quả từ `python scripts/lab.py labels`, tập `test` (`results/test_labels.xml`, 24 ảnh `test_real`) còn `101 car, 23 person` (giữ nguyên `124`, chỉnh `0`, thêm `0`, xóa `19`), còn tập `train` (`results/train_labels.xml`, 30 ảnh `real_train`) có `135 car, 13 person` (giữ nguyên `145`, chỉnh `1`, thêm `2`, xóa `31`).

Khi rà lại từng ảnh, lỗi hay gặp nhất của nhãn gán sẵn từ YOLO26x là khoanh nhầm phần phản chiếu nắp capo và kính lái ở mép dưới ảnh (khoảng `y` từ 266 đến 300) thành `car`; em đã xóa lỗi này ở `r019.jpg`, `r030.jpg` bên tập test và ở 16 ảnh bên tập train (như `r045.jpg`, `r047.jpg`, `r060.jpg`, `r069.jpg`). Bên `test_labels.xml`, em cũng xóa các box người đang đi xe đạp bị gán thành `person` (`r011.jpg`, `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`), xóa biển báo/cọc bị nhận nhầm thành `car` (`r027.jpg`, `r029.jpg`, `r030.jpg`, `r031.jpg`) và box trùng ở `r028.jpg`. Bên `train_labels.xml`, em xóa thêm box thừa ở `r045.jpg`, `r058.jpg`, bổ sung 2 `person` bị sót ở `r058.jpg` và gộp lại box `car` bị tách đôi ở `r075.jpg`.

Ca khó quyết định nhất là các xe đỗ nối đuôi từ xa hoặc bị xe trước che mất phần lớn thân (như dãy xe bên trái trong `r045.jpg`, `r028.jpg` hay xe khuất một nửa ở `r075.jpg`) và mấy người đi sát nhau ở `r058.jpg`, vì ranh giới phần nhìn thấy chồng lên nhau khá rối và nhiều chi tiết gần ngưỡng `12×12` pixel.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 38.9 | 60.5 | 17.3 | 86.2 |
| synth_only | 32.1 | 42.6 | 21.6 | 95.5 |

Nếu chỉ train trên ảnh mô phỏng (`synth_only`), model đạt `95.5` AP50 trên `test_synth` nhưng sang `test_real` chỉ còn `32.1` (tụt `63.4` điểm AP50, recall ảnh thật chỉ đạt `28.2%`). Nhìn vào `results/synth_only_misses.jpg`, ảnh `r028.jpg` trượt sạch cả `15/15` xe và người, `r032.jpg` bỏ sót `10/11` đối tượng ở đoạn ngược sáng, `r020.jpg` sót `9/13`, `r015.jpg` sót `8/10` (cả chiếc xe trắng sát lề phải), `r011.jpg` sót `7/8` (bỏ qua luôn xe tải Penske) và `r026.jpg` sót `7/8` kèm một dự đoán nhầm khá to ở vùng kính lái phía dưới.

Sự chênh lệch lớn này đến từ bối cảnh và mức độ che khuất: ảnh thật (`r028.jpg`, `r015.jpg`) có nhiều xe đỗ san sát che nhau, bóng cây gắt và nhiều xe nhỏ ở xa, trong khi ảnh CARLA (`results/synth_only_batch.jpg`, `data/synth.csv`) có bề mặt mượt, đường thoáng hơn, gần một nửa (`217/448` ảnh) không có ô tô (`n_car = 0`) mà chủ yếu là 1–2 xe hoặc 1 người đi cạnh xe buýt CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong cả 4 lượt (`thu1` đến `thu4`), em chưa dùng bộ lọc thời tiết hay `synth.exclude` mà lấy mẫu cố định theo `seed=0` từ toàn bộ 448 ảnh synthetic (`200` ảnh cho `thu1`, `100` ảnh cho `thu2`–`thu4`), giữ nguyên `real: 1` (30 ảnh thật), `iterations: 400`, `imgsz: 480` và `freeze: 10`.

- `thu1` (`30 thật + 200 synth`, không augmentation): Em thử trộn thêm 200 ảnh mô phỏng vào 30 ảnh thật với kỳ vọng thêm dữ liệu đa dạng sẽ giúp model bớt quá khớp tập nhỏ. Kết quả AP50 thật tăng từ `38.9` (`real_only`) lên `52.9` (`car` `69.8`, `person` `36.0`, recall `53.2`, precision `78.6`), còn `test_synth` đạt `99.8`. Soi `results/thu1_batch.jpg` thấy ảnh và box vẫn chuẩn; trên `results/thu1_misses.jpg`, số lỗi sót ở `r020.jpg` giảm còn `6/13` và `r015.jpg` còn `5/10`, nhưng `r028.jpg` vẫn trượt `13/15` xe nhỏ hoặc bị che. Từ đây, em thử giảm xuống 100 ảnh synthetic ở lượt sau để xem tỉ lệ thật cao hơn có cải thiện thêm không.
- `thu2` (`30 thật + 100 synth`, không augmentation): Giảm synthetic từ 200 xuống 100 để tăng tỉ trọng ảnh thật trong mỗi epoch và tránh nghiêng nhiều về ảnh CARLA. Tuy nhiên AP50 thật lại giảm còn `48.1` (kém `thu1` `4.8` điểm), chủ yếu do `person` tụt từ `36.0` xuống `27.7` vì hụt mất một nửa số ảnh mô phỏng vốn có nhiều nhãn người. Em giữ bộ trộn `30+100` này làm mốc để đo riêng tác động của augmentation đơn giản ở `thu3`.
- `thu3` (`30 thật + 100 synth`, `augment: {"fliplr": 0.5}`): Bật lật ngang để nhân đôi biến thể hướng trái–phải của xe và người mà vẫn giữ tự nhiên phối cảnh đường. AP50 thật nhích lên `48.8` (`car` `69.0`, `person` `28.6`, recall tăng từ `57.3` lên `58.9`). Xem `results/thu3_batch.jpg`, những ảnh bị lật như `train-s-01-0056.jpg` hay `train-s-01-0030.jpg` (chữ CARLA lật ngược) đều giữ box `0` (`person`) ôm sát người đi bộ. Thấy hướng đi ổn, em giữ `fliplr: 0.5` và bật thêm augmentation nâng cao ở lượt kế tiếp.
- `thu4` (`30 thật + 100 synth`, `augment: {"fliplr": 0.5, "mosaic": 0.5}`): Bổ sung `mosaic: 0.5` để model tập nhận diện nhiều vật thể kích thước nhỏ hơn và làm quen cảnh ghép giữa thật với mô phỏng. Kết quả AP50 thật tăng vọt lên `52.3` (`car` `69.6`, `person` nhảy từ `28.6` lên `35.1`), `test_synth` đạt `100.0`. Kiểm tra `results/thu4_batch.jpg`, ô mosaic góc trên trái giữ box `0` (`person`) và `1` (`car`) bám đúng theo phần ảnh sau khi cắt ghép, các ô chưa ghép như `r046.jpg` và `train-s-01-0065.jpg` vẫn chính xác; trên `results/thu4_misses.jpg`, `r032.jpg` giảm sót xuống còn `6/11` và `r015.jpg` còn `4/10`, dù `r028.jpg` vẫn còn sót `12/15`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 38.9 | 60.5 | 17.3 | 52.4 | 66.3 | 86.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.1 | 42.6 | 21.6 | 28.2 | 77.8 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.9 | 69.8 | 36.0 | 53.2 | 78.6 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 52.3 | 69.6 | 35.1 | 57.3 | 69.6 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.8 | 69.0 | 28.6 | 58.9 | 70.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.1 | 68.5 | 27.7 | 57.3 | 77.2 | 100.0 |

Cấu hình em chọn là `thu1` (`real: 1`, `synth.count: 200`, `augment: {}`, `offline: {}`, `iterations: 400`, `imgsz: 480`, `freeze: 10`), đạt AP50 cao nhất trên 24 ảnh thật là `52.9`, tăng `+14.0` điểm AP50 so với `real_only` (`38.9`). Riêng lớp `person` tăng từ `17.3` lên `36.0` (`+18.7` điểm) và `car` tăng từ `60.5` lên `69.8` (`+9.3` điểm). Ngoài ra, `thu4` chỉ dùng `100` ảnh synthetic nhưng nhờ `fliplr` và `mosaic` cũng đạt `52.3` (kém `thu1` `0.6` điểm), gợi ý nếu kết hợp 200 ảnh synthetic với hai phép biến đổi này ở lần thử tiếp theo có thể sẽ còn cải thiện thêm.

Giới hạn cần lưu ý là tập `test_real` chỉ gồm 24 ảnh (`124` box, trong đó `person` chỉ có `23` mẫu). Việc thử nhiều lượt rồi chọn cấu hình tốt nhất trên đúng 24 ảnh đó dễ dẫn đến chọn cấu hình "hợp" với riêng tập nhỏ này; khoảng chênh sít sao `0.6` điểm giữa `thu1` và `thu4` hoàn toàn có thể đổi chiều khi thay `seed` lấy mẫu synthetic, và chưa thể khẳng định sẽ giữ nguyên mức chênh lệch khi chấm trên tập ảnh riêng của Coach.
