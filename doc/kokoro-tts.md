# Kokoro TTS — Nguyên lý huấn luyện giọng nói

## 1. Tổng quan

Kokoro sử dụng kiến trúc **StyleTTS2** để tổng hợp giọng nói. Quá trình huấn luyện gồm hai giai đoạn (Stage 1 và Stage 2), mỗi giai đoạn tập trung vào một khía cạnh khác nhau của chất lượng âm thanh.

---

## 2. Nguyên lý hoạt động

### Đầu vào
- **Văn bản (text):** Được chuyển thành chuỗi âm vị (phoneme) thông qua bộ G2P tiếng Việt (`vig2p`)
- **Âm thanh (audio):** File WAV 24kHz mono, được chuyển thành mel spectrogram — một biểu diễn 2D của âm thanh theo thời gian và tần số

### Kiến trúc mô hình
Mô hình gồm các thành phần chính:

| Thành phần | Vai trò |
|---|---|
| `text_encoder` | Mã hóa chuỗi âm vị thành vector đặc trưng |
| `bert` / `bert_encoder` | Trích xuất đặc trưng ngữ cảnh từ văn bản (dùng PL-BERT) |
| `predictor` | Dự đoán thời lượng và F0 (cao độ) của từng âm vị |
| `decoder` (iSTFTNet) | Chuyển đặc trưng âm học thành dạng sóng âm thanh |
| `text_aligner` | Căn chỉnh văn bản với âm thanh (CTC alignment) |

---

## 3. Hai giai đoạn huấn luyện

### Stage 1 — Huấn luyện căn chỉnh và dự đoán

**Mục tiêu:** Dạy mô hình "khớp" văn bản với âm thanh — biết âm vị nào tương ứng với đoạn âm thanh nào, và bao lâu.

**Những gì được huấn luyện:**
- Căn chỉnh text–audio (monotonic alignment)
- Dự đoán thời lượng âm vị (duration)
- Dự đoán F0 (tần số cơ bản — quyết định cao độ giọng)
- Tái tạo mel spectrogram từ đặc trưng

**Kết quả:** Mô hình nói đúng, nhưng có thể nghe hơi cứng/robot vì chưa qua GAN.

**Điều kiện kết thúc:** Chạy đủ số epoch được cấu hình (mặc định 20 epoch)

---

### Stage 2 — Huấn luyện đối kháng (GAN)

**Mục tiêu:** Cải thiện chất lượng âm thanh để nghe tự nhiên hơn, giảm hiện tượng robot/méo tiếng.

Stage 2 có **3 giai đoạn con** diễn ra tuần tự:

| Giai đoạn | Khi nào | Mô tả |
|---|---|---|
| **Pre-joint** | Epoch đầu đến `joint_epoch` | Chỉ học alignment, F0, duration. GAN chưa bật (Gen/Disc Loss = 0) |
| **Joint** | Sau `joint_epoch` | GAN bật — Generator và Discriminator bắt đầu "thi đấu". Giọng bắt đầu tự nhiên hơn |
| **Diff** | Sau `diff_epoch` | Diffusion refinement — tinh chỉnh chi tiết cuối cùng |

**Mô hình WavLM** (`microsoft/wavlm-base-plus`) được tải từ HuggingFace (cache local sau lần đầu) để tính SLM Loss — đảm bảo đặc trưng ngữ nghĩa của giọng được bảo toàn trong quá trình GAN.

---

## 4. Các chỉ số Loss — Ý nghĩa và khoảng giá trị

### Stage 1

| Loss | Ý nghĩa | Khoảng tốt |
|---|---|---|
| **Val Loss** | Mel Loss trên tập validation — đánh giá khả năng tổng quát hóa | < 0.4 xuất sắc, 0.4–0.6 tốt, > 0.8 kém |
| **Mel Loss** | Sai số tái tạo mel spectrogram. Chỉ số chính đánh giá chất lượng âm thanh | Càng thấp càng tốt, nên < 0.5 sau nhiều epoch |
| **Mono Loss** | Sai số căn chỉnh đơn điệu (monotonic alignment) giữa text và audio | < 0.1 tốt; giảm đều là dấu hiệu tốt |
| **S2S Loss** | Sai số dự đoán chuỗi âm vị (sequence-to-sequence) | Giảm → mô hình hiểu cấu trúc ngôn ngữ tốt hơn |
| **SLM Loss** | Sai số đặc trưng WavLM — đo độ tương đồng ngữ nghĩa của giọng | Ổn định hoặc giảm nhẹ |

### Stage 2

| Loss | Ý nghĩa | Khoảng tốt |
|---|---|---|
| **Val Loss** | Mel Loss trên tập validation | < 0.6 tốt; quan trọng nhất là xu hướng giảm |
| **Dur Loss** | Sai số dự đoán thời lượng âm vị — ảnh hưởng đến nhịp điệu | < 1.0 tốt, 1–2 chấp nhận, > 3 kém |
| **F0 Loss** | Sai số dự đoán tần số cơ bản (cao độ). **Quan trọng với tiếng Việt có 6 thanh điệu** | < 5.0 tốt, 5–10 trung bình, > 15 kém |
| **Gen Loss** | Generator học "đánh lừa" Discriminator. Dao động mạnh là bình thường trong GAN | Cân bằng với Disc Loss là lý tưởng |
| **Disc Loss** | Discriminator học phân biệt âm thanh thật/giả | Nên cân bằng với Gen Loss; = 0 trước `joint_epoch` |
| **LM Loss** | Sai số WavLM — đảm bảo giọng tổng hợp giữ được đặc trưng ngữ nghĩa | Giảm hoặc ổn định |

### Thông số voicepack (theo dõi khi TensorBoard trích xuất)

| Thông số | Ý nghĩa | Khoảng an toàn |
|---|---|---|
| **acoustic_norm** | Độ lớn vector phong cách âm học (style_encoder) | 5–15. < 1 = encoder bị collapse |
| **prosodic_norm** | Độ lớn vector ngữ điệu (predictor_encoder) | 10–40 bình thường ở Stage 2. > 100 cần lo |

---

## 5. Kết quả huấn luyện giọng Diễm My (diem-my)

### Dữ liệu
- **43 clip** âm thanh (~5–8 phút), 24kHz mono WAV
- Giọng nữ miền Nam, phong cách thanh lịch

### Stage 1 — 20 epoch

| Epoch | Mel Loss | Mono Loss | Val Loss |
|---|---|---|---|
| 18 | ~0.47 | ~0.09 | 0.576 |
| 19 | ~0.46 | ~0.10 | 0.474 |
| 20 | ~0.45 | ~0.07 | **0.429** |

**Nhận xét:**
- Validation loss giảm đều → mô hình học tốt, chưa overfit
- Mono Loss giảm từ 0.23 → 0.07 → căn chỉnh text–audio cải thiện rõ rệt

### Stage 2 — 20 epoch (đang chạy)

| Epoch | Val Loss | Dur Loss | F0 Loss | Gen Loss | Disc Loss |
|---|---|---|---|---|---|
| 1 | 0.684 | 1.293 | 11.209 | 0 | 0 |
| 9 | 0.507 | 1.047 | 6.942 | 0 | 0 |
| 10 | **0.491** | **1.019** | **6.168** | 0 | 0 |

**Nhận xét:**
- Val Loss giảm từ 0.684 → 0.491 → đang tiến triển tốt
- F0 Loss giảm mạnh (11.2 → 6.2) → thanh điệu ngày càng chính xác hơn
- Gen/Disc Loss = 0 → GAN chưa bật, bình thường trước `joint_epoch`

**Hạn chế:** Với ~5–8 phút dữ liệu, mô hình nắm được đặc trưng giọng nhưng chưa đủ để tổng quát hóa. Cần **30–60 phút** trở lên để đạt chất lượng sản xuất.

---

## 6. Tạo voicepack sau khi huấn luyện

```bash
cd /path/to/Kokoro-Vietnamese

# Sau Stage 2 (khuyến nghị: style_encoder từ Stage 1, predictor_encoder từ Stage 2)
python scripts/extract_voicepack.py \
    --model StyleTTS2/logs/kokoro-vi-diem-my/epoch_2nd_00019.pth \
    --style-encoder-model StyleTTS2/logs/kokoro-vi-diem-my/first_stage.pth \
    --audio-dir ../dataset_vi_diem_my/audio \
    --output voices/diem-my.pt \
    --device cpu
```

---

## 7. Cách cải thiện chất lượng

| Vấn đề | Giải pháp |
|---|---|
| Giọng nghe robot/cứng | Chạy Stage 2 (GAN training) |
| Val Loss không giảm | Thêm dữ liệu, kiểm tra chất lượng transcript |
| Mel Loss cao > 0.6 | Kiểm tra căn chỉnh âm vị, thử tăng epoch |
| F0 Loss cao > 10 | Kiểm tra dữ liệu có đủ đa dạng thanh điệu không |
| Giọng không giống mẫu | Thêm dữ liệu đa dạng hơn (khác ngữ điệu, tốc độ) |
| Overfitting (val loss tăng) | Giảm epoch, thêm dữ liệu |
| Gen/Disc Loss mất cân bằng | Điều chỉnh learning rate trong config |
