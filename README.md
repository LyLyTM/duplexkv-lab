# duplexkv-lab

Mô phỏng đồ chơi của **DuplexKV** — học cách evict KV cache trong mô hình
thoại full-duplex (arXiv:2612.29415, *Understanding and Learning KV Cache
Eviction in Full-Duplex Speech Models*, nộp 17/12/2026).

Ý tưởng của bài báo: thoại full-duplex append KV mỗi frame audio ở cả hai
phía, kể cả im lặng, nên bộ nhớ tăng theo thời gian phiên. Chi phí mất một
token phụ thuộc nội dung và token thuộc phía user hay agent, chứ không chỉ
recency hay attention tích lũy. DuplexKV dùng một L0-Gate nhẹ huấn luyện
chung với backbone dưới ngân sách cache cố định, kết hợp attention+recency
khi inference, và giai đoạn JET tinh chỉnh gate theo phán quyết của LLM
judge trên câu trả lời mô hình thật sự sinh ra dưới eviction — vì
next-token loss theo dõi kém lỗi mất nội dung kiểu cướp lượt. Tác giả công
bố (chưa tự tái lập ở đây): điểm judge cao nhất trong nhóm policy eviction
trên MiniCPM-o 4.5 và Raon-SpeechChat ngay ở ngân sách nhỏ, lợi thế tăng
theo độ dài hội thoại.

## Mô hình ở đây

Phiên T=1600 frame; mỗi frame append 2 token (user + agent) kể cả im lặng.
Token có loại (im lặng/filler/nội dung, mặc định im lặng 55% mỗi kênh),
*giá trị* ẩn (câu trả lời tương lai cần tới mức nào; 6% token nội dung là
"quyết định" — giá trị ×25 nhưng *yên lặng* hơn, salience bị nén theo hệ số
quiet=0,85), *salience* (attention hút được khi còn sống: filler ồn nhất),
*novelty* quan sát được tương quan ρ=0,6 với log giá trị, và *predictability*
(giúp dự đoán token kế tiếp: nhịp im lặng và lời agent tự sinh). 80% giá trị
nằm phía user. 80 câu hỏi rải trong phiên, mỗi câu cần 3 token nội dung quá
khứ, chọn theo xác suất ∝ giá trị × kernel độ trễ; điểm đáp án là tỉ lệ
token cần còn trong cache. Proxy next-token loss thưởng việc giữ token gần
và dễ đoán. Ngân sách mặc định B=128 token, evict sau mỗi frame; trung bình
6 seed. Số dưới đây là số mô phỏng đồ chơi, không phải số của bài báo.

Policy: sliding window, random, attention tích lũy thuần, H2O (attention
tích lũy + cửa sổ recent), bỏ-im-lặng-trước, gate tuyến tính học trên đặc
trưng quan sát được (kênh, speechiness nhiễu, novelty, log attention,
recency, loudness) huấn luyện bằng reward đáp án kiểu JET hoặc bằng proxy
loss, gate đặt tay, oracle biết loại token, oracle biết giá trị, chia ngân
sách theo kênh, evict theo cặp frame, Belady (evict token có lần dùng kế
tiếp xa nhất), và **oracle chính xác** bằng min-cost flow (weighted k-track
interval scheduling: token giữ từ lúc sinh tới lúc dùng chiếm một slot).

## Phát hiện

**Belady không phải oracle ở đây — và thua rất xa.** Ngân sách 32/64/128:
oracle chính xác đạt 0,856/0,999/1,000 còn Belady chỉ 0,583/0,625/0,638,
thua cả gate đặt tay (0,614/0,708/0,828). Lý do cấu trúc: token bị *ép nhập*
cache lúc sinh và evict rồi không nạp lại được, nên giữ token sắp dùng nhất
chặn mất chỗ của token sinh sau mà lịch tối ưu sẽ chọn; ở T=400, B=32 exact
đã 1,000 trong khi Belady 0,674. Ai dùng Belady làm cận trên cho eviction
kiểu streaming-append sẽ đánh giá thấp khoảng trống thật. (Oracle chính xác
được kiểm chứng bằng brute-force trên trace nhỏ trong test.)

**Attention tích lũy thuần đóng băng cache vĩnh viễn.** Token mới sinh có
attention tích lũy đúng bằng 0 tại thời điểm evict, nên policy chỉ-xếp-theo-
attention-tích-lũy không bao giờ nhận token mới: cache cuối phiên là đúng
128 token đầu tiên, điểm đáp án 0,119 bất biến theo hằng số thời gian
attention τ (15→480 không đổi một chữ số). Cửa sổ recent của H2O chính là
đường dốc nhập học cho token mới — nhưng ở mô hình này nó vẫn không cứu
được: recent_frac 0/0,1/0,25/0,5 cho 0,119/0,110/0,074/0,062, vì phần
"heavy hitter" giữ filler ồn còn token quyết định thì yên lặng. Khi token
quyết định ồn như thường (quiet=0) H2O đạt 0,168; quiet=0,85 sụp còn 0,074
— ngang sliding window (0,072). **Độ yên lặng của token quyết định là biến
sống còn của họ policy attention**, và abstract không nêu nó.

**Loss và đáp án ngược nhau thật.** Gate huấn luyện trên proxy loss đạt
loss_retained cao nhất (0,698) nhưng điểm đáp án 0,048 — tệ hơn cả sliding
window (0,072/0,663). Gate huấn luyện trên reward đáp án (JET thu nhỏ) đạt
0,843 với loss_retained chỉ 0,076. Trên 24 gate ngẫu nhiên, Spearman giữa
loss_retained và điểm đáp án là **−0,343**: chọn policy theo loss ở đây
không chỉ nhiễu mà còn ngược dấu. Trọng số gate học được cũng kể câu chuyện:
user +1,32, novelty +1,12, speechiness +1,03, recency chỉ +0,25, attention
tích lũy ≈ 0 (−0,03), loudness −0,25 — gate tự học cách *phớt lờ* attention
và phạt token ồn.

**Im lặng là thuế cố định, không phải nhiễu.** Tỉ lệ im lặng 0,2→0,9:
sliding đứng yên ~0,07 (cửa sổ frame cố định), nhưng bỏ-im-lặng-trước nhảy
0,094→0,678 và gate 0,697→0,985. Ngược lại phiên dài ra T=400→3200 ở B cố
định: sliding 0,347→0,043, H2O 0,369→0,037, gate chỉ 0,956→0,735 — đúng
hướng "lợi thế gate tăng theo độ dài hội thoại" của bài báo, và cơ chế là
gate nén được lịch sử thành tập token quyết định còn policy cửa sổ thì
không. Chia ngân sách theo kênh cũng có giá: user giữ 90% ngân sách nâng
sliding 0,072→0,113 khi 80% giá trị phía user, nhưng hại khi giá trị cân
bằng (0,069→0,062) — tỉ lệ chia phải khớp bất đối xứng giá trị thật.

**Trần của gate nằm ở khả năng quan sát, không phải thuật toán.** Novelty
ρ=0/0,3/0,6/0,9: gate đặt tay 0,427/0,712/0,828/0,867, trong khi oracle giá
trị 0,903 và oracle chỉ-biết-loại-token (giữ nội dung gần nhất) chỉ 0,461.
Nhiễu quan sát loại token σ=0→3: gate 0,860→0,482. Dịch phân phối: giá trị
lật sang phía agent (share 0,8→0,2) gate học sẵn còn 0,785 so 0,843 — novelty
và speechiness gánh qua được, trọng số kênh sai chỉ tốn một phần. Evict theo
cặp frame (cả hai kênh cùng frame) tốn 0,828→0,718; evict thưa mỗi 64 frame
điểm nhích 0,841 nhưng peak cache phình 130→256 — hoá đơn chuyển sang bộ
nhớ đỉnh. Câu hỏi cần k=1/3/6 token: gate 0,846/0,828/0,805 theo tỉ lệ
nhưng all-or-nothing sụp 0,846/0,575/0,306 — cách chấm quyết định ngân sách
đủ hay không nhiều như policy.

## Giới hạn

Trace tổng hợp: loại token/giá trị/salience do mô hình đồ chơi quy định,
proxy loss là cơ chế dựng sẵn để minh hoạ khẳng định của bài báo (loss
thưởng token gần/dễ đoán) chứ không đo từ mô hình thật; gate tuyến tính học
bằng hill-climbing trên reward đáp án, không phải L0-Gate huấn luyện chung
backbone hay JET với LLM judge. Câu hỏi cần đúng token đã trồng; hội thoại
thật có dư thừa và suy luận bù. Số liệu chỉ so sánh tương đối giữa policy
trong cùng mô hình.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 21 test
PYTHONPATH=. python3 benchmarks/bench_duplexkv.py    # 15 bảng, ~99 giây
```

## English summary

Toy simulation of DuplexKV (arXiv:2612.29415): full-duplex speech appends
KV tokens for both channels every frame, silence included, under a fixed
cache budget. Questions need specific past content tokens; decisive tokens
are valuable but quiet. Findings: Belady is far from optimal here (0.638 vs
exact min-cost-flow oracle 1.000 at budget 128) because admission is
compulsory and evicted tokens cannot be reloaded; pure cumulative-attention
eviction freezes the cache on the first budget tokens forever (newborns
have zero accumulated attention); H2O collapses to sliding-window level
when decisive tokens are quiet; a gate trained on a next-token-loss proxy
answers worse than sliding window while an answer-reward (JET-style) gate
reaches 0.843, with Spearman(loss, answer) = -0.343 over random gates; the
gate's ceiling is observability (novelty correlation, kind noise), not the
eviction algorithm.

## Việc tiếp theo (v0.2)

- Gate học trực tuyến trong phiên (reward đến chậm khi câu hỏi xuất hiện)
  thay vì huấn luyện offline trên trace riêng.
- Token có thể *nén* thay vì evict hẳn (giữ bản tóm tắt rẻ) và ngân sách
  theo byte gồm cả hai kênh với độ phân giải khác nhau.
- Ngắt lời thật: câu hỏi về token ngay trước overlap, agent nói đè user.
- Attention thật hơn: query hiện tại chú ý theo chủ đề, salience phụ thuộc
  ngữ cảnh thay vì hằng số theo token.
