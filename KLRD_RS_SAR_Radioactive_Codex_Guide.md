# CODEX IMPLEMENTATION GUIDE — KLRD-RS → SAR-V1 Radioactive Fingerprinting

> **Mục tiêu:** triển khai một thí nghiệm **radioactive fingerprinting từ văn bản** (teacher Qwen2.5-3B → student Llama-3.2-3B) bằng phương pháp đề xuất **SFT-Aligned Rotation (SAR)**, **kế thừa tối đa source KLRD-RS hiện có**. Không code lại KLRD, không train teacher, không sử dụng proxy student, không đổi verifier và không hiệu chỉnh ngưỡng phát hiện từ dữ liệu teacher.
>
> **Đây là đặc tả lập trình + kiểm định logic, không phải khẳng định SAR đã hiệu quả.** Người dùng sẽ tự chạy GPU. **Codex tuyệt đối không chạy train/inference/model download, không chạy full test tốn GPU, không tự gửi job hoặc gọi API trả phí.** Chỉ đọc source, viết code, kiểm thử CPU bằng toy fixtures và gửi câu lệnh thực tế.

## 0. Yêu cầu đọc source trước khi thay đổi

Repository: **https://github.com/tungserver99/KLRD_RS.git** (`main`, commit thực tế đang checkout phải được ghi trong báo cáo).

**Không dựng một codebase mới hoặc thay hệ thống fingerprint.** Phải đọc và ưu tiên tái sử dụng:

| Nhiệm vụ | Source phải đọc / tái sử dụng |
|---|---|
| Exact low-rank rotation, KL, full logits | `klrd_rs/readout.py` (`RotationReadout`) |
| Các mặt phẳng, Fisher whitening, strength calibration, spherical test | `klrd_rs/math.py` (`fit_fisher`, `choose_lambda`, `sphere_p`) |
| Frozen E1 P, Q, L, key bank, receipt checks | `klrd_rs/e2/frozen.py` (`load_frozen`) |
| Teacher FP32 + KV-cache sampling/record schema | `klrd_rs/e2/sampler.py` (`CachedSession`, `ExactRotationTeacherSampler`) |
| Text-only scoring và aggregate | `klrd_rs/e2/verifier.py` (`SphericalBlackBoxVerifier`) |
| Tokenize / prompt template | `klrd_rs/data.py` (`prompt_ids`, `encode_response`) |
| Reuse cohort & exclusions | `klrd_rs/e3/data.py`, `klrd_rs/e2/cohort.py`, `klrd_rs/e2/exclusions.py` |
| Tạo LoRA, freeze base, checkpoint & merge | `klrd_rs/e3/train.py`, `klrd_rs/e3/provenance.py` |
| Student free-generation & evaluation summaries | `klrd_rs/e3/generation.py`, `klrd_rs/e3/evaluate.py` |
| Runtime & paper protocol | `README_EXPERIMENT2.md`, `README_EXPERIMENT3.md`, `README_EXPERIMENT3_FULL.md` |
| Llama student profile (tham khảo định dạng/model ID) | `configs/model_profiles/llama32_3b.yaml` |

Cần kiểm tra commit mới nhất và thay đổi gần đây trước khi code. Có thể reuse hàm, subclass hoặc wrapper; **không sửa trực tiếp các module E1/E2/E3 đã freeze nếu có thể tránh được**. Nếu cần sửa lỗi chung, nêu lý do, kiểm tra regression, và không làm thay đổi behavior/hash hay protocol của các run lịch sử.

### Những điều đã có sẵn và PHẢI giữ

- Teacher: `Qwen/Qwen2.5-3B-Instruct`, revision cố định trong E1 (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), temperature `tau=0.8`, 32 rotation dimensions.
- E1 geometry: hai ma trận `P`, `Q` (hidden_size × 32), Fisher whitener `L` (32 × 32), 64 validation keys, **key0** được chọn trước. Đọc bằng `load_frozen`, không tự fit PCA/Fisher và không sinh key mới trong V1.
- KLRD original global lambda `0.09271215438842773` **chỉ** dùng cho nhánh KLRD gốc; SAR cần một lambda riêng được hiệu chỉnh lại theo cùng ngân sách KL.
- Ràng buộc utility ở calibration: **mean forward KL(q||p0) ≤ 0.005 nats; p99 ≤ 0.05 nats** (cùng orientation như code E1).
- Verifier gốc chạy trên **text trả về được tokenize lại bằng tokenizer của clean Qwen teacher**. Không sử dụng student logits hoặc logits processor khi verify; không đem tokenizer Llama vào verifier.
- `sphere_p` và các ngưỡng `alpha = 0.01`, `0.0001` giữ nguyên. Đây là **key-randomization null**, không bảo đảm FPR cho mọi fixed key. Phải có clean/wrong-key controls.
- Nghiên cứu khác với E3 hiện tại: E3 đang train bằng `KL(q_teacher || p_student)` full vocabulary. **SAR tuyệt đối không gọi loss này để train radioactive student**.

## 1. Bài toán & nguyên tắc khoa học

### 1.1 Pipeline cần xây

1. Freeze geometry + owner key KLRD gốc.
2. Chạy teacher ở inference, sinh dữ liệu có fingerprint bằng SAR; **teacher weights giữ nguyên**.
3. Train một **Llama-3.2-3B-Instruct mới** bằng supervised fine-tuning **text-only**, chỉ nhận `(prompt, teacher response)`; **không nhận** secret key, rotation, logits, KL teacher, hoặc gradient teacher.
4. Sinh response mới từ student với **model thường, không có carrier, không key, không logit hook**, trên prompt held-out chưa thấy khi train.
5. Verifier KLRD gốc chấm các response vừa sinh, aggregate nhiều output và tính **spherical p-value** theo lý thuyết; báo cáo utility riêng.

### 1.2 Điểm mới được **giả thuyết**, chưa khẳng định

KLRD gốc dùng rotation angle cố định tại mọi context: `theta = lambda * (L @ k)`. SAR đổi **cường độ** nhưng giữ **hướng key**: `theta_t = lambda_SAR * w_t * (L @ k)`.

Mục tiêu là phân bổ KL distortion tại những context mà một bước CE/SFT trong **logit-space lý tưởng hóa** có thể tăng tín hiệu fingerprint hiệu quả hơn. Đây là teacher-only surrogate, **không phải** chứng minh tối ưu cho Llama parameter dynamics. Cần kiểm chứng trực tiếp qua text-only SFT; đừng viết README như thể kết quả đã được xác nhận.

### 1.3 Cơ sở toán học / công thức dùng trong code

Tại mỗi context đang decode, lấy clean readout `p0 = softmax(z0)` với temperature `tau=0.8`. Đặt `d = L @ k`, trong đó `k` là owner key 32 chiều.

Định nghĩa **directional log-likelihood score** theo carrier gốc:

```text
s(v) = d/dβ log p_{βd}(v | context) evaluated at β = 0.
```

Sử dụng **exact analytic tangent** theo code `RotationReadout.local` (không finite-difference qua full model):

```text
z0, rp, rq, inv = readout.components(residual)
p0 = softmax(z0, dim=-1)
g_raw = inv * [ (rp * d) @ readout.wq.T - (rq * d) @ readout.wp.T ]
s = g_raw - (p0 * g_raw).sum(vocab, keepdim=True)
a = Σ_v p0(v)   * s(v)^2
b = Σ_v p0(v)^2 * s(v)^2
r = b / a
```

- `a`: directional Fisher information tại context; KL(qβ||p0) ≈ 0.5 β² a với β nhỏ.
- `b`: hệ số xuất hiện khi giả định student có thể cập nhật **độc lập effective logits theo từng context**, khởi tạo pS≈p0, bằng một bước SGD CE. Trong mô hình đơn giản này expected increase của fingerprint moment ≈ `eta * beta * b`.
- Vì vậy nghiệm phân bổ budget quadratic `max Σ β_t b_t`, `s.t. 0.5 Σ β_t² a_t ≤ B`, có `β_t ∝ b_t/a_t`.

**Không được diễn giải đây là gradient thực của LoRA/Llama.** Không sửa student training objective để ép nó khớp surrogate này.

**Thực hiện số học:** tính `s` trực tiếp vector `[batch,vocab]`, không materialize `phi[batch,vocab,32]` nếu không cần. Chỉ cần phân phối clean và 32 projection. Hỗ trợ từng row có d/strength riêng nếu batch > 1.

### 1.4 Hàm gate V1 (cố định trước thí nghiệm)

Đầu tiên trên tập calibration context + **32 calibration keys** (không dùng validation owner key0 để chọn hyperparameters):

```text
valid if finite(a,b) and a > a_floor and r >= 0
r_ref = median(r on valid calibration contexts pooled over calibration keys)
```

`a_floor` là numerical safeguard cố định trong V1: `max(1e-12, 1e-6 * median(a_calibration_positive))`; tính chỉ từ clean calibration, khóa cùng `r_ref`, **không tune theo student detectability**. Nếu context không hợp lệ: `w=1`, log warning/count, không NaN/Inf. Nếu calibration không đủ valid contexts, **fail closed**.

Tại inference:

```text
w_t = clamp(r_t / r_ref, min=0.5, max=2.0)
theta_t = lambda_SAR * w_t * d
q_t    = exact_rotation_readout_log_probs(residual_t, theta_t)
y_t    ~ Categorical(q_t)
```

- `w_t` phải được tính từ **clean** distribution tại context hiện tại, trước khi nhúng token ở step đó.
- Không đơn thuần dùng entropy để gating; chỉ có thể ghi entropy như diagnostic để phân tích.
- Giữ `top_p=1`, không top-k, temperature tính một lần, EOS/special token theo sampler hiện hành.
- **Không** sửa `P,Q,L, k`, không rerank output, không train thêm proxy.
- Clamp `[0.5, 2.0]` và calibration r_ref là cấu hình V1 khóa trước, **không chọn theo kết quả trên held-out student**.

## 2. Calibrate lambda_SAR: công bằng về utility

**Bắt buộc** có step `calibrate` riêng, trước sinh dữ liệu train. Không dùng lại lambda gốc cho SAR.

1. `load_frozen(root)` và kiểm tra E1 receipts/checksums/model/tokenizer/geometry.
2. Tái sử dụng đúng **clean calibration contexts** và partition `strength` của E1 (xem `klrd_rs/pipeline.py` + E1 manifest/caches); nếu artifact riêng trên server chưa tồn tại, báo đường dẫn thiếu. **Không regenerate, re-fit E1 hoặc sử dụng eval/train prompts để thay thế một cách âm thầm**.
3. Dùng `32 calibration keys` do E1 quy định và được xác minh seed/hash; **không dùng 64 validation keys** để chọn lambda. Tính `r_ref` trên calibration-only data và freeze.
4. Ở mỗi context và calibration key, tính `w` từ clean distribution, tạo q bằng `RotationReadout.log_probs` với contextual angle.
5. Search một `lambda_SAR > 0` toàn cục, dùng lại quy tắc search/calibration của `choose_lambda()` nếu có thể, sao cho mean KL ≤ .005 và p99 KL ≤ .05; giữ đúng chiều `KL(q||p0)`.
6. Lưu `calibration.json` gồm phiếu xác nhận data/model hashes, số valid/invalid contexts, `r_ref`, `a_floor`, `lambda_SAR`, mean/p99 KL, histogram/quantiles của `a,b,r,w`, v.v.
7. **Không thay đổi** E1 `teacher/global_lambda.json`. SAR calibration lưu vào thư mục `radioactive_sar_runs/<run-id>/calibration/` độc lập.

**Công bằng:** KLRD gốc dùng lambda E1, SAR + randomized-gate dùng lambda được calibrate **độc lập bằng cùng ngân sách KL**. Nếu mean KL thực tế cách xa nhau, báo số thật và xem xét nguyên nhân calibration; không “tăng lambda đến khi student detect tốt”. Bên cạnh calibration, đo visited-prefix KL trên chính output generated. Hai mức KL có thể khác nhau vì distribution shift.

**Null model:** Control không watermark dùng theta=0. Verify parity rằng `q(theta=0)` bằng clean readout; SAR `w=1`, `lambda=lambda_original` khớp exact KLRD token distribution.

## 3. Generation: kế thừa E2, không sửa vLLM ngay

Tạo package mới, gợi ý:

```text
klrd_rs/radioactive_sar/
  __init__.py
  config.py
  calibration.py
  gate.py
  sampler.py
  cohort.py
  sft.py
  evaluate.py
  report.py
main_radioactive_sar.py
run_radioactive_sar.sh      # launcher tham khảo, KHÔNG auto chạy mọi giai đoạn
```

Không yêu cầu đúng tên nếu source mới có pattern tốt hơn, nhưng cần **một CLI rõ ràng**.

**Reuse `CachedSession` + `ExactRotationTeacherSampler` từ E2** bằng subclass/wrapper hoặc copy tối thiểu với reference; không viết lại transformer forward, tokenizer, KV cache, seed, EOS, caching, journaling. Giai đoạn V1 ưu tiên **HF/PyTorch FP32 sequential sampler có KV cache** từ E2, vì `w_t` phụ thuộc từng sequence và từng decode step; vLLM E2 hiện dùng owner angle buffer cố định theo batch. **Đừng tự ý vá custom vLLM CUDA graph hoặc chuyển sang approximate logit bias.** Nếu phải dùng vLLM cho hiệu năng thì làm thành một bước riêng, chỉ sau khi parity với HF được kiểm chứng trên server.

Ở mỗi decode step (chỉ các sequence vẫn active):

1. Lấy `residual_t` của clean teacher `CachedSession`.
2. Tính `p0, s, a, b, r, w` đúng công thức ở trên.
3. Tạo `angles[batch,32] = lambda_SAR * w[:,None] * d[None,:]`; `RotationReadout.log_probs` hỗ trợ broadcast row-wise hay cần wrapper tương đương thì kiểm tra shape cụ thể.
4. Sample token từ `q`, advance KV; giữ đúng per-prompt RNG và stop-token semantics.
5. Với những step chọn trước bằng chính sampling policy của E2, log KL, `a,b,w`, entropy và gradient signal diagnostics; đừng ghi logits hoặc full key vectors vào báo cáo public.

Có 4 phương thức sinh trên **cùng prompts / cùng seed policy**:

- `clean`: no rotation.
- `klrd`: original E2 exact rotation (`theta=lambda_original*d`), **không đụng calibration SAR**.
- `sar`: contextual `w` và `lambda_SAR`.
- `random_gate` (control): rút `w` từ **distribution calibration-only đã freeze** bằng RNG deterministic độc lập với context hiện tại và secret key, nhưng cùng min/max, rồi calibrate lambda riêng. Đây là *randomized control*, không tuyên bố thực sự là phép permutation chính xác các w trên trajectory. Mục tiêu: xem SAR có tốt hơn một cách phân bổ distortion tùy ý hay không.

Nếu random_gate gây trì hoãn quá nhiều, code phải triển khai **tối thiểu `clean`, `klrd`, `sar`** trước, rồi mới bổ sung control; nhưng nên để đầy đủ cả 4 trong thí nghiệm chính.

Response data schema (JSONL, private): `arm, prompt_id, prompt, response, seed, raw_token_ids, visible_token_count, eos_terminated, truncated, roundtrip_equal, KL_samples, w_samples, model_identity, frozen_E1_receipt, sar_calibration_receipt`. Chỉ export `(prompt, response)` cho student training, **không kèm watermark key hoặc training-time logit features**.

Cần checksum, crash-safe resume và không trộn output khi thay code/config. Không bỏ response ngắn/hỏng khỏi từng arm một cách không đồng nhất; ghi statistic và xử lý theo quy tắc đã predeclare.

## 4. Cohorts, splits, leakage protection

**Tuyệt đối không train student trên eval prompts hoặc calibration contexts.** Tất cả arms phải dùng cùng ID/prompt và order.

Ưu tiên reuse prompt pools / frozen selection của **E3** (`klrd_rs/e3/data.py`, ví dụ `experiment3_rs/run_001/private/full_selection.json` nếu thực sự tồn tại trên server) và **held-out E2 group0** (`experiment2_rs/run_012/private/prompts.jsonl` + frozen group manifest). Đừng đoán tên file tồn tại; kiểm tra manifest/receipt thực tế. Nếu source không có artifact, hỗ trợ tùy chọn `--train-prompts <jsonl>` và `--eval-prompts <jsonl>` với overlap audit giống E3. Đừng tải dataset vào máy của Codex.

V1 định trước:

| Cohort | Số lượng | Dùng cho |
|---|---:|---|
| E1 calibration | Giữ nguyên E1 | `r_ref`, lambda, **không** dùng để chọn key/student checkpoint |
| Train | 2,000 prompts | Sinh dữ liệu theo arms và SFT student |
| Train-validation | 200 prompts riêng nếu cần | Chỉ đánh giá CE/utility và checkpoint, **không** tune theo fingerprint p-value |
| Evaluation | 1,000 prompts held-out | Student free generation và verification |

Nếu `train=2,000` và `validation=200`, cần lấy **2,200 distinct prompts** rồi sinh **2,200 responses cho mỗi arm** (2,000 train + 200 train-validation), chứ không lấy validation từ eval. Chế độ `generate` cần xuất rõ hai split này; không cho student validation dùng output hoặc prompt thuộc eval. Exclude theo ID, exact text hash, normalized hash như E3; lưu audit không overlap. Sampling prompt/response/generation seeds deterministic, không chọn các prompt hay key dựa trên detection result.

Student eval: Q=20/50/100/1000 từ 1.000 responses. Nhóm Q nhỏ phải theo kế hoạch chia độc lập rõ ràng; Q lớn có rất ít nhóm độc lập. Không bootstrap các nhóm nested như thể là độc lập.

## 5. Student training: text-only SFT, Llama khác teacher

**Student chính:** `meta-llama/Llama-3.2-3B-Instruct`. Dùng profile `configs/model_profiles/llama32_3b.yaml` để lấy chính xác model ID; `revision: null` hiện chưa pin → khi chạy server, resolve commit và lưu khóa bất biến ở run manifest, không tự bịa SHA.

**Không dùng** `TeacherStudent.distill_backward()` hoặc `forward_kl()` từ E3. Có thể reuse cơ chế tạo `LoraConfig`, `assert_only_lora` (adapt cho Llama), atomic journal/checkpoint/merge, `tokenizer.apply_chat_template`, `generate` từ E3.

- Loss duy nhất: standard next-token **cross entropy** trên assistant response tokens (prompt/system tokens mang label `-100`); không làm key-weighted loss và không dùng full teacher distribution.
- SFT student Qwen output vẫn phải dùng **Llama tokenizer và native Llama chat template**; không dùng Qwen token IDs để train Llama.
- Sửa tokenizer target mask cẩn thận cho chat template; response-only mask, EOS và max sequence length; document policy trước khi train. Không silently truncate long prompts/responses làm thay đổi arms.
- LoRA khởi đầu: r16, alpha32, dropout0, target projection modules theo model thực tế (reuse các tên `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` nếu phù hợp), 1 epoch, gradient accumulation ~16, LR1e-5; code cho phép cấu hình nhưng **freeze V1 values** trước chạy; chọn checkpoint theo CE validation, không theo fingerprint.
- Mỗi arm bắt đầu từ **cùng base student sạch và LoRA init seed**, không tiếp tục train từ checkpoint arm khác, không merge adapter chung.
- Training tuần tự một student mỗi lần; không giữ teacher và student cùng trên GPU; FP32 master/BF16 autocast hoặc cấu hình hợp lệ của E3, ghi precision vào manifest.
- `arm=clean` tạo **negative-control student** độc lập và được train bằng cùng lịch; dùng luôn untrained base Llama negative control phụ nếu có.
- Sau SFT, student generate **bằng model không có key, không có rotation**, decode `temperature=0.8`, `top_p=1`, `max_new_tokens=512`, seed/prompt IDs cố định giữa arms; prompt eval không trùng train.

Chú ý: khác tokenizer/kiến trúc giữa teacher Qwen và student Llama là **yêu cầu** của protocol. Không được đổi về cùng backbone chỉ để test dễ hơn.

## 6. Verifier phải 'sạch': GIỮ NGUYÊN KLRD

**Không sửa công thức `SphericalBlackBoxVerifier`, `sphere_p`, `L`, `P`, `Q`, key bank. Không fit threshold từ teacher responses. Không train classifier/verifier và không nhìn eval clean student để quyết định threshold.**

Cho student tự sinh các response `(prompt,response)`; verifier dùng **Qwen clean reference** để replay, chấm mỗi response:

```text
v_i = L @ Σ_t phi_Qwen_clean(context_{i,t}, observed_token_{i,t})
V_G = Σ_{i in group G} v_i
T_G = (k @ V_G) / ||V_G||  (nếu V_G=0 => p=1)
p_G = spherical_cap_probability_m32(T_G)
```

Spherical cap formula của KLRD `sphere_p`, dùng đúng code gốc; `p_G <= 0.01` hoặc `p_G <= 0.0001` là các mức ý nghĩa **định trước**, không phải threshold học trên dữ liệu teacher. Lưu `p`, `-log10(p)` (xử lý numerical underflow minh bạch), cosine, vector norm, số response/tokens và detected flag. `Qwen tokenizer` tokenize lại text từ student; native student token IDs không được dùng làm primary verifier input.

**Giới hạn của bảo đảm:** p-value này được hiệu chuẩn dưới phép ngẫu nhiên hóa key độc lập với **clean** model/text. Với owner key cố định, FPR thực nghiệm có thể khác; do đó phải thống kê thêm:

- Clean-SFT student: correct-key p-values / detection (negative control).
- Untrained Llama (nếu có).
- 20 wrong keys được chọn từ original frozen bank, giữ nguyên logic E2.
- Không chọn lại key sau khi xem student outputs.

Không dùng teacher fingerprint data để fit null distribution, không dùng threshold teacher → student. Việc hiệu chỉnh `lambda_SAR` **dựa trên KL utility của teacher** là hoàn toàn khác với hiệu chỉnh verifier threshold và vẫn được phép.

## 7. Báo cáo: TÁCH BIỆT utility và radioactivity

Không trộn AUC/accuracy/p-value thành một chỉ số.

### 7.1 Teacher utility (từng arm)

- Calibration `mean KL(q||p0)` / `p99 KL`, visited-prefix KL trên data generated.
- Response length, EOS/truncation, repetition/degeneration, number of valid response positions.
- Clean teacher negative log-likelihood của response (secondary, không phải benchmark utility tuyệt đối).
- Nếu có sẵn benchmark ARC-C / GSM8K protocol thống nhất: chạy trên server sau, so sánh clean vs KLRD vs SAR; **không báo utility bằng KL thay accuracy**.

### 7.2 Student utility (từng arm)

- CE validation, response quality/length/repetition; cùng một benchmark task (nếu chạy). Không dùng student utility để fit verifier.

### 7.3 Fingerprint/radioactivity (PRIMARY)

- Teacher fingerprint score/p-value chỉ là sanity check.
- **Student** free-generation trên unseen prompts: mỗi group và mỗi Q ghi `p`, `-log10(p)`, cosine, tokens, correct/wrong key.
- Bảng detection fraction của các **disjoint groups** ở fixed alpha `.01`, `.0001`. Với chỉ 1 key + 1 checkpoint/arm, **không gọi đây là population TPR**.
- Clean/wrong-key false detections theo cùng Q/alpha; không đánh tráo ý nghĩa `alpha` thành FPR thực nghiệm chính xác cho mọi fixed key.
- Không cherry-pick best prompt, best key, best seed, best checkpoint theo p-value.

Bảng summary V1 gợi ý:

| Arm | Teacher mean/p99 KL | Teacher utility | Student utility | Student p(Q=100) median | Detection disjoint @alpha=.01 | Clean/wrong detection |
|---|---|---|---|---|---|---|
| clean | 0/0 | ... | ... | ... | ... | ... |
| klrd | ... | ... | ... | ... | ... | ... |
| sar | ... | ... | ... | ... | ... | ... |
| random_gate | ... | ... | ... | ... | ... | ... |

Tiêu chí đọc kết quả: SAR tốt hơn KLRD nếu (i) teacher utility tương đương, (ii) p-value student nhìn chung thấp hơn / detect nhiều disjoint groups hơn **ở cùng Q và alpha**, (iii) clean/wrong controls vẫn sạch. SAR tốt hơn random_gate là bằng chứng bổ sung rằng context-aware allocation có tác dụng. Nếu không đạt, report thất bại trung thực, không chỉnh lambda/clip dựa trên eval.

## 8. CLI yêu cầu (khuyến nghị giao diện thống nhất)

Tạo `main_radioactive_sar.py` hỗ trợ các mode độc lập, **mặc định không tự chạy các stage khác**:

```bash
# Không cần GPU, kiểm tra source/receipts/paths/config (không load 3B weights)
python main_radioactive_sar.py --mode inspect --output radioactive_sar_runs/pilot_001

# Các lệnh chỉ thực thi khi NGƯỜI DÙNG chạy trên máy GPU:
python main_radioactive_sar.py --mode calibrate --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode generate --arm clean       --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode generate --arm klrd        --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode generate --arm sar         --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode generate --arm random_gate --output radioactive_sar_runs/pilot_001

python main_radioactive_sar.py --mode sft --arm clean       --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode sft --arm klrd        --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode sft --arm sar         --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode sft --arm random_gate --output radioactive_sar_runs/pilot_001

python main_radioactive_sar.py --mode evaluate --arm clean       --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode evaluate --arm klrd        --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode evaluate --arm sar         --output radioactive_sar_runs/pilot_001
python main_radioactive_sar.py --mode evaluate --arm random_gate --output radioactive_sar_runs/pilot_001

# CPU-only có thể tổng hợp nếu đã có score caches trên server
python main_radioactive_sar.py --mode report --output radioactive_sar_runs/pilot_001
```

Codex có thể tinh chỉnh tên flags để tương thích codebase, nhưng phải cung cấp **lệnh chạy thực tế chính xác cuối cùng**. Không tạo shell tự chạy hết không hỏi. Có flag `--arm` để không đụng các arms khác. Trong `--mode inspect`, nếu thiếu private E1/E2/E3 artifacts ở local, in danh sách các artifact cần sync, **không crash vô nghĩa hoặc tạo fake files**.

**Thư mục kết quả:** `radioactive_sar_runs/pilot_001/` chứa `calibration/`, `cohorts/`, `generation/<arm>/`, `sft/<arm>/`, `student_eval/<arm>/`, `scores/<arm>/`, `report/`, `provenance/` và `private/` khi cần. Never write into `experiment1_rs*`, `experiment2_rs*`, `experiment3_rs*`, `inputs/`, `e2_inputs_v2/` or old model directories.

## 9. Kiểm thử: Codex chỉ chạy logic/unit tests nhẹ trên CPU

Yêu cầu test tự động trên toy tensors/model mocks, không load teacher Qwen/Llama thật:

1. `s` analytic trùng directional finite-difference của `RotationReadout.log_probs` khi beta nhỏ, đúng temperature và vector orientation.
2. `Σ p0*s ≈ 0`, `a≥0`, `b≥0`, finite; `w` hữu hạn, đúng clamp và key/context dependence.
3. Khi `a≈0`, fallback `w=1`, không chia 0; những context valid có `r_ref>0` và median đúng.
4. `w=1, lambda=lambda_original` tạo đúng logits/probs như KLRD original trên synthetic residuals; `lambda=0` trùng clean.
5. Broadcast angle `[batch,32]` đúng từng row; sample RNG độc lập theo prompt, EOS/padding không gây cross-row state leak.
6. `KL(q||p0)` orientation và numerical positivity; strength calibration chỉ fit trên calibration-key/context; fail closed khi thiếu/không đạt budget.
7. Unit test `sphere_p`: zero V => p=1; shape valid; key vector normalization và behavior nguyên như bản cũ; **không sửa spherical test**.
8. Student SFT mock label masking: only response tokens contribute to CE, prompt/system masked, khác tokenizer teacher, no KL logits.
9. Evaluation luôn lấy **student-generated text** và clean teacher verifier; no student argmax/teacher forcing as primary, no numeric threshold fit.
10. Check splits: không overlap IDs/exact hash/normalized hash; arms dùng cùng prompts.
11. Missing artifacts => error rõ, không clone/download model hay tự làm lại E1.
12. Deterministic resume/checksum, outputs isolated from historic frozen runs; changed config => không resume lẫn.

**Không chạy:** real model inference, sample 2,000 responses, SFT 3B, GPU benchmark, expensive test suites, pip install/upgrade, full E1/E2/E3, API paraphrase hay conda setup. Không tạo số liệu TPR/utility giả. Nếu CPU toy tests không thể thực thi trong môi trường Codex, chỉ rõ chưa chạy và lệnh cụ thể người dùng cần chạy.

## 10. Đầu ra Codex bắt buộc gửi lại

Codex cần hoàn thành cả **implementation** và tài liệu ngắn, không chỉ proposal:

1. Liệt kê file **tái sử dụng** và file **mới/sửa**, ghi lý do; không sửa hoặc ghi đè các file/run freeze.
2. Mô tả ngắn `a,b,r,w`, KL calibration, các khác biệt với KLRD gốc, vì sao giả thuyết có thể sai trên Llama.
3. Thống kê unit tests CPU đã thực sự chạy, lệnh và PASS/FAIL, phần nào chưa được test trên GPU.
4. Lệnh CLI theo thứ tự **inspect → calibrate → generate → sft → evaluate → report** để người dùng copy chạy trên server, gồm optional `--train-prompts/--eval-prompts` nếu không thể đọc frozen cohorts.
5. Xác nhận 5 điều: **(i)** teacher không training; **(ii)** student dùng text-only CE; **(iii)** student khác họ Qwen→Llama; **(iv)** verifier + p-value không đổi và không fit threshold; **(v)** không xem p-value của một student là population TPR.
6. Nêu blockers thật sự (thiếu server private artifacts, model revision, runtime GPU parity) mà không tự tạo artifacts thay thế.

## 11. References khoa học cần nắm (không bắt buộc triển khai baseline ngay)

- ADFP: Xu et al., *Antidistillation Fingerprinting*, ICML 2026 — https://proceedings.mlr.press/v306/xu26y.html . Tham khảo learning-aware motivation; **SAR không có proxy**.
- *Watermarking Makes Language Models Radioactive*, NeurIPS 2024 — bằng chứng watermark có thể lan qua SFT.
- *TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection* — https://arxiv.org/abs/2605.12456 . Có bằng chứng distillation nhưng phương pháp đánh giá radioactivity của họ không mặc nhiên thay cho black-box free generation.
- *Subliminal Watermarks* — https://subliminal-watermarks.github.io/ . Token entropy cao có thể quan trọng với truyền dấu vết trong các cấu hình được báo cáo; **đừng lập luận ngược rằng entropy cao chắc chắn khó học**.
- *Watermark Basins* — https://arxiv.org/abs/2610.37266 . Bối cảnh cơ chế dấu vết sau distillation.

## 12. Thứ tự ưu tiên nếu thời gian code gấp

**P0 (phải xong):** source inspection; SAR gate analytic `a,b,w`; SAR calibration (clean E1, same KL budget); generation `clean/klrd/sar` kế thừa E2; text-only Llama SFT; KLRD verifier unchanged trên free-generated responses; per-Q p-value report; CPU toy tests; CLI run commands.

**P1:** random-gate control, extra utility diagnostics, robust interrupted-run resume, report đẹp.

**Không làm V1:** ADFP/Gumbel-Max/SynthID/TextSeal full baselines, thêm proxy student, train teacher, học lại geometry/Fisher, thay spherical verifier, threshold calibration từ teacher, teacher-forced argmax trên student, tuning nhiều hyperparameter, tự chạy GPU.

**Tiêu chuẩn hoàn tất:** sau khi Codex gửi code, người dùng có thể tự chạy từng lệnh tuần tự trên GPU mà không phải sửa tay nhiều nơi; biết rõ output nằm đâu và mọi bước dùng đúng artifacts đã freeze. Không tự công bố “SAR tốt hơn KLRD” nếu chưa có kết quả thực nghiệm.
