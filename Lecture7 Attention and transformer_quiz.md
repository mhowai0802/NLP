# Lecture 7 Attention and Transformer — 單選題測驗

> COMP7045 Natural Language Processing & Large Language Model — HKBU
> 共 20 題，每題 1 分

---

### Q1. 傳統 NMT 嘅樽頸

傳統 Neural Machine Translation 系統嘅主要問題係：

- A) Decoder 嘅計算速度太慢
- B) Encoder 將整個輸入句子壓縮成一個固定長度嘅向量，容易丟失信息
- C) 需要太多嘅訓練數據
- D) 無法處理超過 10 個詞語嘅句子

<details>
<summary>答案</summary>

**B**

傳統 NMT 用 encoder 嘅最後一個 hidden state 嚟代表成個輸入句子，一個固定長度嘅向量無法承載長句子嘅所有信息，導致信息流失。呢個正正係 Attention Mechanism 要解決嘅問題。A 同 C 唔係主要問題；D 唔準確——理論上可以處理任意長度，但越長效果越差。
</details>

---

### Q2. Attention Mechanism 嘅核心思想

Attention Mechanism（Bahdanau et al., 2016）嘅核心思想係：

- A) 用 CNN 取代 RNN 嚟做 encoding
- B) 每次生成一個詞語時，搜索輸入序列中最相關嘅位置
- C) 將輸入句子分成多個 segment 分別翻譯
- D) 用更大嘅 hidden state 嚟儲存更多信息

<details>
<summary>答案</summary>

**B**

Attention 嘅核心係令 decoder 喺每一步都可以「望返」encoder 所有位置嘅 hidden states，搵出同當前生成最相關嘅位置，然後重點關注嗰啲位置嘅信息。唔係簡單噉增大 hidden state（D），亦唔係用 CNN（A）或者分段翻譯（C）。
</details>

---

### Q3. Hierarchical Attention

喺 Hierarchical Attention 架構入面，Word Attention 嘅作用係：

- A) 將所有詞語嘅 embedding 取平均值
- B) 識別句子入面邊啲詞語對句子表示嘅貢獻最大
- C) 對每個詞語做 POS tagging
- D) 將低頻詞語替換成高頻詞語

<details>
<summary>答案</summary>

**B**

Word Attention 嘅核心思想係「Not all words contribute equally to sentence representation」——唔同嘅詞語對句子嘅表示有唔同嘅貢獻。Word Attention 會學習為每個詞語分配唔同嘅權重，令重要嘅詞語對句子表示有更大嘅影響。A 取平均值忽略咗詞語嘅重要性差異；C 同 D 同 attention 無關。
</details>

---

### Q4. Natural Language Inference

以下邊對 premise-hypothesis 嘅關係係 "Contradicts"？

- A) Premise: "貓坐喺地毯上" / Hypothesis: "有一隻動物喺地毯上"
- B) Premise: "所有學生都通過咗考試" / Hypothesis: "有啲學生唔合格"
- C) Premise: "今日落雨" / Hypothesis: "路面可能會濕"
- D) Premise: "佢喺圖書館讀書" / Hypothesis: "佢鍾意食雪糕"

<details>
<summary>答案</summary>

**B**

「所有學生都通過咗」同「有啲學生唔合格」係直接矛盾 (Contradicts)。A 係 Entails（貓係動物）；C 係 Entails（落雨通常會令路面濕）；D 係 Neutral（兩句話之間冇邏輯關係）。
</details>

---

### Q5. Transformer 嘅核心特點

Transformer 架構嘅核心特點係：

- A) 完全基於 RNN，但加入咗 attention
- B) 完全基於 CNN，但加入咗 attention
- C) 完全基於 attention 機制，拋棄 RNN 同 CNN
- D) 同時使用 RNN、CNN 同 attention

<details>
<summary>答案</summary>

**C**

Transformer（Vaswani et al., 2017）嘅論文標題就係 "Attention Is All You Need"，佢完全拋棄咗 RNN 同 CNN 嘅結構，只用 attention 機制（加上 feed-forward networks、residual connections 同 layer normalization）嚟處理序列。
</details>

---

### Q6. Positional Encoding 嘅必要性

Transformer 需要 Positional Encoding 嘅原因係：

- A) 為咗減少模型嘅參數量
- B) 為咗加速訓練過程
- C) 因為 attention 機制本身係 permutation-invariant，唔知道詞語嘅位置
- D) 因為 word embedding 嘅維度唔夠大

<details>
<summary>答案</summary>

**C**

Self-attention 計算嘅係所有位置之間嘅加權和，本身唔包含位置信息。如果冇 positional encoding，"dog bites man" 同 "man bites dog" 對模型嚟講完全一樣。Positional encoding 將位置信息直接加到 word embedding 入面，令模型可以區分唔同位置嘅詞語。
</details>

---

### Q7. Positional Encoding 嘅公式

Transformer 嘅 positional encoding 用咩函數？

- A) 線性函數 (linear functions)
- B) 正弦同餘弦函數 (sine and cosine)
- C) 指數函數 (exponential functions)
- D) 隨機生成嘅可學習向量

<details>
<summary>答案</summary>

**B**

Transformer 用正弦同餘弦函數嚟生成 positional encoding：偶數維度用 $\sin(pos / 10000^{2i/d_{model}})$，奇數維度用 $\cos(pos / 10000^{2i/d_{model}})$。呢種方式係確定性嘅（唔使學習），而且理論上可以推廣到比訓練時更長嘅序列。D 描述嘅係另一種方法（learned positional embeddings），唔係原始 Transformer 用嘅。
</details>

---

### Q8. Self-Attention 嘅 QKV

喺 Self-Attention 入面，以下關於 Query、Key、Value 嘅描述，邊個係**正確**嘅？

- A) Query 用嚟儲存實際內容，Value 用嚟搜索信息
- B) Query 搜索信息，Key 用嚟區分唔同對象，Value 包含實際細節
- C) Q、K、V 全部共享同一個線性變換矩陣
- D) Key 同 Value 必須相同

<details>
<summary>答案</summary>

**B**

Query 嘅角色係「搜索信息」，Key 嘅角色係「區分唔同對象同衡量相關性」，Value 嘅角色係「提供實際嘅內容細節」。Q、K、V 分別由三個唔同嘅線性變換矩陣 $W^Q, W^K, W^V$ 生成（C 錯），K 同 V 通常唔同（D 錯），A 搞反咗 Query 同 Value 嘅角色。
</details>

---

### Q9. Scaled Dot-Product Attention

Self-attention 公式中除以 $\sqrt{d_{model}}$ 嘅原因係：

- A) 令 attention weights 加起嚟等於 1
- B) 防止 dot product 嘅值太大，避免 softmax 嘅梯度太細
- C) 減少計算量
- D) 令 Q 同 K 嘅維度相同

<details>
<summary>答案</summary>

**B**

當 $d_{model}$ 好大嗰陣，dot product $q \cdot k$ 嘅值會好大（方差同 $d$ 成正比），令 softmax 嘅輸入值好極端，導致 softmax 輸出接近 one-hot（梯度好細）。除以 $\sqrt{d_{model}}$ 可以將 dot product 嘅方差歸一化，令 softmax 嘅梯度保持合理。A 係 softmax 本身嘅性質；C 計算量冇減少；D 同 scaling 無關。
</details>

---

### Q10. Multi-Head Attention 嘅動機

Multi-Head Attention 相比 Single-Head Attention 嘅主要優勢係：

- A) 計算速度更快
- B) 參數量更少
- C) 可以同時學習唔同嘅語義同語法關係
- D) 唔需要 positional encoding

<details>
<summary>答案</summary>

**C**

Multi-Head Attention 嘅核心動機係用多個 heads 去捕捉唔同嘅 attention patterns。例如一個 head 可能學到語法依賴（"it" → "was"），另一個 head 學到指代關係（"it" → "animal"）。呢個概念同 CNN 用多個 filters 學唔同特徵類似。Multi-Head 嘅參數量通常同 Single-Head 差唔多（A、B 錯），而且同 positional encoding 無關（D 錯）。
</details>

---

### Q11. Multi-Head Attention 嘅計算

假設 $d_{model} = 512$，$h = 8$ 個 heads，每個 head 嘅維度 $d_k$ 係幾多？

- A) 512
- B) 256
- C) 128
- D) 64

<details>
<summary>答案</summary>

**D**

$d_k = d_{model} / h = 512 / 8 = 64$。Multi-Head Attention 將 $d_{model}$ 平均分配畀每個 head，所以每個 head 處理 64 維嘅投射。呢種設計令 Multi-Head Attention 嘅總計算量同 Single-Head Attention 差唔多。
</details>

---

### Q12. Add & Norm 嘅殘差連接

殘差連接 (Residual Connection) 嘅主要作用係：

- A) 減少模型嘅參數量
- B) 避免梯度消失，令更深嘅網絡更容易訓練
- C) 增加模型嘅非線性
- D) 令 attention weights 更加均勻

<details>
<summary>答案</summary>

**B**

殘差連接將子層嘅輸入直接加到子層嘅輸出上（$\text{output} = f(x) + x$），令梯度可以透過「捷徑」直接傳回去，避免梯度消失。呢個係訓練深層網絡嘅關鍵技術。A 錯——殘差連接唔改變參數量；C 錯——殘差連接本身係線性操作；D 同 attention weights 無關。
</details>

---

### Q13. Layer Normalization

Layer Normalization 嘅效果包括：

- A) 將數據歸一化到均值 0、標準差 1，穩定訓練
- B) 將數據嘅維度減半
- C) 自動調整 learning rate
- D) 將所有負值設為 0

<details>
<summary>答案</summary>

**A**

Layer Normalization 對每個 sample 嘅所有 features 做歸一化，令佢哋嘅均值為 0、標準差為 1。呢樣可以穩定訓練過程，加速收斂，同時有一定嘅正則化效果。B 描述嘅係降維操作；C 係 learning rate scheduler 嘅功能；D 描述嘅係 ReLU 激活函數。
</details>

---

### Q14. Feed-Forward Network

Transformer 入面嘅 Feed-Forward Network 嘅作用係：

- A) 計算 attention weights
- B) 引入非線性同學習更複雜嘅表示
- C) 減少序列長度
- D) 生成 positional encoding

<details>
<summary>答案</summary>

**B**

Feed-Forward Network（兩個線性層 + ReLU 激活函數）嘅主要作用係引入非線性，令模型可以學習到更加複雜嘅關係。Self-attention 嘅輸出係線性加權和，FFN 對呢個結果做進一步嘅非線性轉換，增加模型嘅表達能力。A 係 attention 本身做嘅；C 同 D 都唔係 FFN 嘅功能。
</details>

---

### Q15. Teacher Forcing

Teacher Forcing 嘅主要目的係：

- A) 令模型學識自己糾正錯誤
- B) 避免 decoder 訓練時嘅錯誤累積
- C) 增加訓練數據嘅多樣性
- D) 令 encoder 同 decoder 同步更新

<details>
<summary>答案</summary>

**B**

Teacher Forcing 喺訓練時用真實嘅目標序列（ground truth）作為 decoder 嘅輸入，而唔係用模型自己嘅預測。噉可以避免一步預測錯導致後面全部錯嘅錯誤累積問題，加速訓練收斂。A 啱啱相反——Teacher Forcing 唔係教模型糾正錯誤，而係直接提供正確答案；C 同 D 同 Teacher Forcing 無關。
</details>

---

### Q16. Masked Multi-Head Attention

Decoder 嘅 Masked Multi-Head Attention 嘅 mask 目的係：

- A) 隱藏 encoder 嘅某啲位置
- B) 防止 decoder attend to 未來嘅位置（即仲未生成嘅詞語）
- C) 減少計算量
- D) 避免 padding tokens 嘅影響

<details>
<summary>答案</summary>

**B**

Mask 確保 decoder 喺生成第 $t$ 個詞語嗰陣，只能 attend to 第 1 到第 $t-1$ 個位置，唔能夠偷睇未來嘅詞語。實現方式係將上三角嘅 attention scores 設為 $-\infty$，經過 softmax 後變成 0。A 錯——mask 唔係用喺 encoder 上；C 計算量冇實質減少；D 描述嘅係 padding mask，同 causal mask 唔同。
</details>

---

### Q17. Mask Matrix 嘅實現

Masked attention 嘅公式 $Z' = \text{softmax}(QK^T + M) \cdot V^T$ 入面，mask matrix $M$ 嘅上三角部分填嘅值係：

- A) 0
- B) 1
- C) $-\infty$
- D) $-1$

<details>
<summary>答案</summary>

**C**

Mask matrix 嘅上三角部分填 $-\infty$，因為 $e^{-\infty} = 0$，所以經過 softmax 之後，被 mask 嘅位置嘅 attention weight 會變成 0，達到「遮蔽」嘅效果。填 0（A）冇效果；填 1（B）反而會增加 score；填 $-1$（D）只係輕微減少 score，唔足以完全遮蔽。
</details>

---

### Q18. Cross Attention 嘅 QKV 來源

喺 Encoder-Decoder Attention（Cross Attention）入面，Q、K、V 分別嚟自：

- A) Q 嚟自 Encoder，K 同 V 嚟自 Decoder
- B) Q 嚟自 Decoder，K 同 V 嚟自 Encoder
- C) Q、K、V 全部嚟自 Encoder
- D) Q、K、V 全部嚟自 Decoder

<details>
<summary>答案</summary>

**B**

Cross Attention 嘅設計係：Decoder 提供 Query（「我需要搵咩信息？」），Encoder 提供 Key 同 Value（「我有咩信息可以提供？」）。噉 decoder 可以根據自己嘅狀態去 encoder 入面搵到最相關嘅信息。C 描述嘅係 encoder self-attention；D 描述嘅係 decoder self-attention；A 搞反咗方向。
</details>

---

### Q19. Output Layer

以下關於 Transformer Decoder 輸出層嘅描述，邊個係**正確**嘅？

- A) 輸出層只有一個 softmax，冇 linear layer
- B) Linear layer 將 decoder 輸出投射到詞彙表大細嘅維度，然後 softmax 將 logits 轉成概率
- C) 輸出層直接輸出詞語嘅 embedding
- D) Linear layer 嘅 weights 必須隨機初始化，唔能夠同 embedding 共享

<details>
<summary>答案</summary>

**B**

Decoder 嘅輸出先經過一個 Linear layer（$d_{model} \to V$，V 係詞彙表大細），將 decoder 嘅表示投射到同詞彙表一樣大嘅維度，得到 logits。然後 softmax 將呢啲 logits 轉成概率分佈，概率最高嘅位置對應嘅詞語就係預測結果。A 漏咗 linear layer；C 唔正確；D 錯——linear weights 通常會同 input embedding matrix 共享（weight tying）。
</details>

---

### Q20. 點解 Pretraining + Transformers？

以下邊個係 Transformer 成為主流架構嘅**真正原因**？

- A) Transformer 比 LSTM 計算更加快
- B) Transformer 喺機器翻譯上表現遠超 RNN 同 CNN
- C) Transformer 嘅 scalability 更好——隨住參數增加，性能持續提升
- D) 因為 Transformer 只用 attention，結構最簡單

<details>
<summary>答案</summary>

**C**

Transformer 成為主流嘅真正原因係 **Scalability**。實際上，相同參數量下 Transformer 比 LSTM 更慢（A 錯）；RNN/CNN 喺機器翻譯上可以做到同樣好（B 錯）；「只用 attention」本身唔係優勢（D 錯）。Transformer 嘅真正強處係：佢有足夠嘅 capacity，可以更好噉 optimize，搵到嘅解可以 generalize，最重要嘅係 scale 到百億以上參數時性能仲會持續提升。
</details>

---

## 答案總表

| 題號 | 答案 | 題號 | 答案 |
|------|------|------|------|
| Q1 | B | Q11 | D |
| Q2 | B | Q12 | B |
| Q3 | B | Q13 | A |
| Q4 | B | Q14 | B |
| Q5 | C | Q15 | B |
| Q6 | C | Q16 | B |
| Q7 | B | Q17 | C |
| Q8 | B | Q18 | B |
| Q9 | B | Q19 | B |
| Q10 | C | Q20 | C |
