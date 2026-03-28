# Lecture 6 NLP in the Era of Deep Neural Networks — 單選題測驗

> COMP7045 Natural Language Processing & Large Language Model — HKBU
> 共 20 題，每題 1 分

---

### Q1. RNN 嘅核心特點

以下關於 RNN 嘅描述，邊個係**正確**嘅？

- A) RNN 假設所有輸入都係互相獨立嘅
- B) RNN 對序列入面嘅每個元素執行相同嘅任務，輸出依賴於之前嘅計算
- C) RNN 嘅模型大細會隨住輸入長度增加而增大
- D) RNN 每個 timestep 用唔同嘅 weights

<details>
<summary>答案</summary>

**B**

RNN 嘅核心特點係循環性 (recurrence)：對序列入面嘅每個元素執行相同嘅任務，而且輸出依賴於之前嘅計算結果。A 描述嘅係傳統神經網絡嘅假設；C 係錯嘅，RNN 嘅模型大細唔會因為輸入變長而增加；D 都係錯嘅，RNN 每個 timestep 共享相同嘅 weights。
</details>

---

### Q2. RNN 嘅優勢

以下邊個**唔係** RNN 嘅優點？

- A) 可以處理任意長度嘅輸入序列
- B) 每個 timestep 共享相同嘅 weights
- C) 計算速度比 CNN 快
- D) 模型大細唔會因為輸入變長而增加

<details>
<summary>答案</summary>

**C**

RNN 嘅計算係**循序嘅 (sequential)**，每個 timestep 必須等上一步完成先可以開始，所以實際上 RNN 嘅計算速度比可以高度並行化嘅 CNN **慢**。RNN 嘅真正優點包括：可以處理任意長度嘅輸入（A）、weights 共享（B）、模型大細唔隨輸入增大（D）。
</details>

---

### Q3. 梯度消失 (Vanishing Gradients)

梯度消失問題對 RNN 嘅主要影響係：

- A) 模型嘅訓練速度變慢
- B) 模型無法學習到長距離依賴 (long-term dependencies)
- C) 模型嘅參數變成 NaN
- D) 模型嘅 hidden state 維度縮小

<details>
<summary>答案</summary>

**B**

梯度消失意味住經過多個 timestep 嘅反向傳播後，梯度趨近 0，導致早期 timestep 嘅參數幾乎得唔到更新。結果係 RNN 實際上只能捕捉短期記憶，無法學習到長距離依賴。C 描述嘅係梯度爆炸嘅最壞情況；A 只係間接影響；D 同梯度消失無關。
</details>

---

### Q4. 梯度爆炸 (Exploding Gradients)

以下關於梯度爆炸嘅描述，邊個係**正確**嘅？

- A) 梯度爆炸令模型學習到更好嘅長距離依賴
- B) 梯度爆炸嘅常見解決方法係 gradient clipping
- C) 梯度爆炸只發生喺 LSTM 入面
- D) 梯度爆炸會令梯度趨近於 0

<details>
<summary>答案</summary>

**B**

梯度爆炸係指梯度變得過大，導致 SGD 嘅更新步幅太大，令參數跳到差嘅位置。常見嘅解決方法係 **gradient clipping**：當梯度嘅 norm 超過閾值時按比例縮小。梯度趨近 0 係梯度消失（D 錯）；LSTM 正正係為咗緩解呢啲問題而設計嘅（C 錯）；梯度爆炸係壞事唔係好事（A 錯）。
</details>

---

### Q5. LSTM 嘅 Gate 機制

LSTM 用到嘅三個 gate 分別係：

- A) Input gate, Output gate, Reset gate
- B) Forget gate, Input gate, Output gate
- C) Forget gate, Update gate, Output gate
- D) Input gate, Reset gate, Update gate

<details>
<summary>答案</summary>

**B**

LSTM 有三個 gate：**Forget gate**（決定遺忘幾多舊 cell state）、**Input gate**（決定加入幾多新信息）、**Output gate**（決定輸出幾多 cell state 嘅信息）。Reset gate 同 Update gate 係 GRU 嘅組件，唔係 LSTM 嘅。
</details>

---

### Q6. LSTM 解決梯度消失嘅原理

LSTM 主要通過咩機制嚟緩解梯度消失問題？

- A) 用更大嘅 learning rate
- B) 用 cell state 通過加法操作傳遞信息，避免純粹嘅矩陣連乘
- C) 減少 hidden state 嘅維度
- D) 用 ReLU 替代 sigmoid 激活函數

<details>
<summary>答案</summary>

**B**

LSTM 引入咗獨立嘅 cell state $C_t$，佢嘅更新公式 $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ 係**加法操作**而唔係純粹嘅矩陣相乘。當 forget gate 值接近 1 時，信息可以幾乎完整咁沿住 cell state 傳遞，令梯度唔會因為連乘而消失。
</details>

---

### Q7. GRU vs LSTM

以下關於 GRU 嘅描述，邊個係**正確**嘅？

- A) GRU 有三個 gate，比 LSTM 多一個
- B) GRU 有獨立嘅 cell state 同 hidden state
- C) GRU 只用兩個 gate：reset gate 同 update gate，參數比 LSTM 少
- D) GRU 嘅效果通常比 LSTM 差好多

<details>
<summary>答案</summary>

**C**

GRU 係 LSTM 嘅簡化版本，只有 **reset gate** 同 **update gate** 兩個 gate，冇獨立嘅 cell state。因為參數更少，計算效率更高。實踐中 GRU 嘅效果通常同 LSTM 差唔多（唔係差好多），喺某啲任務上甚至更好。
</details>

---

### Q8. 不同類型嘅 RNN 架構

Encoder-Decoder 架構（seq2seq）最適合以下邊個任務？

- A) POS Tagging（詞性標注）
- B) Image Classification
- C) Machine Translation（機器翻譯）
- D) Binary Sentiment Classification

<details>
<summary>答案</summary>

**C**

Encoder-Decoder（seq2seq）架構專門設計用嚟處理輸入序列同輸出序列長度可能唔同嘅任務，例如機器翻譯（源語言句子嘅長度同目標語言句子嘅長度通常唔同）。POS Tagging 係 many-to-many 嘅 sequence labeling 任務（輸入輸出等長）；Binary Sentiment Classification 係 many-to-one 嘅分類任務。
</details>

---

### Q9. Bi-directional RNN

Bi-directional RNN 嘅主要優勢係：

- A) 訓練速度比單向 RNN 快一倍
- B) 可以同時利用前面同後面嘅 context 信息
- C) 參數量比單向 RNN 少
- D) 可以用嚟做 Language Model 預測下一個詞語

<details>
<summary>答案</summary>

**B**

Bi-directional RNN 同時運行 Forward RNN（左到右）同 Backward RNN（右到左），每個 timestep 嘅表示包含前後文嘅信息。呢個係佢嘅主要優勢。佢嘅參數量同計算量都比單向 RNN **多**（唔係少）。Language Model 需要預測未來嘅詞語，唔可以「偷看」後面嘅 context，所以唔適合用 Bi-directional RNN。
</details>

---

### Q10. Sequence Labeling

以下邊個**唔係** sequence labeling 嘅應用？

- A) POS Tagging（詞性標注）
- B) Named Entity Recognition（命名實體識別）
- C) Machine Translation（機器翻譯）
- D) Phrasal Tagging（短語標注）

<details>
<summary>答案</summary>

**C**

Sequence labeling 係為序列入面嘅**每個元素**分配一個標籤，輸入同輸出嘅長度相同。POS Tagging（A）、NER（B）、Phrasal Tagging（D）都係典型嘅 sequence labeling 任務。Machine Translation 嘅輸入輸出長度通常唔同，屬於 sequence-to-sequence 任務，唔係 sequence labeling。
</details>

---

### Q11. Image Captioning 嘅架構

Image Captioning 嘅典型架構係：

- A) RNN Encoder + RNN Decoder
- B) CNN Encoder + RNN Decoder
- C) CNN Encoder + CNN Decoder
- D) RNN Encoder + CNN Decoder

<details>
<summary>答案</summary>

**B**

Image Captioning 用 **CNN**（如 ConvNet）做 Encoder 提取圖像特徵，再用 **RNN** 做 Decoder 生成文字描述。本質上同 Machine Translation 嘅 Encoder-Decoder 架構類似，只係將 Encoder 部分由 RNN 換成 CNN 嚟處理圖像。
</details>

---

### Q12. CNN 嘅關鍵組件

CNN 嘅三個關鍵組件係：

- A) Convolution, Pooling, Multiple Feature Maps
- B) Convolution, Attention, Softmax
- C) Pooling, Dropout, Batch Normalization
- D) Convolution, Recurrence, Gate mechanism

<details>
<summary>答案</summary>

**A**

CNN 嘅三個關鍵組件係：(1) **Convolution**（卷積操作，用 filter 提取局部特徵）、(2) **Pooling**（池化，壓縮特徵圖）、(3) **Multiple Feature Maps / Channels**（多通道特徵圖，用多個 filter 捕捉唔同特徵）。Recurrence 同 Gate mechanism 係 RNN / LSTM 嘅組件。
</details>

---

### Q13. CNN 喺 NLP 嘅輸入

CNN 應用喺 NLP 時，filter 嘅滑動方式係：

- A) 喺詞向量嘅每個維度上獨立滑動
- B) 喺句子矩陣嘅局部 patch 上二維滑動（同圖像一樣）
- C) 沿住序列方向滑動，每次覆蓋完整嘅行（整個詞向量）
- D) 隨機選取句子入面嘅詞語組合

<details>
<summary>答案</summary>

**C**

喺 NLP 入面，每一行代表一個完整嘅詞向量，將佢切開冇意義。所以 filter 嘅寬度等於 word embedding 嘅維度（覆蓋完整嘅行），只沿住序列方向（上下）滑動，捕捉相鄰詞語嘅 n-gram 模式。呢個同 CV 入面 filter 喺局部 patch 上二維滑動唔同。
</details>

---

### Q14. Sentence Classification CNN

Kim (2014) 嘅 CNN Sentence Classification 模型引入嘅 Multi-Channel 機制係指：

- A) 用多種語言嘅 word embedding
- B) 同時處理文本同圖像嘅多模態輸入
- C) 用兩組 word vectors：一組固定、一組可訓練，每個 filter 同時應用喺兩個 channel
- D) 用 RGB 三色通道處理文字嘅顏色信息

<details>
<summary>答案</summary>

**C**

Kim 嘅 Multi-Channel CNN 用兩組 word vectors 作為兩個 channel：一組係 pre-trained embedding（保持固定，保留通用語義知識），另一組係可以 fine-tune 嘅（適應具體任務）。每個 filter 同時喺兩個 channel 上卷積，結合兩者嘅優勢。呢個概念類似 CV 入面嘅多通道輸入。
</details>

---

### Q15. Positional Vectors

CNN 嘅 Convolutional Seq2Seq 模型需要引入 positional vectors 嘅原因係：

- A) 增加模型嘅參數量以提升表達能力
- B) CNN 嘅 convolution 操作本身冇時序概念，需要額外嘅位置信息
- C) Positional vectors 可以替代 word embeddings
- D) 為咗兼容 RNN 嘅輸入格式

<details>
<summary>答案</summary>

**B**

CNN 嘅 convolution 操作係位置不變嘅 (position-invariant)，同一個 filter 喺任何位置嘅效果都一樣，所以模型本身唔知道詞語嘅順序。引入 positional vectors $p_i$ 並同 word embedding $w_i$ 相加（$e_i = w_i + p_i$），可以令模型獲得位置信息，從而保留詞序。
</details>

---

### Q16. Parse Tree

以下關於 Parse Tree（句法分析樹）嘅描述，邊個係**正確**嘅？

- A) Parse tree 只能表示詞語嘅詞性，唔能表示短語結構
- B) Parse tree 可以表示詞性 (POS)、短語結構 (NP, VP, PP) 同詞語之間嘅語法關係
- C) Parse tree 係一種線性序列結構
- D) Parse tree 入面每個節點最多只有一個子節點

<details>
<summary>答案</summary>

**B**

Parse tree 係樹狀結構（唔係線性序列），可以表達多種語法信息：每個詞語嘅詞性 (POS)、短語結構（如 NP "the cat"、VP "sat on the mat"、PP "on the mat"）、以及詞語之間嘅語法關係（如主語、修飾語）。每個節點可以有多個子節點（唔係最多一個）。
</details>

---

### Q17. RNN vs RvNN

RNN 同 RvNN 嘅根本區別係：

- A) RNN 用 LSTM，RvNN 用 GRU
- B) RNN 處理線性序列（按時間順序），RvNN 處理樹狀層級結構
- C) RNN 嘅參數更多
- D) RvNN 只能處理文本，RNN 可以處理圖像

<details>
<summary>答案</summary>

**B**

RNN 係處理**線性序列**嘅，按照時間順序一步步處理，時間因素係區分元素嘅主要因素。RvNN 係處理**樹狀層級結構**嘅，冇時間順序，而係按照樹嘅結構由下到上遞歸組合。兩者嘅核心區別在於處理嘅數據結構唔同。
</details>

---

### Q18. RvNN 嘅 Sentiment Classification 應用

RvNN 喺 sentiment classification 入面嘅優勢係：

- A) 計算速度比所有其他模型快
- B) 可以正確處理含否定詞嘅句子，因為佢按照語法結構組合語義
- C) 唔需要 word embedding 作為輸入
- D) 可以直接處理多語言嘅混合文本

<details>
<summary>答案</summary>

**B**

RvNN 按照 parse tree 嘅結構將詞語組合。對於含否定詞嘅句子（如 "not good"），RvNN 會先將 "not" 同 "good" 合併成一個帶有否定語義嘅表示，然後再逐層向上組合，正確反映「唔好」嘅意思。呢種語義組合性 (semantic compositionality) 係 bag-of-words 等方法做唔到嘅。
</details>

---

### Q19. DeepWalk

DeepWalk 嘅核心思想係：

- A) 用 CNN 直接處理圖結構
- B) 用 random walks 喺圖上生成節點序列，再用 Skip-gram 學習 node embeddings
- C) 用 GNN (Graph Neural Network) 做 message passing
- D) 直接用圖嘅 adjacency matrix 做 one-hot encoding

<details>
<summary>答案</summary>

**B**

DeepWalk 嘅方法係：(1) 喺圖上做 **random walks** 生成節點序列；(2) 將呢啲序列類比為 NLP 入面嘅「句子」；(3) 用 Word2Vec 嘅 **Skip-gram** 模型學習每個節點嘅低維向量表示。核心 insight 係 random walk 序列同自然語言文本有類似嘅統計特性。
</details>

---

### Q20. Network Embedding 方法比較

以下關於 LINE 同 Node2vec 嘅描述，邊個係**正確**嘅？

- A) LINE 係監督式方法，Node2vec 係非監督式方法
- B) LINE 保留一階同二階相似度；Node2vec 用有偏嘅 random walk 平衡 BFS 同 DFS
- C) LINE 同 Node2vec 都需要 node labels 做監督訓練
- D) Node2vec 唔可以用 Skip-gram 模型

<details>
<summary>答案</summary>

**B**

**LINE** 係非監督式方法（唔係監督式），佢保留網絡嘅一階相似度（直接連接嘅節點）同二階相似度（有相似鄰居嘅節點）。**Node2vec** 係 DeepWalk 嘅改進版，引入有偏嘅 random walk，可以通過參數控制 walk 策略，平衡 BFS（捕捉局部結構）同 DFS（捕捉全局結構）。兩者都係非監督式方法，唔需要 node labels。
</details>

---

## 測驗答案速查表

| 題號 | 答案 | 題號 | 答案 |
|------|------|------|------|
| Q1   | B    | Q11  | B    |
| Q2   | C    | Q12  | A    |
| Q3   | B    | Q13  | C    |
| Q4   | B    | Q14  | C    |
| Q5   | B    | Q15  | B    |
| Q6   | B    | Q16  | B    |
| Q7   | C    | Q17  | B    |
| Q8   | C    | Q18  | B    |
| Q9   | B    | Q19  | B    |
| Q10  | C    | Q20  | B    |
