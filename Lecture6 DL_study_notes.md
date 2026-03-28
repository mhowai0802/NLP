# Lecture 6 NLP in the Era of Deep Neural Networks 學習筆記

> COMP7045 Natural Language Processing & Large Language Model — HKBU

---

## 概念：循環神經網絡 (Recurrent Neural Networks / RNN)

### 解釋
傳統嘅神經網絡假設所有輸入（同輸出）都係互相獨立嘅，但好多 NLP 任務需要處理**序列數據 (sequential data)**——例如一句話入面，後面嘅詞語同前面嘅詞語有好強嘅依賴關係。**RNN** 就係專門為序列數據設計嘅神經網絡架構。

RNN 嘅核心特點：
- **循環性 (Recurrence)**：對序列入面嘅每個元素執行相同嘅運算，輸出依賴於之前嘅計算結果
- **記憶能力 (Memory)**：hidden state 會捕捉到目前為止已經處理咗嘅信息
- 最早期嘅標準 RNN 係 **Vanilla RNN**（又叫 tanh-RNN），由 Rumelhart 等人喺 1986 年提出

RNN 嘅優點：
1. 可以處理**任意長度**嘅輸入序列
2. 第 $t$ 步嘅計算理論上可以利用好多步之前嘅信息
3. 模型大細唔會因為輸入變長而增加
4. 每個 timestep 都用相同嘅 weights，輸入處理具有對稱性

### 例子
想像你喺讀一個句子：「The clouds are in the ___」。當你讀到 "the" 嘅時候，你嘅大腦已經記住咗前面嘅 "clouds" 同 "are in"，所以你好自然咁預測下一個詞語係 "sky"。RNN 就係模仿呢種「邊讀邊記」嘅過程——每讀一個詞語，就更新一次 hidden state，將之前嘅信息壓縮進去。

### 短答題
Q: 傳統神經網絡 (Traditional Neural Network) 同 RNN 喺處理輸入數據方面有咩根本性嘅分別？
<details>
<summary>答案</summary>
傳統神經網絡假設所有輸入同輸出都係互相獨立嘅，唔考慮數據之間嘅順序關係。而 RNN 專門設計用嚟處理序列數據，佢會對序列入面嘅每個元素執行相同嘅任務，而且輸出依賴於之前嘅計算結果——即係有「記憶」功能，可以利用序列入面嘅時序信息。
</details>

### 計算題
Q: 假設一個 Vanilla RNN 嘅 hidden state 更新公式為：

$$
h_t = \tanh(W_h \cdot h_{t-1} + W_x \cdot x_t + b)
$$

其中 $W_h = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$，$W_x = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$，$b = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$，初始 hidden state $h_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$。

如果輸入 $x_1 = 1$，計算 $h_1$（唔使計 tanh，假設直接用線性激活）。

<details>
<summary>答案</summary>

$$
h_1 = W_h \cdot h_0 + W_x \cdot x_1 + b
$$

$$
= \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \end{bmatrix} + \begin{bmatrix} 1 \\ 1 \end{bmatrix} \cdot 1 + \begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

$$
= \begin{bmatrix} 0 \\ 0 \end{bmatrix} + \begin{bmatrix} 1 \\ 1 \end{bmatrix} + \begin{bmatrix} 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
$$

所以 $h_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$。
</details>

---

## 概念：梯度消失與梯度爆炸 (Vanishing & Exploding Gradients)

### 解釋
RNN 喺訓練時用到 **Backpropagation Through Time (BPTT)**，即係將 loss 對每一個 timestep 嘅參數做反向傳播。但係當序列好長嘅時候，會出現兩個嚴重問題：

1. **梯度消失 (Vanishing Gradients)**：經過多個 timestep 嘅連乘之後，梯度會越嚟越細，趨近於 0。結果係 RNN 無法學習到**長距離依賴 (long-term dependencies)**——雖然理論上第 $t$ 步可以用到第 1 步嘅信息，但實際上只能捕捉到短期記憶。

2. **梯度爆炸 (Exploding Gradients)**：梯度越嚟越大，導致 SGD 嘅更新步幅過大，參數跳到一個好差嘅位置。最壞情況下會產生 Inf 或 NaN，需要從之前嘅 checkpoint 重新開始訓練。

呢兩個問題係 Vanilla RNN 嘅主要缺陷，亦係後來 LSTM 同 GRU 被發明嘅原因。

### 例子
考慮句子：「I grew up in **China**…… I speak fluent ___」

要正確預測 "Chinese"，模型需要記住好遠之前嘅 "China" 呢個詞語。但 Vanilla RNN 因為梯度消失，hidden state 入面關於 "China" 嘅信息喺經過好多 timestep 之後已經幾乎消失晒，所以佢好難做到呢種長距離依賴。

相反，一個短距離嘅例子：「The clouds are in the ___」，要預測 "sky" 就容易好多，因為相關信息（"clouds"）就喺幾步之前。

### 短答題
Q: 梯度爆炸 (Exploding Gradients) 會對模型訓練造成咩具體影響？有咩簡單嘅應對方法？
<details>
<summary>答案</summary>
梯度爆炸會導致 SGD 嘅更新步幅過大，令參數跳到一個好差嘅配置（高 loss 嘅區域）。最壞情況下，網絡嘅數值會變成 Inf 或 NaN，導致訓練完全失敗，需要從之前嘅 checkpoint 重新開始。常見嘅應對方法係 **gradient clipping**：當梯度嘅 norm 超過某個閾值時，將梯度按比例縮小。
</details>

### 計算題
Q: 假設 RNN 嘅梯度傳播涉及重複乘以一個權重矩陣。如果某個 scalar weight $w = 0.5$，計算經過 10 個 timestep 後嘅梯度衰減因子 $w^{10}$。如果 $w = 2$，同樣計算 $w^{10}$，並解釋結果。

<details>
<summary>答案</summary>

**梯度消失 ($w = 0.5$)：**

$$
w^{10} = 0.5^{10} = \frac{1}{1024} \approx 0.000977
$$

梯度衰減到原來嘅約 **0.1%**，幾乎消失。

**梯度爆炸 ($w = 2$)：**

$$
w^{10} = 2^{10} = 1024
$$

梯度放大咗 **1024 倍**，會導致參數更新過大。

呢個例子清楚說明：當 $|w| < 1$ 時梯度會指數級衰減（vanishing），當 $|w| > 1$ 時梯度會指數級增長（exploding）。
</details>

---

## 概念：長短期記憶網絡與門控循環單元 (LSTM & GRU)

### 解釋
為咗解決 Vanilla RNN 嘅梯度消失問題，研究者提出咗兩種改良架構：

**LSTM (Long Short-Term Memory)**（Hochreiter & Schmidhuber, 1997）：
- 引入咗一個額外嘅 **cell state** $C_t$，作為長期記憶嘅「高速公路」
- 用三個 **gate** 嚟控制信息嘅流動：
  - **Forget gate** $f_t$：決定要遺忘幾多舊嘅 cell state
  - **Input gate** $i_t$：決定要記住幾多新嘅信息
  - **Output gate** $o_t$：決定要輸出幾多 cell state 嘅信息
- 每個 gate 都係一個 sigmoid 層，輸出值介乎 0 到 1

**GRU (Gated Recurrent Unit)**（Cho et al., 2014）：
- LSTM 嘅簡化版本，只用兩個 gate：**reset gate** 同 **update gate**
- 冇獨立嘅 cell state，直接喺 hidden state 上操作
- 參數比 LSTM 少，計算效率更高
- 效果通常同 LSTM 差唔多

### 例子
想像 LSTM 嘅 cell state 就好似一條「傳送帶」：信息可以沿住佢由頭到尾傳送，中間嘅 gate 就好似控制站——forget gate 決定丟棄邊啲過時信息（例如句子嘅主語變咗），input gate 決定加入邊啲新信息（例如新嘅主語），output gate 決定呢一步要用到幾多信息嚟產生輸出。呢種設計令信息可以跨越好多 timestep 而唔衰減。

### 短答題
Q: LSTM 係點樣解決 Vanilla RNN 嘅梯度消失問題嘅？
<details>
<summary>答案</summary>
LSTM 引入咗一個獨立嘅 cell state $C_t$ 作為長期記憶通道。信息可以沿住 cell state 相對暢通咁傳播，因為 cell state 嘅更新係通過**加法** ($C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$) 而唔係純粹嘅矩陣相乘。當 forget gate 嘅值接近 1 時，之前嘅 cell state 可以幾乎完整咁保留，令梯度可以跨越好多 timestep 而唔消失。
</details>

### 計算題
Q: 假設 LSTM 嘅 forget gate 輸出 $f_t = 0.9$（保留 90% 嘅舊信息），input gate 輸出 $i_t = 0.3$，候選 cell state $\tilde{C}_t = 2.0$，舊 cell state $C_{t-1} = 5.0$。用以下公式計算新嘅 cell state $C_t$：

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

<details>
<summary>答案</summary>

$$
C_t = f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t
$$

$$
= 0.9 \times 5.0 + 0.3 \times 2.0
$$

$$
= 4.5 + 0.6 = 5.1
$$

新嘅 cell state $C_t = $ **5.1**。可以睇到，因為 forget gate ($f_t = 0.9$) 接近 1，舊嘅信息 $C_{t-1} = 5.0$ 大部分被保留（$4.5$），同時加入少量新信息（$0.6$）。呢個就係 LSTM 維持長期記憶嘅機制。
</details>

---

## 概念：雙向 RNN (Bi-directional RNN)

### 解釋
普通嘅 RNN 只會由左到右（forward direction）處理序列，即係每個 timestep 只能利用**之前**嘅信息。但喺好多 NLP 任務入面，一個詞語嘅意思可能同時取決於佢**前面**同**後面**嘅詞語。

**Bi-directional RNN** 解決呢個問題嘅方法係：
- 同時運行兩個 RNN：一個由左到右（Forward RNN），一個由右到左（Backward RNN）
- 每個 timestep 嘅最終表示係兩個方向嘅 hidden state 嘅**拼接 (concatenation)**
- 呢樣可以同時捕捉到前後文嘅信息

### 例子
考慮兩個句子：
- He said, "**Teddy** Bears are on sale"（Teddy 係玩具熊嘅一部分）
- He said, "**Teddy** Roosevelt was a great president"（Teddy 係人名）

如果只用 Forward RNN（由左到右），讀到 "Teddy" 嘅時候你只知道 "He said"，根本唔夠信息判斷 "Teddy" 係人名定係玩具。但如果加埋 Backward RNN（由右到左），你就可以睇到後面嘅 "Bears" 或 "Roosevelt"，從而正確判斷。

### 短答題
Q: 喺咩情況下 Bi-directional RNN 比普通嘅單向 RNN 更有優勢？有冇唔適合用 Bi-directional RNN 嘅情況？
<details>
<summary>答案</summary>
Bi-directional RNN 喺需要同時考慮前後文信息嘅任務入面更有優勢，例如 Named Entity Recognition（需要知道前後嘅詞語先能判斷一個詞語係咪人名）、POS Tagging、Sentiment Analysis 等。但喺**語言模型 (Language Model)** 或者**實時生成任務**入面，因為我哋喺預測下一個詞語嘅時候係睇唔到未來嘅詞語，所以唔可以用 Bi-directional RNN。
</details>

### 計算題
Q: 假設一個 Bi-directional RNN 嘅 Forward RNN hidden dimension 係 128，Backward RNN hidden dimension 都係 128。對於一個長度為 20 嘅句子：
1. 每個 timestep 嘅最終 hidden state 嘅維度係幾多？
2. 整個句子嘅 representation matrix 嘅 shape 係咩？

<details>
<summary>答案</summary>

1. 每個 timestep 嘅最終 hidden state 係 forward 同 backward hidden state 嘅拼接：

$$
\text{dim} = 128 + 128 = 256
$$

2. 整個句子有 20 個 timestep，每個 timestep 有 256 維嘅 hidden state，所以 representation matrix 嘅 shape 係：

$$
20 \times 256
$$

呢個 matrix 嘅每一行包含咗對應詞語嘅前後文信息。
</details>

---

## 概念：RNN 嘅應用 (Applications of RNN)

### 解釋
RNN 嘅不同架構可以應用喺多種 NLP 任務上：

1. **Sequence Labeling**（序列標注）：為序列入面嘅每一個元素分配一個標籤。例如 POS Tagging（詞性標注）、Named Entity Recognition（命名實體識別）。呢個係 many-to-many 架構。

2. **Neural Machine Translation (NMT)**（神經機器翻譯）：用 **Encoder-Decoder** 架構，Encoder RNN 將源語言句子編碼成一個固定長度嘅向量，Decoder RNN 將呢個向量解碼成目標語言嘅句子。

3. **Image Captioning**（圖像描述生成）：結合 CV 同 NLP，用 CNN（如 ConvNet）做 encoder 提取圖像特徵，再用 RNN 做 decoder 生成文字描述。輸入格式係 [image → captions]。

4. **Question Answering (QA)**（問答系統）：同樣可以用 Encoder-Decoder 範式——Encoder 處理問題，Decoder 生成答案。方法包括 IR-based、Knowledge-based（如 Siri）、Hybrid/DeepQA（如 IBM Watson）等。

### 例子
**NMT 例子**：將中文「我喜歡深度學習」翻譯成英文。Encoder RNN 逐字讀入中文句子，最後一步嘅 hidden state 包含咗成句嘅語義信息，然後 Decoder RNN 根據呢個 hidden state 逐詞生成 "I like deep learning"。

**Image Captioning 例子**：輸入一張小朋友踢波嘅相片，CNN encoder 提取出「小朋友」、「草地」、「足球」等視覺特徵，RNN decoder 就會生成 "A boy is playing soccer on the grass"。

### 短答題
Q: Neural Machine Translation (NMT) 同 Image Captioning 喺架構上有咩相似之處？主要分別又係咩？
<details>
<summary>答案</summary>
兩者都用 Encoder-Decoder 架構：Encoder 將輸入信息壓縮成一個向量表示，Decoder 再將呢個向量解碼生成輸出序列。主要分別在於 Encoder 嘅部分：NMT 嘅 Encoder 用 RNN 處理源語言嘅文本序列，而 Image Captioning 嘅 Encoder 用 CNN（ConvNet）處理圖像像素，將 CNN 嘅輸出作為 Decoder RNN 嘅初始輸入。
</details>

### 計算題
Q: 一個 Encoder-Decoder NMT 模型中，Encoder LSTM 嘅 hidden dimension 係 512，Decoder LSTM 嘅 hidden dimension 都係 512，目標語言嘅詞彙表大細 $|V_{target}| = 30{,}000$。Decoder 最後一層係一個 linear layer 將 hidden state 映射到詞彙表。呢個 linear layer 嘅 weight matrix 嘅 shape 係咩？有幾多個參數（唔計 bias）？

<details>
<summary>答案</summary>

Linear layer 將 512 維嘅 hidden state 映射到 30,000 維嘅詞彙表分佈：

$$
\text{Weight matrix shape} = |V_{target}| \times d_{hidden} = 30{,}000 \times 512
$$

參數數量：

$$
30{,}000 \times 512 = 15{,}360{,}000
$$

呢個 linear layer 有 **15,360,000**（約 1536 萬）個參數。呢個就係 NMT 模型入面最大嘅一個 layer，因為詞彙表通常好大。
</details>

---

## 概念：卷積神經網絡用於 NLP (CNN for NLP)

### 解釋
**CNN (Convolutional Neural Network)** 最初係為圖像處理而設計嘅，但後來被發現喺 NLP 入面都好有效。

**CNN 嘅三個關鍵組件**：
1. **Convolution（卷積）**：用 filter/kernel 喺輸入上滑動，提取局部特徵
2. **Pooling（池化）**：將特徵圖壓縮，減少參數量同提高 robustness
3. **Multiple Feature Maps（多通道特徵圖）**：用多個唔同嘅 filter 提取唔同嘅特徵

**CNN 喺 NLP 嘅應用方式**：
- 輸入唔再係圖像像素，而係句子或文檔——每一行代表一個詞語嘅向量（word embedding）
- 喺 CV 入面 filter 係喺局部 patch 上滑動，但喺 NLP 入面 filter 係喺**完整嘅行（整個詞向量）**上滑動
- 呢個做法嘅好處係可以捕捉**局部 n-gram 特徵**，而且計算可以高度並行化

CNN 嘅核心思想係：每一層學習唔同層次嘅抽象特徵。淺層學到邊緣、紋理等低級特徵，深層學到更複雜嘅結構。

### 例子
假設輸入句子係 "wait for the video and do n't rent it"，每個詞語用一個 5 維嘅 word embedding 表示，咁輸入矩陣就係 $9 \times 5$。一個大細為 $3 \times 5$ 嘅 filter 會一次睇 3 個連續嘅詞語（即 trigram），由上到下滑動，捕捉類似 "do n't rent" 呢種局部模式。如果有 100 個唔同嘅 filter，就可以同時捕捉 100 種唔同嘅 n-gram 特徵。

### 短答題
Q: CNN 喺 Computer Vision 同 NLP 入面嘅 filter 滑動方式有咩分別？點解？
<details>
<summary>答案</summary>
喺 CV 入面，filter 係喺圖像嘅局部 patch 上二維滑動（左右同上下）。喺 NLP 入面，filter 係喺完整嘅行（whole rows）上滑動，即一次覆蓋一個或多個完整嘅詞向量，只沿住序列方向（上下 / 時間方向）移動。原因係每一行代表一個詞語嘅完整 embedding，將一個詞語嘅向量切開冇意義；而沿住序列方向滑動可以捕捉相鄰詞語嘅組合模式（n-gram patterns）。
</details>

### 計算題
Q: 假設一個用於 sentence classification 嘅 CNN 模型，輸入句子長度為 10 個詞語，每個詞語嘅 word embedding 維度為 300，filter 大細為 $3 \times 300$（即 trigram filter），stride = 1，冇 padding。
1. 一個 filter 滑動後會產生幾多個值（即 feature map 嘅長度）？
2. 如果用 128 個 filter，最後通過 max-over-time pooling，最終嘅 feature vector 維度係幾多？

<details>
<summary>答案</summary>

1. 輸入矩陣 shape = $10 \times 300$，filter height = 3，stride = 1，冇 padding：

$$
\text{Feature map 長度} = 10 - 3 + 1 = 8
$$

一個 filter 產生 **8** 個值。

2. Max-over-time pooling 會從每個 filter 嘅 feature map 入面取一個最大值，所以：

$$
\text{最終 feature vector 維度} = \text{filter 數量} = 128
$$

128 個 filter 經過 max pooling 後得到一個 **128 維**嘅向量，可以直接用嚟做分類。
</details>

---

## 概念：CNN 喺 NLP 嘅應用 (CNN Applications in NLP)

### 解釋
CNN 喺 NLP 入面有幾個重要嘅應用：

1. **Sentence Modeling**（句子建模）：
   - 用 **Dynamic k-Max Pooling** 動態選取 top-k 個最重要嘅特徵
   - **Folding** 操作：將每兩行加埋，減少特徵維度
   - 用 **Multiple Feature Maps** 捕捉唔同類型嘅特徵
   - 參考：Blunsom et al., 2014

2. **Sentence Classification**（句子分類）：
   - Kim (2014) 提出嘅 CNN 模型引入 **Multi-Channel** 機制：用兩組 word vectors（一組固定、一組可訓練），每個 filter 同時應用喺兩個 channel 上
   - 呢個做法類似 CV 入面嘅 RGB channels

3. **Neural Language Model**：
   - Facebook AI 提出嘅 Convolutional Sequence to Sequence 模型（ICML 2017）
   - Encoder 同 Decoder 都用 convolution 操作
   - 引入 **positional vectors** $p = (p_1, p_2, \ldots, p_m)$ 嚟保留詞序信息
   - 將 word embedding 同 positional vector 相加：$e_i = w_i + p_i$

### 例子
**Sentence Classification 例子**：假設你要做 sentiment analysis，判斷一條評論係正面定負面。Kim 嘅 CNN 模型會用幾個唔同大細嘅 filter（例如 bigram、trigram、4-gram）嚟掃描成句評論，每個 filter 捕捉唔同長度嘅 n-gram 模式。然後通過 max pooling 提取最重要嘅特徵，最後用一個 softmax classifier 做分類。Multi-channel 嘅設計令模型可以同時利用 pre-trained embedding 嘅通用知識同 task-specific 嘅微調。

### 短答題
Q: 喺 CNN 嘅 Convolutional Sequence to Sequence 模型入面，點解需要引入 positional vectors？
<details>
<summary>答案</summary>
因為 CNN 唔似 RNN 有天然嘅時序處理能力。CNN 嘅 convolution 操作本身係位置不變嘅 (position-invariant)，即同一個 filter 無論喺句子嘅邊個位置都產生相同嘅效果，所以模型本身唔知道詞語嘅順序。引入 positional vectors $p_i$ 並同 word embedding $w_i$ 相加（$e_i = w_i + p_i$），可以令模型知道每個詞語喺句子入面嘅位置，從而保留詞序信息。
</details>

### 計算題
Q: 喺 Kim (2014) 嘅 Sentence Classification CNN 中，假設句子長度為 7，word embedding 維度為 50。模型用三種 filter：
- 50 個 bigram filter（$2 \times 50$）
- 50 個 trigram filter（$3 \times 50$）
- 50 個 4-gram filter（$4 \times 50$）

每個 filter 經過 max-over-time pooling 後得到 1 個值。最終 feature vector 嘅總維度係幾多？

<details>
<summary>答案</summary>

每種 filter 經過 max pooling 後各產生同 filter 數量相同嘅值：

- Bigram filters: $50$ 個值
- Trigram filters: $50$ 個值
- 4-gram filters: $50$ 個值

所有 filter 嘅輸出拼接起嚟：

$$
\text{最終 feature vector 維度} = 50 + 50 + 50 = 150
$$

最終係一個 **150 維**嘅向量，之後可以接 softmax layer 做分類。
</details>

---

## 概念：遞歸神經網絡與句法分析樹 (Recursive Neural Networks / RvNN & Parse Trees)

### 解釋
**Parse Tree（句法分析樹）** 係用嚟表示句子嘅語法結構嘅樹狀圖。佢可以表達：
- 每個詞語嘅詞性 (Part-of-Speech)
- 短語結構：名詞短語 (NP)、介詞短語 (PP)、動詞短語 (VP) 等
- 詞語之間嘅語法關係（例如主語、修飾語）

**RvNN (Recursive Neural Network)** 嘅核心思想係利用語言學知識（句法結構）嚟將多個詞語組合成短語嘅向量表示。同 RNN 嘅主要分別：

- **RNN** 係處理**線性序列**嘅——按照時間順序一步步處理
- **RvNN** 係處理**樹狀結構**嘅——按照語法樹嘅層級由下到上組合

RvNN 嘅計算方式：
- 輸入：兩個子節點嘅向量表示 $c_1, c_2$
- 輸出：合併後嘅父節點表示 $p = f(W \cdot [c_1; c_2] + b)$
- $f(\cdot)$ 係激活函數，$W$ 同 $b$ 係可學習嘅參數

### 例子
對於句子 "The cat sat on the mat"，parse tree 會係：
- NP: "the cat"（名詞短語，做主語）
- VP: "sat on the mat"（動詞短語）
  - PP: "on the mat"（介詞短語，做地點修飾語）
    - NP: "the mat"

RvNN 會先將 "the" 同 "cat" 嘅向量合併成 NP 嘅向量，再逐層向上合併，最終得到成句嘅向量表示。呢種做法同 RNN 嘅「由左到右逐個讀」完全唔同。

### 短答題
Q: RNN 同 RvNN 嘅根本區別係咩？喺 NLP 入面邊種更適合處理句法結構？
<details>
<summary>答案</summary>
RNN 係用嚟處理**線性序列**嘅，按照時間順序一步步處理，時間因素係區分元素嘅主要因素。RvNN 係用嚟處理**樹狀層級結構**嘅，輸入冇時間順序，而係要按照樹嘅結構由下到上層級式咁處理。對於句法結構，RvNN 更適合，因為自然語言嘅語法本身就係遞歸定義嘅（句子由短語組成，短語又由更小嘅短語或詞語組成）。
</details>

### 計算題
Q: 假設 RvNN 嘅合併函數為 $p = \tanh(W \cdot [c_1; c_2] + b)$，其中 $c_1$ 同 $c_2$ 都係 4 維嘅向量。

1. $[c_1; c_2]$（拼接後嘅向量）嘅維度係幾多？
2. 如果輸出 $p$ 都係 4 維嘅，$W$ 嘅 shape 係咩？有幾多個參數（包埋 bias $b$）？

<details>
<summary>答案</summary>

1. $c_1$ 係 4 維，$c_2$ 係 4 維，拼接後：

$$
\dim([c_1; c_2]) = 4 + 4 = 8
$$

2. $W$ 要將 8 維嘅輸入映射到 4 維嘅輸出：

$$
W \text{ 嘅 shape} = 4 \times 8
$$

$b$ 係 4 維嘅 bias 向量。

總參數：

$$
4 \times 8 + 4 = 32 + 4 = 36
$$

共 **36** 個參數。注意 RvNN 嘅一個優勢係：無論樹有幾多層，$W$ 同 $b$ 都係共享嘅（每次合併都用同一組參數），所以參數量好少。
</details>

---

## 概念：RvNN 嘅應用 (Applications of RvNN)

### 解釋
RvNN 基於樹狀結構嘅特性，喺多個 NLP 同 CV 任務上有獨特嘅應用：

1. **Sentence Parsing**（句法分析）：
   - 將句子分析成語法樹（Socher et al., 2011）
   - 同樣嘅方法可以用於自然場景嘅圖像分割

2. **Image Segmentation**（圖像分割）：
   - 圖像可以被視為由視覺片段組成（同語言嘅句法分析類似）
   - 理解圖像由咩物件組成，做物件檢測或分類

3. **Paraphrase Detection**（釋義檢測）：
   - 用 pairwise 嘅方式比較兩個句子嘅 parse tree 節點，學習句子向量

4. **Sentiment Classification**（情感分類）：
   - RvNN 特別適合處理含有**否定詞 (negation words)** 嘅句子
   - 例如 "not good" 嘅語義需要通過樹結構先合併 "not" 同 "good"，先能正確理解（Socher et al., 2013 — Sentiment Treebank）

5. **Fake News Detection**（假新聞檢測）：
   - 利用社交媒體嘅樹狀傳播結構（原帖 → 回覆 → 回覆嘅回覆）
   - 整合結構信息同內容語義嚟檢測謠言（Ma et al., 2018）

### 例子
**Sentiment Classification 例子**：考慮句子 "This movie is not very good"。如果用普通嘅 bag-of-words，"good" 會被當成正面詞語。但 RvNN 會按照 parse tree 嘅結構，先將 "not" 同 "very good" 合併，得到一個負面嘅語義表示，然後再同 "This movie is" 合併。呢樣就能正確捕捉否定嘅語義。

**Fake News Detection 例子**：一條 Twitter 帖子「#Walmart donates $10,000 to #DarrenWilson fund」引發一連串回覆，形成一棵樹。有啲回覆表示懷疑（「NEED SOURCE」），有啲表示相信。RvNN 可以利用呢個樹狀傳播結構同回覆內容嚟判斷原帖係咪謠言。

### 短答題
Q: 點解 RvNN 比普通嘅 bag-of-words 模型更適合處理含否定詞嘅情感分析？
<details>
<summary>答案</summary>
Bag-of-words 模型忽略詞語嘅順序同結構，所以 "not good" 入面嘅 "good" 會被獨立計算為正面詞語，導致錯誤嘅分析。RvNN 按照 parse tree 嘅結構將詞語組合，"not" 同 "good" 會先被合併成一個帶有否定語義嘅子樹表示，正確反映「唔好」嘅意思。呢種層級式嘅語義組合 (semantic compositionality) 係 RvNN 處理否定詞嘅關鍵優勢。
</details>

### 計算題
Q: 假設一棵用於 Fake News Detection 嘅 propagation tree 有以下結構：1 條原帖、3 條直接回覆、其中 2 條回覆各有 1 條子回覆。
1. 呢棵樹總共有幾多個節點？
2. 如果 RvNN 喺每對父子節點之間都做一次合併運算，總共需要幾多次合併運算？

<details>
<summary>答案</summary>

1. 節點數：
   - 原帖：1
   - 直接回覆：3
   - 子回覆：2

$$
\text{總節點} = 1 + 3 + 2 = 6
$$

2. 每個非根節點同佢嘅父節點之間有一條邊，每條邊對應一次合併：

$$
\text{邊數} = \text{總節點} - 1 = 6 - 1 = 5
$$

需要 **5** 次合併運算。信息由葉節點（最底嘅回覆）逐層傳遞到根節點（原帖），最終根節點嘅表示就用嚟做真假判斷。
</details>

---

## 概念：網絡嵌入 (Network Embedding)

### 解釋
除咗序列同樹狀結構之外，現實世界入面仲有好多**網絡結構 (networked data)**嘅數據，例如社交網絡、知識圖譜 (Knowledge Graph)、用戶互動網絡等。**Network Embedding** 嘅目標係將網絡入面嘅節點映射到低維嘅向量空間，令相似嘅節點有接近嘅向量表示。

主要方法有：

1. **DeepWalk**（Perozzi et al., 2014）—— 監督式方法：
   - 用 **random walks** 喺圖上生成「句子」（節點序列）
   - 然後用 Word2Vec（Skip-gram）嘅方法學習節點嘅 embedding
   - 核心思想：將圖上嘅 random walk 類比為文本中嘅句子

2. **LINE**（Tang et al., 2015）—— 非監督式方法：
   - 保留網絡嘅一階相似度（直接連接嘅節點）同二階相似度（有相似鄰居嘅節點）
   - 適合大規模網絡

3. **Node2vec**（Grover et al., 2016）—— 非監督式方法：
   - DeepWalk 嘅改進版，引入有偏嘅 random walk
   - 可以控制 walk 嘅策略，平衡 BFS（捕捉局部結構）同 DFS（捕捉全局結構）

### 例子
想像一個社交媒體網絡，每個人係一個節點，朋友關係係一條邊。DeepWalk 會從每個人出發，隨機「行走」到佢嘅朋友、朋友嘅朋友等等，生成好多條路徑。呢啲路徑就好似「句子」一樣——經常一齊出現喺同一條路徑入面嘅人，大機會係同一個社交圈子嘅。然後用 Word2Vec 嘅方法，就可以學到每個人嘅 embedding，使得同一圈子嘅人嘅向量接近。

### 短答題
Q: DeepWalk 係點樣將 graph 上嘅 network embedding 問題轉化為 NLP 嘅 word embedding 問題嘅？
<details>
<summary>答案</summary>
DeepWalk 首先喺 graph 上做 random walks，即從一個節點出發隨機遊走到相鄰節點，生成一系列節點序列。呢啲節點序列被類比為 NLP 入面嘅「句子」，每個節點被類比為「詞語」。然後直接套用 Word2Vec 嘅 Skip-gram 模型嚟學習每個節點嘅低維向量表示。呢種做法嘅核心 insight 係：graph 上嘅 random walk 序列同自然語言文本有類似嘅統計特性（即附近嘅元素傾向有相似嘅語義）。
</details>

### 計算題
Q: 假設一個社交網絡有 1,000 個節點。用 DeepWalk 做 network embedding：每個節點開始 10 條 random walks，每條 walk 長度為 80。
1. 總共生成幾多條 random walk 序列？
2. 如果用 window size = 5 嘅 Skip-gram，每條 walk 最多可以產生幾多個 (target, context) training pairs？（簡化計算：假設每個 position 嘅 target word 有 10 個 context words）

<details>
<summary>答案</summary>

1. 每個節點 10 條 walk，共 1,000 個節點：

$$
\text{總 walks} = 1{,}000 \times 10 = 10{,}000 \text{ 條}
$$

2. 每條 walk 有 80 個位置。Window size = 5 代表左右各 5 個 context。對於中間嘅位置，每個 target 有 10 個 context words。

$$
\text{每條 walk 最多 training pairs} = 80 \times 10 = 800
$$

（實際上邊界位置嘅 context 會少啲，但大致估計）

$$
\text{總 training pairs} \approx 10{,}000 \times 800 = 8{,}000{,}000
$$

約 **800 萬**個 training pairs，足以訓練出有意義嘅 node embeddings。
</details>

---

## 概念總結表

| # | 概念 | 一句解釋 |
|---|------|----------|
| 1 | 循環神經網絡 (RNN) | 專門處理序列數據嘅神經網絡，hidden state 保留之前嘅計算信息 |
| 2 | 梯度消失與梯度爆炸 | RNN 訓練時梯度會指數級衰減或增長，導致無法學習長距離依賴 |
| 3 | LSTM & GRU | 用 gate 機制控制信息流動，解決 Vanilla RNN 嘅梯度消失問題 |
| 4 | 雙向 RNN (Bi-directional RNN) | 同時由左到右同由右到左處理序列，捕捉前後文信息 |
| 5 | RNN 嘅應用 | Sequence Labeling、NMT、Image Captioning、QA 等任務 |
| 6 | CNN for NLP | 用卷積操作喺詞向量上滑動，捕捉局部 n-gram 特徵 |
| 7 | CNN 嘅 NLP 應用 | Sentence Modeling、Sentence Classification（Multi-Channel）、Neural Language Model |
| 8 | RvNN 與 Parse Tree | 利用樹狀語法結構遞歸合併詞語成短語嘅向量表示 |
| 9 | RvNN 嘅應用 | Sentiment Classification、Sentence Parsing、Fake News Detection 等 |
| 10 | 網絡嵌入 (Network Embedding) | 用 DeepWalk / LINE / Node2vec 將網絡節點映射到低維向量空間 |
