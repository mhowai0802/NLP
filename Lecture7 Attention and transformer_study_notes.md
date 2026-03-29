# Lecture 7 Attention and Transformer 學習筆記

> COMP7045 Natural Language Processing & Large Language Model — HKBU

---

## 概念：注意力機制 (Attention Mechanism)

### 解釋
喺傳統嘅神經機器翻譯 (NMT) 系統入面，encoder 會將成個輸入句子壓縮成**一個固定長度嘅向量**（即最後一個 hidden state），再交畀 decoder 去生成翻譯。但問題係，當句子好長嗰陣，一個向量根本裝唔晒成句嘅意思，信息就會流失。

**Attention Mechanism** 就係為咗解決呢個問題而提出嘅（Bahdanau et al., 2016）。核心思想：每次 decoder 生成一個詞語嗰陣，佢會**搜索 encoder 嘅所有 hidden states**，搵出邊啲位置嘅信息最相關，然後重點關注嗰啲位置。

優點：
- **唔使將成個輸入壓縮成 1 個向量**，所以唔會丟失信息
- **自適應選擇 (Adaptive Selection)**：模型識得自己決定每一步應該關注輸入嘅邊個部分
- 計算方式：將 decoder 當前 hidden state 同 encoder 所有 hidden states 做 score 計算，score 越高代表越相關

### 例子
假設你要將中文「我今日食咗蘋果」翻譯成英文。當 decoder 生成 "apple" 呢個詞嗰陣，attention 機制會令模型重點關注中文入面「蘋果」呢兩個字嘅 hidden states，而唔係平均噉睇成句。好似你做翻譯嗰陣，翻譯到某個詞語會自然噉望返原文對應嘅位置。

### 短答題
Q: 傳統 NMT 系統嘅 encoder 有咩樽頸問題？Attention Mechanism 點樣解決？
<details>
<summary>答案</summary>
傳統 NMT 系統將成個輸入句子壓縮成一個固定長度嘅向量（最後一個 hidden state），當句子好長嗰陣，單一向量無法承載所有語義信息，導致信息流失。Attention Mechanism 嘅解決方法係令 decoder 喺每一步都可以直接 attend to encoder 嘅所有 hidden states，根據相關性分配唔同嘅權重，噉就唔使靠單一向量嚟傳遞所有信息。
</details>

### 計算題
Q: 假設 encoder 產生 3 個 hidden states $h_1, h_2, h_3$，decoder 當前 hidden state 為 $s_t$。Attention score 計算為 $e_i = s_t^T h_i$。如果：

$$
s_t = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad h_1 = \begin{bmatrix} 2 \\ 1 \end{bmatrix}, \quad h_2 = \begin{bmatrix} 0 \\ 3 \end{bmatrix}, \quad h_3 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
$$

計算 attention scores $e_1, e_2, e_3$，然後用 softmax 計算 attention weights $\alpha_1, \alpha_2, \alpha_3$。

<details>
<summary>答案</summary>

計算 attention scores：

$$
e_1 = s_t^T h_1 = 1 \times 2 + 0 \times 1 = 2
$$

$$
e_2 = s_t^T h_2 = 1 \times 0 + 0 \times 3 = 0
$$

$$
e_3 = s_t^T h_3 = 1 \times 1 + 0 \times 1 = 1
$$

計算 softmax：

$$
\alpha_i = \frac{e^{e_i}}{\sum_j e^{e_j}} = \frac{e^{e_i}}{e^2 + e^0 + e^1}
$$

$$
e^2 \approx 7.389, \quad e^0 = 1, \quad e^1 \approx 2.718
$$

$$
\text{sum} = 7.389 + 1 + 2.718 = 11.107
$$

$$
\alpha_1 = \frac{7.389}{11.107} \approx 0.665, \quad \alpha_2 = \frac{1}{11.107} \approx 0.090, \quad \alpha_3 = \frac{2.718}{11.107} \approx 0.245
$$

結果顯示模型最關注 $h_1$（weight 最高 ≈ 0.665）。
</details>

---

## 概念：層次注意力 (Hierarchical Attention)

### 解釋
**Hierarchical Attention** 係一種多層次嘅 attention 架構，用於處理具有層次結構嘅文本，例如：**字 → 句子 → 文檔**。

核心概念：
- **Word Attention**：唔係所有詞語對句子嘅表示都同樣重要，word attention 會學識邊啲詞語更重要
- **Sentence Attention**：唔係所有句子對文檔分類都同樣有用，sentence attention 會獎勵嗰啲對正確分類有幫助嘅句子

應用場景包括文檔分類 (document classification)、假新聞檢測 (fake news detection)、claim verification 等。

### 例子
假設你要判斷一篇新聞係咪假新聞。篇文章有 5 段，每段有好多句子。

1. **Word Attention**：首先喺每句入面，搵出最關鍵嘅詞語（例如「震驚」、「獨家」等可能暗示假新聞嘅字眼），用佢哋嚟代表嗰句句子
2. **Sentence Attention**：然後喺所有句子入面，搵出最有判斷價值嘅句子（例如標題同第一段通常最重要），用佢哋嚟代表成篇文章

呢種方式比起直接用成篇文章嘅所有詞語更加有效率同準確。

### 短答題
Q: 喺 Hierarchical Attention 入面，Word Attention 同 Sentence Attention 各自嘅作用係咩？點解需要兩層 attention？
<details>
<summary>答案</summary>
Word Attention 嘅作用係識別句子入面邊啲詞語最重要，賦予佢哋更高嘅權重嚟構建句子表示。Sentence Attention 嘅作用係識別文檔入面邊啲句子對最終任務（如分類）最有幫助，賦予佢哋更高嘅權重嚟構建文檔表示。需要兩層 attention 係因為文檔有自然嘅層次結構（詞語 → 句子 → 文檔），唔同層次嘅信息重要性分佈唔一樣，用兩層 attention 可以分別喺兩個層次做自適應選擇。
</details>

### 計算題
Q: 假設一個句子有 4 個詞語，word attention weights 為 $\alpha = [0.1, 0.5, 0.3, 0.1]$，對應嘅詞向量分別為：

$$
v_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad v_2 = \begin{bmatrix} 0 \\ 2 \end{bmatrix}, \quad v_3 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad v_4 = \begin{bmatrix} 2 \\ 0 \end{bmatrix}
$$

計算句子表示 $s = \sum_i \alpha_i v_i$。

<details>
<summary>答案</summary>

$$
s = 0.1 \times \begin{bmatrix} 1 \\ 0 \end{bmatrix} + 0.5 \times \begin{bmatrix} 0 \\ 2 \end{bmatrix} + 0.3 \times \begin{bmatrix} 1 \\ 1 \end{bmatrix} + 0.1 \times \begin{bmatrix} 2 \\ 0 \end{bmatrix}
$$

$$
= \begin{bmatrix} 0.1 \\ 0 \end{bmatrix} + \begin{bmatrix} 0 \\ 1.0 \end{bmatrix} + \begin{bmatrix} 0.3 \\ 0.3 \end{bmatrix} + \begin{bmatrix} 0.2 \\ 0 \end{bmatrix}
$$

$$
s = \begin{bmatrix} 0.6 \\ 1.3 \end{bmatrix}
$$

可以見到，因為 $v_2$ 嘅 attention weight 最大 (0.5)，句子表示會偏向 $v_2$ 嘅方向。
</details>

---

## 概念：自然語言推理 (Natural Language Inference / NLI)

### 解釋
**NLI** 嘅任務係判斷兩個句子之間嘅邏輯關係。畀你一對句子：一個係**前提 (Premise)**，一個係**假設 (Hypothesis)**，然後要分類佢哋之間嘅關係：

- **Entails（蘊含）**：前提可以推導出假設
- **Contradicts（矛盾）**：前提同假設互相矛盾
- **Neutral（中立）**：前提同假設之間無明確嘅邏輯關係

喺 NLI 入面，attention 嘅應用有三種層次（Rocktäschel et al., 2015）：
- **A**：冇 attention
- **B**：attention 依賴於 hypothesis 嘅最後一個 hidden state
- **C**：word-by-word attention，最精細嘅方式

### 例子
前提：「如果你幫助有需要嘅人，上帝會獎勵你。」

- Hypothesis 1：「畀錢窮人會有好結果。」→ **Entails**（前提可以推導出呢個假設）
- Hypothesis 2：「畀錢窮人唔會有任何後果。」→ **Contradicts**（同前提矛盾）
- Hypothesis 3：「畀錢窮人會令你變成更好嘅人。」→ **Neutral**（前提冇講到呢一點）

### 短答題
Q: 喺 NLI 任務入面，word-by-word attention（Model C）比起只用 hypothesis 最後一個 hidden state 嘅 attention（Model B）有咩優勢？
<details>
<summary>答案</summary>
Model B 嘅 attention 只依賴 hypothesis 嘅最後一個 hidden state，即係用整個 hypothesis 嘅壓縮表示去同 premise 嘅各個位置計算相關性。但 Model C 嘅 word-by-word attention 會逐個詞語噉將 hypothesis 嘅每個位置同 premise 嘅每個位置做比較，噉可以捕捉到更加精細嘅詞語層面嘅對齊同推理關係，從而更準確噉判斷蘊含、矛盾或中立嘅關係。
</details>

### 計算題
Q: 一個 NLI 模型嘅最終 softmax 輸出為 $[0.7, 0.2, 0.1]$，分別對應 Entails、Contradicts、Neutral。如果真實標籤係 Entails（one-hot: $[1, 0, 0]$），計算 cross-entropy loss。

<details>
<summary>答案</summary>

Cross-entropy loss 公式：

$$
L = -\sum_{i} y_i \log(\hat{y}_i)
$$

因為真實標籤 $y = [1, 0, 0]$，只有第一項有值：

$$
L = -1 \times \log(0.7) - 0 \times \log(0.2) - 0 \times \log(0.1)
$$

$$
L = -\log(0.7) \approx 0.357
$$

</details>

---

## 概念：Transformer 架構 (Transformer Architecture)

### 解釋
**Transformer** 係一種完全基於 attention 嘅序列到序列 (sequence-to-sequence) 架構，由 Vaswani et al. 喺 2017 年提出（論文名：「Attention Is All You Need」）。佢完全拋棄咗 RNN 同 CNN，只用 attention 機制嚟處理序列。

Transformer 嘅核心組件：
1. **Encoder**：將輸入序列轉換成上下文豐富嘅表示 (contextually rich embeddings)
2. **Decoder**：根據 encoder 嘅輸出同已生成嘅部分序列，逐步生成目標序列
3. **Self-Attention**：令序列入面嘅每個位置都可以直接關注其他所有位置
4. **Multi-Head Attention**：用多個 attention heads 嚟捕捉唔同嘅語義關係
5. **Positional Encoding**：因為冇 recurrence，需要額外加入位置信息

### 例子
想像你要將 "I ate an apple" 翻譯成德文 "Ich habe einen Apfel gegessen"。

1. Encoder 接收 "I ate an apple"，經過多層 self-attention 同 feed-forward layers，為每個詞語生成包含上下文信息嘅表示
2. Decoder 接收已經生成嘅部分翻譯（例如 "Ich habe"），通過 masked self-attention 處理，再通過 cross-attention 連接返 encoder 嘅輸出
3. 最終預測下一個詞語 "einen"

成個過程就好似一個翻譯員，佢先完整理解原文（encoder），然後一個詞一個詞噉寫翻譯（decoder），每寫一個詞都會望返原文對應嘅部分（cross-attention）。

### 短答題
Q: Transformer 架構相比 RNN 嘅主要結構性區別係咩？佢點樣解決 RNN 無法並行計算嘅問題？
<details>
<summary>答案</summary>
Transformer 完全拋棄咗 recurrence（循環結構），改為用 self-attention 令序列入面嘅所有位置可以直接互相 attend。RNN 必須順序處理（第 $t$ 步要等第 $t-1$ 步完成），所以無法並行。但 Transformer 嘅 self-attention 可以同時計算所有位置之間嘅關係（因為係矩陣運算），所以可以高度並行化，大幅加快訓練速度。不過因為失去咗順序信息，Transformer 需要額外嘅 Positional Encoding 嚟告訴模型每個詞語嘅位置。
</details>

### 計算題
Q: 一個 Transformer encoder 有 6 層，每層包含 self-attention 同 feed-forward 兩個子層，每個子層後面有 Add & Norm。如果 self-attention 嘅參數量為 $4d^2$（包括 $W^Q, W^K, W^V, W^O$ 各 $d \times d$），feed-forward 嘅參數量為 $2 \times d \times d_{ff}$（兩個線性層），Layer Norm 嘅參數量為 $2d$（scale 同 shift 各 $d$ 個參數）。假設 $d = 512$，$d_{ff} = 2048$，計算一層 encoder 嘅總參數量。

<details>
<summary>答案</summary>

一層 encoder 包含：
1. Self-Attention 參數： $4d^2 = 4 \times 512^2 = 4 \times 262144 = 1{,}048{,}576$
2. Feed-Forward 參數： $2 \times d \times d_{ff} = 2 \times 512 \times 2048 = 2{,}097{,}152$
3. Layer Norm（兩個）： $2 \times 2d = 2 \times 2 \times 512 = 2{,}048$

$$
\text{Total} = 1{,}048{,}576 + 2{,}097{,}152 + 2{,}048 = 3{,}147{,}776
$$

即大約 **3.15M** 參數（每層）。6 層合共約 18.9M（唔計 embedding 同輸出層）。
</details>

---

## 概念：位置編碼 (Positional Encoding)

### 解釋
因為 Transformer 冇 recurrence 結構，模型本身唔知道每個詞語喺句子入面嘅位置。**Positional Encoding** 就係用嚟將位置信息注入到模型入面嘅方法。

Transformer 用正弦同餘弦函數嚟生成位置編碼：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

其中：
- $pos$：詞語喺句子中嘅位置
- $i \in [0, \ldots, d_{model}/2]$：向量嘅第幾個維度
- $d_{model}$：模型嘅維度（通常 512）

位置編碼會**直接加到 word embedding 上面**，令模型可以同時知道「呢個詞語係咩」同「佢喺句子嘅邊個位置」。

### 例子
想像一個 4 維嘅簡化例子（$d_{model} = 4$），位置 0 同位置 1 嘅 encoding：

- 位置 0：$[\sin(0), \cos(0), \sin(0), \cos(0)] = [0, 1, 0, 1]$
- 位置 1：$[\sin(1), \cos(1), \sin(0.01), \cos(0.01)] \approx [0.841, 0.540, 0.01, 1.0]$

可以見到唔同位置嘅編碼係唔同嘅，模型就可以從中學識分辨位置。用正弦/餘弦嘅好處係佢係**確定性嘅**（唔使學習），而且理論上可以推廣到比訓練時更長嘅序列。

### 短答題
Q: 點解 Transformer 需要 Positional Encoding？如果冇加 positional encoding 會有咩後果？
<details>
<summary>答案</summary>
Transformer 用 self-attention 處理序列，attention 機制本身係 permutation-invariant（即調換輸入順序，輸出唔會變），所以模型完全唔知道詞語嘅先後順序。如果冇加 positional encoding，模型會將 "dog bites man" 同 "man bites dog" 當成一樣嘅輸入，無法區分順序信息，導致嚴重嘅語義錯誤。Positional encoding 將位置信息直接加入 word embedding 入面，令模型可以感知序列順序。
</details>

### 計算題
Q: 用 Transformer 嘅 positional encoding 公式，假設 $d_{model} = 4$，計算位置 $pos = 2$、維度 $i = 0$ 同 $i = 1$ 嘅 positional encoding 值（即 4 維向量嘅全部分量）。

<details>
<summary>答案</summary>

對於 $pos = 2$, $d_{model} = 4$：

維度 0（$2i = 0$，即 $i = 0$）：

$$
PE_{(2,0)} = \sin\left(\frac{2}{10000^{0/4}}\right) = \sin\left(\frac{2}{1}\right) = \sin(2) \approx 0.909
$$

維度 1（$2i+1 = 1$，即 $i = 0$）：

$$
PE_{(2,1)} = \cos\left(\frac{2}{10000^{0/4}}\right) = \cos(2) \approx -0.416
$$

維度 2（$2i = 2$，即 $i = 1$）：

$$
PE_{(2,2)} = \sin\left(\frac{2}{10000^{2/4}}\right) = \sin\left(\frac{2}{100}\right) = \sin(0.02) \approx 0.020
$$

維度 3（$2i+1 = 3$，即 $i = 1$）：

$$
PE_{(2,3)} = \cos\left(\frac{2}{10000^{2/4}}\right) = \cos(0.02) \approx 1.000
$$

所以位置 2 嘅 encoding 為 $[0.909, -0.416, 0.020, 1.000]$。
</details>

---

## 概念：自注意力 (Self-Attention)

### 解釋
**Self-Attention** 係 Transformer 嘅核心機制。佢令序列入面嘅每個詞語可以直接「關注」序列中嘅其他所有詞語，從而捕捉詞語之間嘅依賴關係。

運作方式：對於每個輸入嘅 embedding $h_j$，通過三個線性變換生成三個向量：
- **Query ($q_j$)**：「我想搜索咩信息？」— $q_j = W^Q h_j$
- **Key ($k_j$)**：「我有咩信息可以畀人搵？」— $k_j = W^K h_j$
- **Value ($v_j$)**：「我實際嘅內容係咩？」— $v_j = W^V h_j$

$W^Q, W^K, W^V$ 係可學習嘅參數矩陣。

Attention 計算公式：

$$
Z = \text{softmax}\left(\frac{QK^T}{\sqrt{d_{model}}}\right) V^T
$$

除以 $\sqrt{d_{model}}$ 係為咗防止 dot product 嘅值太大，令 softmax 嘅梯度唔會太細。

### 例子
考慮句子 "The animal didn't cross the street because **it** was too tired."

Self-attention 可以幫模型理解 "it" 指嘅係 "animal" 而唔係 "street"。當模型處理 "it" 呢個位置嗰陣：
- "it" 嘅 query 會同所有其他詞語嘅 key 做比較
- "animal" 嘅 key 會同 "it" 嘅 query 產生高 score（因為語義上相關）
- 所以 "it" 嘅表示會融入更多 "animal" 嘅信息

如果句子係 "...because it was **congested**"，噉 "it" 就會 attend 到 "street"，因為街道先會塞車。

### 短答題
Q: 喺 self-attention 入面，Query、Key、Value 三個向量各自嘅角色係咩？點解需要分開三個唔同嘅向量，而唔係直接用原始 embedding？
<details>
<summary>答案</summary>
Query 代表「搜索信息嘅需求」，Key 代表「可以畀人搵到嘅標識」，Value 代表「實際嘅內容細節」。需要分開三個向量係因為同一個詞語喺唔同角色下需要唔同嘅表示：作為「搜索者」（query）同作為「被搜索者」（key）嘅需求唔一樣，而實際提供嘅信息（value）又可以更加細緻。用唔同嘅線性變換矩陣 $W^Q, W^K, W^V$ 可以令模型學到呢啲唔同嘅投射，比直接用原始 embedding 更加靈活。
</details>

### 計算題
Q: 假設有一個 2 詞序列，embedding 維度 $d = 2$。輸入矩陣為：

$$
H = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

（第一行係詞語 1 嘅 embedding，第二行係詞語 2 嘅 embedding）

線性變換矩陣：

$$
W^Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad W^K = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad W^V = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}
$$

計算 $Q$、$K$，同 attention score 矩陣 $\frac{QK^T}{\sqrt{d}}$。

<details>
<summary>答案</summary>

$$
Q = H \cdot W^Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

$$
K = H \cdot W^K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
$$

$$
QK^T = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
$$

除以 $\sqrt{d} = \sqrt{2} \approx 1.414$：

$$
\frac{QK^T}{\sqrt{d}} = \begin{bmatrix} 0 & 0.707 \\ 0.707 & 0 \end{bmatrix}
$$

呢個結果顯示詞語 1 更 attend to 詞語 2（score = 0.707），詞語 2 更 attend to 詞語 1（score = 0.707），兩者對自己嘅 attention score 為 0。
</details>

---

## 概念：多頭注意力 (Multi-Head Attention)

### 解釋
**Multi-Head Attention** 就係同時運行多個 self-attention（每個叫做一個 "head"），每個 head 有自己獨立嘅參數矩陣 $(W^Q_i, W^K_i, W^V_i)$。

動機（同 CNN 類似）：
- CNN 用多個 filter/kernel 去學習唔同嘅特徵
- Multi-Head Attention 用多個 attention head 去捕捉唔同嘅語義關係同上下文信息

計算步驟：
1. 每個 head $i$ 計算自己嘅 $Q_i, K_i, V_i$，得到 $Z_i$
2. 將所有 head 嘅輸出 $[Z_1, Z_2, \ldots, Z_h]$ concatenate 埋
3. 通過一個線性變換 $W^O$ 得到最終輸出 $Z$

### 例子
處理 "The animal didn't cross the street because it was too tired" 嗰陣：

- **Head 1** 可能學到 "it" 同 "was" 之間嘅強關聯（語法依賴）
- **Head 2** 可能學到 "it" 同 "animal" 之間嘅強關聯（指代關係）

如果只有 single-head attention，模型只能學到一種 attention pattern，可能會漏咗某啲重要嘅關係。Multi-Head 令模型可以同時捕捉多種唔同嘅語義同語法關係。

### 短答題
Q: 點解 Multi-Head Attention 好過 Single-Head Attention？同 CNN 嘅 multiple filters 有咩類比關係？
<details>
<summary>答案</summary>
Single-Head Attention 只有一組 $W^Q, W^K, W^V$，只能學到一種 attention pattern。Multi-Head Attention 有多組參數，每個 head 可以學到唔同嘅語義關係（例如一個 head 學語法依賴，另一個學指代關係）。呢個概念同 CNN 嘅 multiple filters 類似：CNN 每個 filter 學到唔同嘅特徵（邊緣、紋理、形狀等），同樣 Multi-Head Attention 每個 head 學到唔同嘅 attention pattern，最後 concatenate 合併就可以得到更加豐富嘅表示。
</details>

### 計算題
Q: 一個 Multi-Head Attention 有 $h = 8$ 個 heads，$d_{model} = 512$。每個 head 嘅 $W^Q_i, W^K_i, W^V_i$ 嘅維度各為 $d_{model} \times d_k$，其中 $d_k = d_{model} / h$。計算每個 head 嘅 $d_k$ 值，同所有 heads 合計嘅 $W^Q, W^K, W^V$ 參數總量。

<details>
<summary>答案</summary>

$$
d_k = \frac{d_{model}}{h} = \frac{512}{8} = 64
$$

每個 head 有 3 個矩陣（$W^Q_i, W^K_i, W^V_i$），每個大細為 $512 \times 64 = 32{,}768$ 個參數。

一個 head 嘅參數量 $= 3 \times 32{,}768 = 98{,}304$

8 個 heads 合計 $= 8 \times 98{,}304 = 786{,}432$

再加上 output projection $W^O$ 嘅維度為 $(h \times d_k) \times d_{model} = 512 \times 512 = 262{,}144$

$$
\text{MHA 總參數量} = 786{,}432 + 262{,}144 = 1{,}048{,}576 = 4d_{model}^2
$$

</details>

---

## 概念：Add & Norm（殘差連接與層歸一化）

### 解釋
Transformer 嘅每個子層（sub-layer）後面都有 **Add & Norm** 操作，包含兩個部分：

1. **Add（殘差連接 / Residual Connection）**：將子層嘅輸入直接加到子層嘅輸出上
   - 公式：$\text{output} = \text{sublayer}(x) + x$
   - 作用：避免梯度消失，令深層網絡更容易訓練
   
2. **Norm（層歸一化 / Layer Normalization）**：將結果歸一化到均值 0、標準差 1
   - 作用：穩定訓練過程、有正則化效果

### 例子
好似你搭一座好高嘅大樓。如果每一層嘅訊號要經過好多層先到頂，中途可能會消失（梯度消失）。殘差連接就好似每一層都加裝咗一條直通電梯——即使正常樓梯嘅訊號弱咗，直通電梯都可以將原始訊號直接送上去。Layer Normalization 就好似每一層都有一個「品質控制站」，確保訊號嘅大細同分佈保持穩定，唔會忽大忽細。

### 短答題
Q: 殘差連接 (Residual Connection) 點解可以幫助訓練更深嘅網絡？
<details>
<summary>答案</summary>
殘差連接令梯度可以透過「捷徑」直接從後面嘅層傳回前面嘅層，唔使經過中間所有嘅非線性變換。即使中間某啲層嘅梯度好細，殘差連接嘅梯度（恆等映射嘅梯度為 1）都可以保證信息同梯度嘅流動，避免梯度消失。所以加咗殘差連接之後，可以訓練到更深嘅網絡而唔會出現訓練困難嘅問題。
</details>

### 計算題
Q: 假設某個子層嘅輸入為 $x = [2, -1, 0, 3]$，子層嘅輸出為 $f(x) = [0.5, 0.3, -0.2, 0.1]$。

(a) 計算 Add（殘差連接）之後嘅結果
(b) 再計算 Layer Norm 之後嘅結果（歸一化到均值 0、標準差 1）

<details>
<summary>答案</summary>

**(a) Add：**

$$
\text{Add}(x) = x + f(x) = [2 + 0.5, -1 + 0.3, 0 - 0.2, 3 + 0.1] = [2.5, -0.7, -0.2, 3.1]
$$

**(b) Layer Norm：**

均值：

$$
\mu = \frac{2.5 + (-0.7) + (-0.2) + 3.1}{4} = \frac{4.7}{4} = 1.175
$$

方差：

$$
\sigma^2 = \frac{(2.5-1.175)^2 + (-0.7-1.175)^2 + (-0.2-1.175)^2 + (3.1-1.175)^2}{4}
$$

$$
= \frac{1.755625 + 3.515625 + 1.890625 + 3.705625}{4} = \frac{10.8675}{4} = 2.716875
$$

$$
\sigma = \sqrt{2.716875} \approx 1.6484
$$

歸一化：

$$
\text{LN} = \frac{\text{Add}(x) - \mu}{\sigma} = \left[\frac{2.5-1.175}{1.6484}, \frac{-0.7-1.175}{1.6484}, \frac{-0.2-1.175}{1.6484}, \frac{3.1-1.175}{1.6484}\right]
$$

$$
\approx [0.804, -1.137, -0.834, 1.168]
$$

可以驗證均值 $\approx 0$，標準差 $\approx 1$。
</details>

---

## 概念：前饋網絡 (Feed-Forward Network / FFN)

### 解釋
喺 Transformer 嘅每一層入面，self-attention 之後會接一個 **Position-wise Feed-Forward Network**。佢對每個位置獨立咁做兩個線性變換，中間加一個 ReLU 激活函數：

$$
\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 \cdot x + b_1) + b_2
$$

作用：
- 引入**非線性 (non-linearity)**
- 令模型可以學到更加複雜嘅關係
- 將 attention 嘅輸出做進一步嘅轉換

通常 FFN 嘅中間維度 $d_{ff}$ 比 $d_{model}$ 大（例如 $d_{model} = 512$，$d_{ff} = 2048$），令模型有更大嘅容量去學習。

### 例子
Self-attention 令每個詞語嘅表示融合咗上下文信息，但呢啲表示仲係線性組合。FFN 就好似一個「深度思考」嘅步驟——將 attention 嘅結果做非線性轉換，令模型可以學到更加抽象同複雜嘅特徵。好似你睇完一段文字（attention 收集信息），然後要諗一諗消化吓（FFN 做非線性轉換），先得出更深層嘅理解。

### 短答題
Q: 點解 Transformer 入面嘅 FFN 通常將中間維度 $d_{ff}$ 設得比 $d_{model}$ 大好多（例如 4 倍）？
<details>
<summary>答案</summary>
將中間維度設得更大可以增加模型嘅表示能力（capacity）。FFN 先將輸入投射到更高維度嘅空間（$d_{model} \to d_{ff}$），喺高維空間做非線性變換，然後再投射返較低維度（$d_{ff} \to d_{model}$）。呢種「先擴展再壓縮」嘅設計令模型可以喺高維空間學到更加豐富同複雜嘅特徵，同時保持輸出維度一致，方便堆疊多層。
</details>

### 計算題
Q: 一個 FFN 嘅 $W_1$ 維度為 $512 \times 2048$，$W_2$ 維度為 $2048 \times 512$。如果輸入 $x = [1, 0, -1, 0, \ldots]$（512 維），假設 $b_1 = 0, b_2 = 0$，$W_1$ 嘅第一行為 $[0.5, 0.5, 0.5, \ldots]$（512 個 0.5）。計算 $W_1 x$ 嘅第一個分量，然後再經過 ReLU。

<details>
<summary>答案</summary>

$W_1 x$ 嘅第一個分量：

$$
(W_1 x)_1 = \sum_{j=1}^{512} (W_1)_{1j} \cdot x_j = 0.5 \times 1 + 0.5 \times 0 + 0.5 \times (-1) + 0.5 \times 0 + \ldots
$$

假設 $x$ 嘅其他分量都係 0：

$$
(W_1 x)_1 = 0.5 \times 1 + 0.5 \times 0 + 0.5 \times (-1) = 0.5 - 0.5 = 0
$$

經過 ReLU：

$$
\text{ReLU}(0) = \max(0, 0) = 0
$$

</details>

---

## 概念：Encoder 堆疊 (Encoder Stack)

### 解釋
Transformer 嘅 Encoder 唔係得一層，而係由 **N 個 encoder 層堆疊** 而成（原始論文用 $N = 6$）。

每一層 encoder 包含：
1. Multi-Head Self-Attention
2. Add & Norm
3. Feed-Forward Network
4. Add & Norm

工作流程：
- 第一層 encoder 接收 **word embeddings + positional encodings** 作為輸入
- 之後每一層接收**上一層嘅輸出**作為輸入
- 最後一層嘅輸出就係 encoder 嘅最終表示，會傳畀 decoder 做 cross-attention

堆疊多層嘅好處係令模型可以學到越嚟越抽象嘅表示：低層可能學到語法關係，高層可能學到語義關係。

### 例子
好似一張相經過多個 filter：
- 第一層 encoder 可能學到 "I" 同 "ate" 嘅基本語法關係
- 第二層可能學到 "ate an apple" 係一個完整嘅動作短語
- 更高層可能理解到成句話描述嘅係一個「進食行為」

每一層都喺上一層嘅基礎上做更加深入嘅理解。

### 短答題
Q: 為什麼 Transformer Encoder 要堆疊多層？第一層同最後一層學到嘅表示有咩分別？
<details>
<summary>答案</summary>
堆疊多層可以令模型逐層學到越嚟越抽象同高層次嘅表示。低層通常學到表面嘅特徵，例如詞語之間嘅語法依賴關係（如主語-動詞一致）；高層通常學到更加語義層面嘅信息，例如短語結構、語義角色、甚至篇章層面嘅關係。每一層嘅 self-attention 都會喺上一層嘅基礎上做進一步嘅信息整合，所以更多層可以捕捉到更加複雜嘅語言現象。
</details>

### 計算題
Q: 假設 encoder 有 $N = 6$ 層，輸入序列長度為 $L = 50$，$d_{model} = 512$。每一層 self-attention 嘅計算複雜度為 $O(L^2 \cdot d)$。計算 6 層 encoder 嘅 self-attention 總計算量（以 $L$, $d$ 表示），然後代入數值。

<details>
<summary>答案</summary>

每層 self-attention 嘅計算複雜度為 $O(L^2 \cdot d)$（因為需要計算 $L \times L$ 嘅 attention matrix，每個元素涉及 $d$ 維 dot product）。

6 層合計：

$$
6 \times O(L^2 \cdot d) = O(6 L^2 d)
$$

代入數值：

$$
6 \times 50^2 \times 512 = 6 \times 2500 \times 512 = 7{,}680{,}000
$$

即約 **7.68M** 次乘法運算（只計 self-attention 部分）。
</details>

---

## 概念：Teacher Forcing

### 解釋
**Teacher Forcing** 係一種訓練 decoder 嘅策略。喺訓練嗰陣，decoder 嘅輸入唔係用佢自己上一步嘅預測結果，而係用**真實嘅目標序列（ground truth）**作為輸入。

原因：
- 如果用 decoder 自己嘅預測作為下一步嘅輸入，一旦某一步預測錯咗，錯誤會**累積 (accumulation of errors)**，令後面嘅預測越嚟越差
- 靠模型自己糾正呢啲錯誤需要好長嘅訓練時間

所以 Teacher Forcing 相當於「老師」一直畀正確答案，令模型喺訓練時可以更快噉學到正確嘅映射。

### 例子
翻譯 "I ate an apple" → "Ich habe einen Apfel gegessen"。

**冇 Teacher Forcing：**
1. 模型預測第一個詞 → "Ich"（正確）
2. 用 "Ich" 作輸入，預測第二個詞 → "einen"（錯咗，應該係 "habe"）
3. 用 "einen" 作輸入，後面全部都偏晒 → 錯誤累積

**有 Teacher Forcing：**
1. 畀模型 "\<sos\>"，預測 → "Ich"
2. 畀模型 "\<sos\> Ich"（真實），預測 → "habe"
3. 畀模型 "\<sos\> Ich habe"（真實），預測 → "einen"
4. 每一步都用正確嘅上文，唔會累積錯誤

### 短答題
Q: Teacher Forcing 喺訓練時有咩好處？佢有冇潛在嘅問題？
<details>
<summary>答案</summary>
好處：避免錯誤累積（一步錯步步錯），加速訓練收斂，因為每一步嘅輸入都係正確嘅，模型可以更專注於學習每個位置嘅預測。潛在問題：**exposure bias**——訓練時模型永遠見到正確嘅上文，但推理（inference）時必須用自己嘅預測作為下一步輸入。如果推理時某一步預測錯咗，模型可能唔識處理呢種情況，因為訓練時從未見過錯誤嘅上文。
</details>

### 計算題
Q: 假設一個 decoder 冇用 Teacher Forcing，每步嘅預測準確率為 $p = 0.9$。如果要生成長度為 10 嘅序列，全部正確嘅概率係幾多？如果用 Teacher Forcing 訓練，每步嘅 loss 獨立計算，平均每步嘅 cross-entropy loss 為 0.3，10 步嘅總 loss 係幾多？

<details>
<summary>答案</summary>

**冇 Teacher Forcing：**

全部 10 步都正確嘅概率（假設每步獨立）：

$$
P(\text{all correct}) = 0.9^{10} \approx 0.349
$$

即只有約 **34.9%** 嘅概率全部生成正確。而且實際上，錯誤會累積，真實嘅概率會更低。

**有 Teacher Forcing：**

因為每步嘅 loss 獨立計算：

$$
\text{Total Loss} = 10 \times 0.3 = 3.0
$$

Teacher Forcing 嘅好處係每步都有正確嘅上文，所以 loss 可以直接相加，唔受之前預測錯誤嘅影響。
</details>

---

## 概念：遮蔽多頭注意力 (Masked Multi-Head Attention)

### 解釋
喺 Decoder 入面，self-attention 需要加 **mask** 嚟確保生成第 $t$ 個詞語嗰陣，**只能 attend to 第 1 到第 $t-1$ 個位置**（即之前已經生成嘅詞語），唔能夠偷睇未來嘅詞語。

實現方式：
- 構造一個 **mask matrix $M$**，上三角部分填 $-\infty$，下三角同對角線填 0
- 將 mask 加到 attention scores 上面：$Z' = \text{softmax}(QK^T + M) \cdot V^T$
- 因為 $-\infty$ 經過 softmax 之後會變成 0，所以未來位置嘅 attention weight 會變成 0

呢個同普通 self-attention 嘅唯一區別就係多咗 mask：
- 普通 Self-Attention：$Z = \text{softmax}(QK^T) \cdot V^T$
- Masked Self-Attention：$Z' = \text{softmax}(QK^T + M) \cdot V^T$

### 例子
翻譯生成 "Ich habe einen Apfel gegessen" 嗰陣：

- 生成 "Ich" 時：只能睇 \<sos\>
- 生成 "habe" 時：只能睇 \<sos\>, Ich
- 生成 "einen" 時：只能睇 \<sos\>, Ich, habe
- ⋯以此類推

Mask matrix（4×4 例子）：

$$
M = \begin{bmatrix} 0 & -\infty & -\infty & -\infty \\ 0 & 0 & -\infty & -\infty \\ 0 & 0 & 0 & -\infty \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

### 短答題
Q: 點解 Decoder 需要用 Masked Multi-Head Attention？如果唔用 mask 會有咩問題？
<details>
<summary>答案</summary>
Decoder 嘅任務係逐步生成序列，每一步只應該依賴之前已經生成嘅詞語。如果唔用 mask，self-attention 會令模型「偷睇」到未來嘅詞語（因為訓練時用 Teacher Forcing，整個目標序列都係已知嘅），噉模型就直接抄答案，唔使真正學習預測，導致推理時完全無法正常工作。Mask 確保咗模型喺訓練時嘅行為同推理時一致：每一步只能用到之前嘅信息。
</details>

### 計算題
Q: 假設 decoder 有 3 個位置，未加 mask 嘅 attention scores 為：

$$
QK^T = \begin{bmatrix} 2 & 1 & 3 \\ 0 & 2 & 1 \\ 1 & 0 & 2 \end{bmatrix}
$$

(a) 寫出 mask matrix $M$
(b) 計算 $QK^T + M$
(c) 對第二行 $[0, 2, -\infty]$ 做 softmax

<details>
<summary>答案</summary>

**(a) Mask matrix：**

$$
M = \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix}
$$

**(b) $QK^T + M$：**

$$
\begin{bmatrix} 2 & -\infty & -\infty \\ 0 & 2 & -\infty \\ 1 & 0 & 2 \end{bmatrix}
$$

**(c) 第二行 softmax：**

$e^{-\infty} = 0$，所以：

$$
\text{softmax}([0, 2, -\infty]) = \left[\frac{e^0}{e^0 + e^2}, \frac{e^2}{e^0 + e^2}, \frac{0}{e^0 + e^2}\right]
$$

$$
= \left[\frac{1}{1 + 7.389}, \frac{7.389}{1 + 7.389}, 0\right] = [0.119, 0.881, 0]
$$

可以見到位置 3 嘅 weight 變成 0，模型無法 attend to 未來嘅位置。
</details>

---

## 概念：編碼器-解碼器注意力 / 交叉注意力 (Encoder-Decoder Attention / Cross Attention)

### 解釋
**Cross Attention** 係連接 Encoder 同 Decoder 嘅橋樑。佢令 Decoder 可以 attend to Encoder 嘅輸出，從而「望返」輸入句子嘅信息。

同 Self-Attention 嘅關鍵區別：
- **Self-Attention**：Q、K、V 全部嚟自同一個序列
- **Cross-Attention**：**Q** 嚟自 **Decoder**，**K 同 V** 嚟自 **Encoder**

公式：
- $Q_2 = W^{Q_2} S$（$S$ 係 decoder 嘅表示）
- $K_2 = W^{K_2} E$（$E$ 係 encoder 嘅輸出）
- $V_2 = W^{V_2} E$

$$
Z'' = \text{softmax}(Q_2^T K_2) \cdot V_2^T
$$

### 例子
翻譯 "I ate an apple" → "Ich habe einen Apfel gegessen"。

當 decoder 要生成 "Apfel"（蘋果）嗰陣：
- Decoder 嘅 query 會問：「而家需要咩信息？」
- 呢個 query 會同 encoder 所有位置嘅 keys 做比較
- "apple" 嘅 key 會同呢個 query 產生最高嘅 score
- 所以 decoder 會重點關注 encoder 入面 "apple" 嘅信息（value），從而正確生成 "Apfel"

### 短答題
Q: Cross Attention 同 Self-Attention 嘅 Q、K、V 來源有咩分別？點解 Cross Attention 嘅 K 同 V 要嚟自 Encoder 而唔係 Decoder？
<details>
<summary>答案</summary>
Self-Attention 嘅 Q、K、V 全部嚟自同一個序列（encoder self-attention 全部嚟自 encoder 輸入，decoder masked self-attention 全部嚟自 decoder 輸入）。Cross Attention 嘅 Q 嚟自 Decoder，K 同 V 嚟自 Encoder。K 同 V 要嚟自 Encoder 係因為 decoder 需要從輸入序列（encoder 嘅輸出）入面搵到相關嘅信息——Q 代表 decoder 嘅「查詢需求」，而 K 同 V 代表 encoder 入面可以提供嘅信息。呢種設計令 decoder 可以根據自己嘅狀態去動態選擇 encoder 入面最相關嘅信息。
</details>

### 計算題
Q: Encoder 嘅輸出 $E$ 有 3 個位置（輸入句子有 3 個詞），Decoder 當前有 2 個位置。$d_{model} = 2$。假設：

$$
E = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \quad S = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}
$$

$W^{Q_2} = W^{K_2} = W^{V_2} = I$（單位矩陣，為簡化計算）。

計算 cross-attention 嘅 score matrix $Q_2 K_2^T$。

<details>
<summary>答案</summary>

$Q_2 = S \cdot I = S$，$K_2 = E \cdot I = E$

$$
Q_2 K_2^T = S \cdot E^T = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix}
$$

$$
= \begin{bmatrix} 1 \times 1 + 1 \times 0 & 1 \times 0 + 1 \times 1 & 1 \times 1 + 1 \times 1 \\ 0 \times 1 + 1 \times 0 & 0 \times 0 + 1 \times 1 & 0 \times 1 + 1 \times 1 \end{bmatrix}
$$

$$
= \begin{bmatrix} 1 & 1 & 2 \\ 0 & 1 & 1 \end{bmatrix}
$$

Decoder 嘅第 1 個位置最 attend to Encoder 嘅第 3 個位置（score = 2），因為 $[1,1]$ 同 $[1,1]$ 最 match。
</details>

---

## 概念：Decoder 堆疊同輸出層 (Decoder Stack & Output Layer)

### 解釋
同 Encoder 一樣，Decoder 都係由 **N 個 decoder 層堆疊** 而成。每一層包含：
1. **Masked Multi-Head Self-Attention** + Add & Norm
2. **Encoder-Decoder Attention (Cross Attention)** + Add & Norm
3. **Feed-Forward Network** + Add & Norm

最後一層 Decoder 嘅輸出會經過：
1. **Linear Layer**：將 decoder 輸出投射到詞彙表大細嘅維度（$d_{model} \to V$）
   - 呢個 linear layer 嘅 weights 通常同 input embedding matrix **共享（tied）**
2. **Softmax**：將 logits 轉換成概率分佈，預測下一個詞語

輸出維度：$V \times T_d$，其中 $V$ 係詞彙表大細，$T_d$ 係最大預測長度。

### 例子
Decoder 最後嘅輸出好似一個「投票系統」：
- Linear layer 計算每個候選詞語嘅分數（logits）
- Softmax 將分數轉換成概率
- 概率最高嘅詞語就係預測結果

例如預測下一個德文詞語時，softmax 輸出可能係：
- "Apfel": 0.85, "Banane": 0.05, "Kuchen": 0.03, ...
- 模型會揀概率最高嘅 "Apfel"

### 短答題
Q: 點解 Decoder 嘅 linear layer 嘅 weights 經常同 input embedding matrix 共享（weight tying）？有咩好處？
<details>
<summary>答案</summary>
Weight tying 嘅好處有兩個：(1) 減少參數量——embedding matrix 本身好大（$V \times d_{model}$，$V$ 可以係幾萬到幾十萬），共享 weights 可以節省一倍嘅參數；(2) 語義一致性——input embedding 學到嘅詞語表示同 output projection 用嘅表示係同一套，噉可以令模型嘅輸入同輸出空間保持一致，通常可以改善性能同加快收斂。
</details>

### 計算題
Q: Decoder 嘅最終輸出 logits 為 $z = [2.0, 1.0, 0.5, -1.0]$，對應詞彙表中 4 個詞語。計算 softmax 概率分佈，並搵出最大概率嘅詞語索引。

<details>
<summary>答案</summary>

$$
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

$$
e^{2.0} \approx 7.389, \quad e^{1.0} \approx 2.718, \quad e^{0.5} \approx 1.649, \quad e^{-1.0} \approx 0.368
$$

$$
\text{sum} = 7.389 + 2.718 + 1.649 + 0.368 = 12.124
$$

$$
p = \left[\frac{7.389}{12.124}, \frac{2.718}{12.124}, \frac{1.649}{12.124}, \frac{0.368}{12.124}\right] \approx [0.609, 0.224, 0.136, 0.030]
$$

最大概率嘅詞語索引係 **0**（概率 ≈ 0.609）。
</details>

---

## 概念：點解要用 Pretraining + Transformers？(Why Pretraining + Transformers?)

### 解釋
一個常見嘅問題：**點解 Transformer 會成為主流架構？** 其實唔係因為以下原因：

1. **唔係因為效率**：相同參數量下，Transformer 實際上比 LSTM 更慢
2. **唔係因為翻譯表現更好**：RNN 同 CNN 喺機器翻譯上都可以做到同樣好
3. **唔係因為只用 attention**：呢個本身唔係優勢
4. **唔係因為 contextualized word embeddings**：RNN 都可以學到上下文化嘅詞嵌入

真正嘅原因係 **Scalability（可擴展性）**：
- **Capacity（容量）**：模型有足夠嘅表達能力
- **Optimization（優化）**：可以喺巨大嘅表達空間入面搵到更好嘅解
- **Generalization（泛化）**：更好嘅解可以泛化到測試數據
- Transformer 嘅 scalability 比 RNN/CNN 好好多——當模型參數增加到幾十億甚至幾千億時，Transformer 嘅表現會持續提升

### 例子
好似起建築：RNN 就好似用磚頭一塊塊疊——可以起到一定高度，但越高越唔穩定（梯度問題、難以並行訓練）。Transformer 就好似用鋼結構——雖然單層可能唔一定比磚頭好，但佢可以擴展到好高好高嘅摩天大廈（GPT-3 有 175B 參數，GPT-4 更多），而且結構依然穩固。呢種「越大越好」嘅 scalability 先係 Transformer 統治 NLP 嘅真正原因。

### 短答題
Q: 列出 Transformer 相比 RNN 嘅四個真正優勢（capacity、optimization、generalization、scalability），並解釋點解 scalability 係最重要嘅。
<details>
<summary>答案</summary>
四個真正優勢：(1) **Capacity**：Transformer 有足夠嘅表達能力去建模複雜嘅語言現象；(2) **Optimization**：Transformer 嘅結構令優化器可以更有效噉搵到好嘅解（因為避免咗 vanishing gradients 等問題）；(3) **Generalization**：搵到嘅更好嘅解可以泛化到未見過嘅數據；(4) **Scalability**：Transformer 喺增加參數量時表現會持續提升。Scalability 係最重要嘅因為 modern NLP 嘅成功主要係靠 scale（更多數據 + 更大模型），而 Transformer 係唯一可以 scale 到百億以上參數而性能持續提升嘅架構，RNN/CNN 做唔到呢一點。
</details>

### 計算題
Q: 假設 RNN 同 Transformer 嘅性能同參數量嘅關係分別為：
- RNN: $\text{Performance} = 10 \times \log_{10}(P)$（$P$ 為參數量，單位百萬）
- Transformer: $\text{Performance} = 15 \times \log_{10}(P)$

當參數量從 100M 增加到 10B 時，兩者嘅性能增幅分別係幾多？

<details>
<summary>答案</summary>

**RNN：**

$$
\Delta_{\text{RNN}} = 10 \times \log_{10}(10000) - 10 \times \log_{10}(100) = 10 \times 4 - 10 \times 2 = 40 - 20 = 20
$$

（100M = 100，10B = 10000，以百萬為單位）

**Transformer：**

$$
\Delta_{\text{Transformer}} = 15 \times \log_{10}(10000) - 15 \times \log_{10}(100) = 15 \times 4 - 15 \times 2 = 60 - 30 = 30
$$

Transformer 嘅性能增幅（30）比 RNN（20）高 **50%**，呢個就體現咗 Transformer 更好嘅 scalability。
</details>

---

## 概念總結表

| # | 概念 | 一句解釋 |
|---|------|----------|
| 1 | 注意力機制 (Attention Mechanism) | 令 decoder 可以動態關注 encoder 唔同位置嘅信息，解決固定長度向量嘅信息樽頸 |
| 2 | 層次注意力 (Hierarchical Attention) | 多層次 attention 架構，分別喺詞語層同句子層做自適應選擇 |
| 3 | 自然語言推理 (NLI) | 判斷兩個句子之間嘅邏輯關係（蘊含、矛盾、中立），attention 可以增強推理能力 |
| 4 | Transformer 架構 (Transformer) | 完全基於 attention 嘅 seq2seq 架構，由 encoder-decoder 組成，拋棄 RNN 同 CNN |
| 5 | 位置編碼 (Positional Encoding) | 用正弦/餘弦函數將位置信息注入模型，彌補 Transformer 缺乏 recurrence 嘅問題 |
| 6 | 自注意力 (Self-Attention) | 用 Q、K、V 三個向量令序列入面嘅每個位置可以直接 attend to 所有其他位置 |
| 7 | 多頭注意力 (Multi-Head Attention) | 多組 attention heads 同時運行，捕捉唔同嘅語義同語法關係 |
| 8 | Add & Norm | 殘差連接避免梯度消失 + Layer Normalization 穩定訓練 |
| 9 | 前饋網絡 (FFN) | Attention 之後嘅非線性轉換層，用 ReLU 增加模型嘅表達能力 |
| 10 | Encoder 堆疊 (Encoder Stack) | N 個 encoder 層堆疊，逐層學到越嚟越抽象嘅表示 |
| 11 | Teacher Forcing | 訓練 decoder 時用真實目標序列作輸入，避免錯誤累積 |
| 12 | 遮蔽多頭注意力 (Masked Multi-Head Attention) | Decoder 嘅 self-attention 加 mask，防止偷睇未來嘅詞語 |
| 13 | 交叉注意力 (Cross Attention) | 連接 encoder 同 decoder 嘅橋樑，Q 嚟自 decoder，K/V 嚟自 encoder |
| 14 | Decoder 堆疊同輸出層 (Decoder Stack & Output) | N 個 decoder 層 + Linear + Softmax，最終預測下一個詞語嘅概率 |
| 15 | 點解用 Transformers (Why Transformers) | 真正原因係 scalability——Transformer 嘅性能隨參數量增加而持續提升 |
